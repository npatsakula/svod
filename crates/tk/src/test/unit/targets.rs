//! Every kernel family lowered for targets this machine cannot run: the
//! programs the op layer would launch, rendered to LLVM text and, where the
//! toolchain is installed, compiled to the target's code (PTX assembled by
//! `ptxas`, AMDGPU code objects by clang). A missing tool skips, never fails.

mod cpu;

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use proptest::prelude::*;
use svod_dtype::{AmdArch, DType, GpuArch, ScalarDType};
use svod_ir::{CanonicalGraph, Op, UOp, ops};
use svod_tensor::Tensor;
use test_case::test_case;

use crate::atoms::{Core, Fill, Target};
use crate::build::{BF16, F16};
use crate::interp;
use crate::ir::{Axis, ParamKind, Program, Schedule};
use crate::kernels::Batch;
use crate::kernels::attention::{AttnMask, AttnSpec, Bias, CombineSpec, Forms, attention, combine};
use crate::kernels::conv::ConvSpec;
use crate::kernels::gemm::{Epilogue, GemmSpec, Store, gemm};
use crate::kernels::nearest::{Floors, Metric, NearestSpec, nearest};
use crate::kernels::rows::NormCfg;
use crate::launch::{self, aliasing, graph_launch_all};
use crate::lower::sync::insert_barriers;
use crate::lower::{Lowering, lower};
use crate::ops::config::{self, NearestProblem, Planner};
use crate::sweep::assumed;

use super::attention::probe_spec;
use super::{conv_first_eight, declared, first_eight, gemm_spec, planner};
use crate::sweep::device;
pub(super) use crate::sweep::{Launch, amd, families, group_families, hopper, linear, render};

/// Random parameters of `prog` rounded to their types; every i32 parameter
/// (key counts, masks, segment starts, row maps) is 1, every i8 one an
/// integer of the full range.
pub(super) fn inputs(name: &str, prog: &Program) -> Vec<Vec<f64>> {
    let mut seed = name.len() as u64;
    // Indices over the rows and past them, colliding, for a scatter to drop
    // and to sum; integers, whose sums are exact in either type, so no order
    // of landing shows.
    if name.starts_with("scatter_add") {
        let [target, index, values] = prog.params.as_slice() else { panic!("target, index, values") };
        let rows = (target.elems * index.elems / values.elems) as i64;
        let ramp = |n: usize, by: i64| (0..n as i64).map(|i| (i * by) as f64).collect();
        let at = (0..index.elems as i64).map(|i| (i * 7 % (rows + 4) - 2) as f64).collect();
        return vec![ramp(target.elems, 11), at, ramp(values.elems, 1)];
    }
    let params = prog.params.iter().map(|p| match p.dtype {
        ScalarDType::Int32 => vec![1.0; p.elems],
        ScalarDType::Int8 => super::rounded(ScalarDType::Int8, p.elems, &mut seed, |x| (127.0 * x).round()),
        dtype => super::rounded(dtype, p.elems, &mut seed, |x| x),
    });
    params.collect()
}

/// `prog` lowered for its lowering's target, parameters declared flat.
pub(super) fn lowered(prog: Program, lowering: &Lowering) -> crate::lower::Result<crate::lower::Lowered> {
    let params =
        prog.params.iter().enumerate().map(|(i, p)| UOp::param(i, p.elems, DType::Scalar(p.dtype), None)).collect();
    lower(prog, lowering, params, device(&lowering.device.target))
}

/// The tile program after `lowering` for interpretation.
fn lowered_tile(prog: Program, lowering: &Lowering) -> Program<crate::ir::Laid> {
    lowered(prog, lowering).unwrap().tile
}

/// `check` on every launch at once, failing with every launch whose check
/// panics, so one failure does not hide another.
pub(super) fn each(launches: Vec<Launch>, check: impl Fn(&str, Program, Lowering) + Sync) {
    let failed: Vec<String> = crate::tune::in_parallel(launches, |(name, prog, lowering)| {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&name, prog, lowering))).err()?;
        let why = panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&str>().copied());
        Some(format!("{name}: {}", why.unwrap_or("a panic")))
    })
    .into_iter()
    .flatten()
    .collect();
    assert!(failed.is_empty(), "{} failed:\n{}", failed.len(), failed.join("\n"));
}

/// A lowering takes a program whose warps its grid takes all, or one whose
/// warps run on their own ([`Stmt::Warps`]) in whole grids; any other
/// pairing is refused before a layout is inferred.
#[test_case(4, [1, 1], false => matches Err(crate::lower::Error::Grid { warps: 4, grid: 1 }); "a norm's four warps on a lone grid")]
#[test_case(4, [2, 1], false => matches Err(crate::lower::Error::Grid { warps: 4, grid: 2 }); "a norm's four warps on half a grid")]
#[test_case(4, [4, 1], false => matches Ok(_); "a norm's four warps on their grid")]
#[test_case(4, [1, 1], true => matches Ok(_); "four key warps on a lone grid")]
#[test_case(4, [3, 1], true => matches Err(crate::lower::Error::Grid { warps: 4, grid: 3 }); "four key warps on a grid of three")]
fn a_grid_takes_every_warp_or_whole_grids_run_alone(
    warps: u32,
    grid: [u32; 2],
    key_warps: bool,
) -> crate::lower::Result<()> {
    let device = super::declared(crate::atoms::sm86());
    let lowering = Lowering::new(&device);
    let batch = Batch::Static(1);
    let prog = if key_warps {
        let cfg = crate::kernels::attention::FaCfg {
            key_warps: warps as usize,
            ..crate::kernels::attention::FaCfg::new(16, 16, 2)
        };
        attention::<F16>(&assumed(probe_spec(1, 1, 1, 64, 64, AttnMask::default()), cfg))
    } else {
        combine::<F16>(&CombineSpec {
            batch,
            t: 1,
            live_t: None,
            heads: 4,
            d: 64,
            splits: 2,
            cfg: NormCfg { br: warps as usize },
        })
    };
    let prog = Program { warp_grid: crate::layouts::WarpGrid { rows: grid[0], cols: grid[1] }, ..prog };
    lowered(prog, &lowering).map(drop)
}

pub(super) fn run(mut command: Command, input: &[u8], what: &str) -> Result<Vec<u8>, String> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{what}: {e}"))?;
    child.stdin.take().expect("stdin").write_all(input).map_err(|e| format!("{what}: {e}"))?;
    let out = child.wait_with_output().map_err(|e| format!("{what}: {e}"))?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(format!("{what} failed: {}", String::from_utf8_lossy(&out.stderr)))
    }
}

pub(super) fn ptxas() -> Option<std::path::PathBuf> {
    let on_path = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .map(|dir| dir.join("ptxas"));
    let toolkits = ["/opt/cuda/bin/ptxas", "/usr/local/cuda/bin/ptxas"].map(std::path::PathBuf::from);
    on_path.chain(toolkits).find(|p| p.is_file())
}

/// What a failed AMDGPU compile says where clang has no AMDGPU backend, or
/// one too old for the arch.
const NO_AMDGPU: &[&str] = &["AMDGPU target", "too old"];

/// What a failed PTX compile says where clang has no NVPTX backend.
pub(super) const NO_NVPTX: &[&str] = &["NVPTX target"];

/// What a toolchain call made, `None` (logged) where its error says one of
/// `missing`: the toolchain cannot target the arch at all.
pub(super) fn built<T>(made: Result<T, impl std::fmt::Display>, missing: &[&str]) -> Result<Option<T>, String> {
    let e = match made {
        Ok(made) => return Ok(Some(made)),
        Err(e) => e.to_string(),
    };
    if !missing.iter().any(|missing| e.contains(missing)) {
        return Err(e);
    }
    eprintln!("skipped: {e}");
    Ok(None)
}

/// Every read in a kernel's text is reached by where its value is defined:
/// the dominance the LLVM verifier checks, read off the text's own blocks
/// (their branches and `phi`s) where no clang is installed to refuse the
/// module. An inline asm's `ptrtoint` operand is one node a pointer, and a
/// ring's fills all read their slot's: listed at its first user, it sat
/// inside that fill's `if (tid == 0)`, which dominates no sibling's (the
/// next copy's, the next trip's). The failures, a read each.
pub(super) fn unreached_reads(ir: &str) -> Vec<String> {
    use std::collections::HashMap;
    /// The SSA names in `text`: outside its string literals, and not the
    /// labels a `br` names.
    fn names(text: &str) -> Vec<&str> {
        let (bytes, mut out, mut quoted, mut i) = (text.as_bytes(), vec![], false, 0);
        while i < bytes.len() {
            match bytes[i] {
                b'"' if i == 0 || bytes[i - 1] != b'\\' => quoted = !quoted,
                b'%' if !quoted && !text[..i].ends_with("label ") => {
                    let end = (i + 1..bytes.len())
                        .take_while(|&j| bytes[j].is_ascii_alphanumeric() || b"$._".contains(&bytes[j]))
                        .last();
                    if let Some(end) = end {
                        out.push(&text[i..end + 1]);
                        i = end + 1;
                        continue;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        out
    }
    /// The blocks a terminator branches to, by label (a loop's latch branch
    /// carries its metadata after them).
    fn targets(term: &str) -> Vec<&str> {
        term.split("label %")
            .skip(1)
            .map(|t| t.split(|c: char| !(c.is_alphanumeric() || "_.$".contains(c))).next().unwrap())
            .collect()
    }
    let lines: Vec<&str> = ir.lines().map(str::trim).collect();
    let open = lines.iter().position(|l| l.starts_with("define ")).expect("a kernel's definition");
    let params = names(lines[open]);
    // The body's blocks in text order, the entry's first, each with its
    // instructions; the entry's label is empty where the text names it nothing.
    let (mut code, mut labels): (Vec<Vec<&str>>, Vec<&str>) = (vec![vec![]], vec![""]);
    for line in &lines[open + 1..] {
        if *line == "}" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        match line
            .strip_suffix(':')
            .filter(|l| !l.is_empty() && l.chars().all(|c| c.is_alphanumeric() || "_.$".contains(c)))
        {
            Some(label) => {
                if !(code.last().unwrap().is_empty() && labels.last().unwrap().is_empty()) {
                    code.push(vec![]);
                    labels.push("");
                }
                *labels.last_mut().unwrap() = label;
            }
            None => code.last_mut().unwrap().push(line),
        }
    }
    let at: HashMap<&str, usize> = labels.iter().enumerate().map(|(i, l)| (*l, i)).collect();
    let next: Vec<Vec<usize>> =
        code.iter().map(|b| b.last().map_or_else(Vec::new, |l| targets(l)).iter().map(|t| at[t]).collect()).collect();
    // The dominators, the iterative intersection over the reachable blocks in
    // reverse post-order (an unreachable block stays dominated by all).
    let (n, words) = (code.len(), code.len().div_ceil(64));
    let (mut order, mut seen, mut stack) = (Vec::with_capacity(n), vec![false; n], vec![(0usize, 0usize)]);
    seen[0] = true;
    while let Some((b, at_next)) = stack.pop() {
        if at_next == next[b].len() {
            order.push(b);
            continue;
        }
        stack.push((b, at_next + 1));
        if !seen[next[b][at_next]] {
            seen[next[b][at_next]] = true;
            stack.push((next[b][at_next], 0));
        }
    }
    order.reverse();
    let preds: Vec<Vec<usize>> =
        (0..n).map(|b| (0..n).filter(|&p| seen[p] && next[p].contains(&b)).collect()).collect();
    let mut dom = vec![vec![!0u64; words]; n];
    dom[0] = vec![0; words];
    dom[0][0] = 1;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut d = vec![!0u64; words];
            for &p in &preds[b] {
                for w in 0..words {
                    d[w] &= dom[p][w];
                }
            }
            d[b / 64] |= 1 << (b % 64);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
    }
    let dominates = |d: usize, b: usize| dom[b][d / 64] >> (d % 64) & 1 == 1;
    /// A line's definition: the name it defines and its right-hand side.
    fn defined(line: &str) -> Option<(&str, &str)> {
        line.split_once(" = ").filter(|(l, _)| l.starts_with('%') && !l.contains(' '))
    }
    let defs: HashMap<&str, (usize, usize)> = code
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block.iter().enumerate().filter_map(move |(i, l)| defined(l).map(|(name, _)| (name, (b, i))))
        })
        .collect();
    let mut failed = vec![];
    for (b, block) in code.iter().enumerate() {
        for (i, line) in block.iter().enumerate() {
            let rhs = defined(line).map_or(*line, |(_, rhs)| rhs);
            // A `phi` reads each incoming value at its predecessor's end.
            let reads: Vec<(&str, Option<usize>)> = if rhs.starts_with("phi ") {
                rhs.split('[')
                    .skip(1)
                    .filter_map(|pair| {
                        let (value, pred) = pair.split_once(']')?.0.rsplit_once(", ")?;
                        let pred = at[pred.trim().trim_start_matches('%')];
                        Some((names(value), pred))
                    })
                    .flat_map(|(names, p)| names.into_iter().map(move |v| (v, Some(p))))
                    .collect()
            } else {
                names(rhs).into_iter().map(|v| (v, None)).collect()
            };
            for (name, from) in reads {
                let Some(&(d, j)) = defs.get(name) else {
                    if !params.contains(&name) {
                        failed.push(format!("{name} is read in {} but defined nowhere: {line}", labels[b]));
                    }
                    continue;
                };
                let reached = match from {
                    Some(p) => d == p || dominates(d, p),
                    None if d == b => j < i,
                    None => dominates(d, b),
                };
                if !reached {
                    failed.push(format!("{name} of {} is read in {}: {line}", labels[d], labels[b]));
                }
            }
        }
    }
    failed
}

/// The AMDGPU assembly of `ir`, `None` where clang cannot target `arch`.
pub(super) fn amd_asm(ir: &str, arch: AmdArch) -> Option<String> {
    let asm = built(svod_amd::compile_ir_to_amd_asm(ir, arch), NO_AMDGPU).unwrap_or_else(|e| panic!("{e}"));
    asm.map(|asm| String::from_utf8(asm).unwrap())
}

/// The AMDGPU code object of `ir`, `None` where clang cannot target `arch`.
fn amd_object(ir: &str, arch: AmdArch) -> Option<Vec<u8>> {
    built(svod_amd::compile_ir_to_amd_object(ir, arch), NO_AMDGPU).unwrap_or_else(|e| panic!("{e}"))
}

/// Every warpgroup attention lowers for sm_90a and assembles: the scores
/// are a register-A chain over K-major key rows, the output's a register-A
/// chain over MN-major value rows (B transposed), and neither tile is ever
/// loaded into registers; a head of 128 spans two column panels.
#[test]
fn every_group_attention_assembles_for_hopper() {
    use crate::kernels::attention::FaCfg;
    let target = hopper();
    let crate::atoms::TargetArch::Gpu(GpuArch::Cuda(arch)) = target.arch else { unreachable!() };
    let device = declared(target.clone());
    let ptxas = ptxas();
    let plain = AttnMask::default();
    let cases = [
        (64, 64, 64, plain),
        (128, 128, 64, AttnMask { causal: true, ..plain }),
        (128, 64, 128, plain),
        (64, 128, 128, AttnMask { bias: Some(Bias::PerBatch), key_lens: true, ..plain }),
    ];
    for (bq, bkv, d, mask) in cases {
        let cfg = FaCfg { core: Core::Group, ..FaCfg::new(bq, bkv, 2) };
        assert!(cfg.fits(&target, d, mask.bias.is_some()), "{cfg:?} fits the warpgroup core at d {d}");
        let spec = assumed(AttnSpec { scale: 0.125, ..probe_spec(2, 2, 300, 300, d, mask) }, cfg);
        let name = format!("group attention bq {bq} bkv {bkv} d {d}");
        let ir = render(attention::<BF16>(&spec), &cfg.lowering(&device));
        assert!(ir.contains(&format!("wgmma.mma_async.sync.aligned.m64n{bkv}k16")), "{name}: no scores chain");
        assert!(ir.contains(&format!("wgmma.mma_async.sync.aligned.m64n{d}k16")), "{name}: no output chain");
        assert!(ir.contains(",p,1,1,0;") && ir.contains(",p,1,1,1;"), "{name}: a K-major and an MN-major B");
        assert!(!ir.contains("@llvm.nvvm.mma."), "{name}: a warp-level product");
        // Only the bias tile is gathered from shared memory into registers.
        assert!(mask.bias.is_some() || !ir.contains("ldmatrix"), "{name}: a key or value fragment load");
        let compiled = built(svod_cuda::compile_ir_to_ptx(&ir, arch), NO_NVPTX);
        let Some(ptx) = compiled.unwrap_or_else(|e| panic!("{name}: {e}")) else { return };
        let Some(ptxas) = &ptxas else { continue };
        let mut command = Command::new(ptxas);
        command.args(["-arch=sm_90a", "-o", "/dev/null", "/dev/stdin"]);
        run(command, &ptx, &format!("ptxas sm_90a {name}")).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("{name}: assembled for sm_90a");
    }
}

/// Every election shares one compare of the thread: a bulk store under a
/// branch leaves it where a later store's election reads it too. Each
/// store's proxy fence is every thread's, listed before the branch and the
/// block barrier that precede the election.
#[test]
fn a_bulk_store_under_a_branch_shares_its_election_with_a_later_one() {
    use crate::build::{Kernel, Sc};
    use crate::ir::Shape;
    use crate::layouts::WarpGrid;
    let target = hopper();
    let crate::atoms::TargetArch::Gpu(GpuArch::Cuda(arch)) = target.arch else { unreachable!() };
    let tile = Shape::new(64, 64);
    let prog = Kernel::record("twice", |k| {
        k.warps(WarpGrid { rows: 4, cols: 1 });
        k.grid([Sc::from(2), Sc::from(1), Sc::from(1)]);
        let y = k.output::<BF16>("y", 3 * tile.elems());
        let scratch = k.smem::<BF16>("s", tile.elems());
        let staged = k.smem_view(scratch, 0, tile);
        let zeros = k.zeros::<BF16>(tile);
        k.store(staged, zeros);
        let first = k.block(0);
        k.if_(
            first.clone().lt(1),
            |k| {
                let out = k.view(y, 0, [tile.cols, 1], tile, [None, None]);
                k.flush(out, staged);
            },
            |_| {},
        );
        let out = k.view(y, (first + 1) * tile.elems(), [tile.cols, 1], tile, [None, None]);
        k.flush(out, staged);
    });
    let ir = render(prog, &Lowering { core: Core::Group, ..Lowering::new(&declared(target)) });
    assert_eq!(
        ir.matches("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$1, $2}], [$3];").count(),
        2,
        "two stores"
    );
    assert_eq!(ir.matches("fence.proxy.async.shared::cta;").count(), 2, "a fence a flush, every thread's");
    built(svod_cuda::compile_ir_to_ptx(&ir, arch), NO_NVPTX).unwrap_or_else(|e| panic!("{e}"));
}

/// The store's fence is every thread's and precedes the barrier, the copies
/// and their wait the elected thread's alone, after it.
#[test]
fn a_bulk_store_fences_in_every_thread_before_its_barrier() {
    use crate::build::{Kernel, Sc};
    use crate::ir::Shape;
    use crate::layouts::WarpGrid;
    let target = hopper();
    let tile = Shape::new(64, 64);
    let prog = Kernel::record("flushed", |k| {
        k.warps(WarpGrid { rows: 4, cols: 1 });
        k.grid([Sc::from(2), Sc::from(1), Sc::from(1)]);
        let y = k.output::<BF16>("y", tile.elems());
        let scratch = k.smem::<BF16>("s", tile.elems());
        let staged = k.smem_view(scratch, 0, tile);
        let zeros = k.zeros::<BF16>(tile);
        k.store(staged, zeros);
        let out = k.view(y, 0, [tile.cols, 1], tile, [None, None]);
        k.flush(out, staged);
    });
    let low = lowered(prog, &Lowering { core: Core::Group, ..Lowering::new(&declared(target.clone())) }).unwrap();
    let lines: Vec<String> = crate::lower::listing::listing(&low.tile).lines().map(str::to_owned).collect();
    let at = |what: &str| lines.iter().position(|l| l.trim() == what).unwrap_or_else(|| panic!("{what} in {lines:?}"));
    let (write, fence, barrier, store) = (at("lds write s"), at("proxy fence"), at("barrier"), at("store y from s"));
    assert!(write < fence && fence < barrier && barrier < store, "{lines:?}");
    assert_eq!(lines.iter().filter(|l| l.trim() == "proxy fence").count(), 1, "{lines:?}");

    let ir = low.text(&target).unwrap();
    // The first line holding `needle`; the copies as the backend writes them,
    // an intrinsic today or inline asm. The fence and the wait clobber memory
    // (`~{memory}`): a doubled brace in the template would be no clobber.
    let line = |needle: &str| ir.lines().position(|l| l.contains(needle)).unwrap_or_else(|| panic!("{needle} in {ir}"));
    let copies = |l: &str| {
        l.contains("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group")
            || l.contains("call void @llvm.nvvm.cp.async.bulk.tensor.s2g.tile.2d(")
    };
    let fence = line(r#"call void asm sideeffect "fence.proxy.async.shared::cta;", "~{memory}"()"#);
    // The barrier's call, not its declaration in the module's prefix.
    let barrier = line("call void @llvm.nvvm.barrier0()");
    let elect = barrier + ir.lines().skip(barrier).position(|l| l.contains("br i1")).expect("the election's branch");
    let copy = ir.lines().position(copies).unwrap_or_else(|| panic!("the bulk store in {ir}"));
    let wait = line(r#"cp.async.bulk.wait_group.read 0;", "~{memory}"()"#);
    assert!(fence < barrier && barrier < elect && elect < copy && copy < wait, "{ir}");
}

/// A bulk ring's fills, its arrive and its waits read one `ptrtoint` of
/// their slot's barrier and of each tile's panel, and every copy of the
/// kernel one of its tensor maps: listed where the pointer's inputs live,
/// so every election reading them is reached by it. Listed at its first
/// user instead, each sat inside that fill's `if (tid == 0)`, which
/// dominates no sibling election — the next tile's, the next copy's, the
/// next trip's — and clang refused the module at sm_90a (`Instruction does
/// not dominate all uses!`): no bulk kernel built. Read off the text here,
/// where no clang is installed; the family sweep below compiles it where
/// one is.
#[test]
fn the_bulk_copies_addresses_are_reached_by_every_election_reading_them() {
    use crate::kernels::gemm::{GemmCfg, TileOrder};
    let target = hopper();
    let device = declared(target.clone());
    // The bulk GEMM as the bench traces it — a two-panel B, four unrolled
    // copies and a rolled remainder, a bulk store under a branch — and
    // without the store.
    let configs = [Store::Bulk, Store::Direct].map(|store| GemmCfg {
        tile: [128, 256, 64],
        warps: [8, 1],
        core: Core::Group,
        schedule: Schedule::bulk(4, true),
        order: TileOrder::DEFAULT,
        tail: None,
        store,
        packed: false,
    });
    for cfg in configs {
        let spec = assumed(
            GemmSpec {
                m: 8192,
                n: 4096,
                k: 1024,
                batch: Batch::Static(1),
                live: None,
                epilogue: Epilogue::DEFAULT,
                windows: Default::default(),
            },
            cfg,
        );
        let ir = render(gemm::<BF16>(&spec), &cfg.lowering(&device));
        let loads = ir.matches("cp.async.bulk.tensor.2d.shared::cluster.global.tile").count();
        assert_eq!(loads, 10, "four copies and the remainder's trip, two tiles each");
        assert!(unreached_reads(&ir).is_empty(), "{:?}: {:?}", cfg.store, unreached_reads(&ir));
        // One address a tensor map, listed once in the prologue, ahead of
        // the first branch: not a copy's own, under its election.
        let first_br = ir.lines().position(|l| l.trim_start().starts_with("br ")).expect("a branch");
        let addresses: Vec<usize> =
            ir.lines().enumerate().filter(|(_, l)| l.contains("ptrtoint ptr %data")).map(|(i, _)| i).collect();
        assert_eq!(addresses.len(), ir.matches("\"nvvm.grid_constant\"").count(), "an address a map, once");
        assert!(
            addresses.iter().all(|&at| at < first_br),
            "the maps' addresses {addresses:?} before the first branch {first_br}"
        );
    }
}

/// A product's proxy fence follows what the generic proxy wrote of its
/// operands before it, not anything written anywhere: a ring filled in bulk
/// leaves its products unfenced though the epilogue stores its tile into a
/// slot afterwards; a ring filled by chunks fences every product.
#[test]
fn products_fence_only_what_the_generic_proxy_wrote_before_them() {
    use crate::kernels::gemm::{GemmCfg, TileOrder};
    let target = hopper();
    let device = declared(target.clone());
    let lowered = |schedule, store| {
        let cfg = GemmCfg {
            tile: [128, 128, 64],
            warps: [8, 1],
            core: Core::Group,
            schedule,
            order: TileOrder::DEFAULT,
            tail: None,
            store,
            packed: false,
        };
        assert!(cfg.fits(&target), "{cfg:?}");
        let spec = assumed(
            GemmSpec {
                m: 130,
                n: 256,
                k: 192,
                batch: Batch::Static(1),
                live: None,
                epilogue: Epilogue::DEFAULT,
                windows: Default::default(),
            },
            cfg,
        );
        lowered_tile(gemm::<BF16>(&spec), &cfg.lowering(&device))
    };
    let products = |tile: &Program<crate::ir::Laid>| {
        tile.walk().filter(|(_, s)| matches!(s, crate::ir::Stmt::Let { op: crate::ir::TileOp::Mma { .. }, .. })).count()
    };
    for (schedule, store, fenced) in [
        (Schedule::ring(4, false), Store::Staged, true),
        (Schedule::bulk(4, false), Store::Staged, false),
        (Schedule::bulk(4, false), Store::Bulk, false),
        (Schedule::ring(4, false), Store::Bulk, true),
    ] {
        let tile = lowered(schedule, store);
        let products = products(&tile);
        assert!(products > 0, "{schedule:?} {store:?}: no product");
        assert_eq!(
            crate::lower::sync::proxy_fences(&tile).len(),
            if fenced { products } else { 0 },
            "{schedule:?} {store:?}"
        );
    }
}

/// What a target's families show beyond their numbers.
struct Facts {
    /// The axis a register-staged attention's value ring lies along (its key
    /// ring and every GEMM and convolution tile lie along the columns): along
    /// the rows where the product's B fragments hold runs of keys and the
    /// fill scatters through registers, row-major where a `cp.async` fill
    /// copies chunks, which cannot scatter (`ldmatrix.trans` transposes).
    values: Axis,
    /// A lane reads another lane's register on the vector unit (DPP within a
    /// row of 16, `permlanex16` across them) rather than through the LDS
    /// crossbar; `None` off AMD.
    dpp: Option<bool>,
    /// The accumulator is its operand's transpose, so the inference issues
    /// attention's products the way round that hands the scores to P·V as
    /// they stand: no tile relayout in an attention kernel without a bias
    /// (whose tiles come from global memory in a layout of their own; on
    /// gfx942 a biased kernel re-holds three tiles however the products are
    /// issued). Where neither way is free (RDNA3) the relayout remains, under
    /// the declared costs a register exchange between the half-waves. `None`
    /// off AMD.
    free_scores: Option<bool>,
}

const fn facts(values: Axis, dpp: Option<bool>, free_scores: Option<bool>) -> Facts {
    Facts { values, dpp, free_scores }
}

/// Every family the op layer plans on `target` (and on Hopper every
/// warpgroup GEMM) lowers once and is checked whole, every failure of every
/// family collected before the test fails:
/// - the interpreter gives the same result before and after the lowering
///   (schedule expansion, operand loads, barriers, relayouts): the
///   bookkeeping the target's template adds keeps the numerics;
/// - the barrier pass is idempotent: run again on what it fenced, it adds
///   nothing;
/// - every access the lowering lists reads an allocation or a view of its
///   whole, never a crop at an offset (once a program's placeholders are
///   bound, an access of a crop is folded into the buffer at the summed
///   offset and nothing lists the sum, so the LLVM renderer finds no name
///   for it: key warps re-holding a biased score tile through their regions
///   of the relayout scratch hit this on gfx1151);
/// - the [`Facts`] of its shared tiles, exponentials, lane moves and score
///   relayouts hold; an attention's column-major value tile fills by
///   transposing loads exactly where the target has them (RDNA4), its staged
///   registers holding column runs straight from global memory, and a plain
///   GEMM's row-major fill stays a chunk copy;
/// - its LLVM text compiles where the toolchain is installed: clang to an
///   AMDGPU code object holding the kernel's descriptor, or clang to PTX
///   that `ptxas` assembles (Hopper's for `sm_90a`, the arch-specific
///   feature set its warpgroup products need). A missing tool skips.
///
/// A warpgroup GEMM's main loop holds `wgmma.mma_async` products over
/// descriptors, fenced, and no warp-level product or fragment load: both
/// operands stay in shared memory and no operand tile is loaded into
/// registers; a ring of three slots or more leaves the chain in flight, the
/// wait the template's intrinsic rather than the chain's own.
#[test_case(crate::atoms::sm86(), facts(Axis::Col, None, None); "sm_86")]
#[test_case(hopper(), facts(Axis::Col, None, None); "sm_90")]
#[test_case(amd(AmdArch::Gfx1201, 64), facts(Axis::Row, Some(true), Some(true)); "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40), facts(Axis::Row, Some(true), Some(false)); "gfx1151")]
#[test_case(amd(AmdArch::Gfx1100, 96), facts(Axis::Row, Some(true), Some(false)); "gfx1100")]
#[test_case(amd(AmdArch::Gfx942, 304), facts(Axis::Row, Some(false), Some(true)); "gfx942")]
fn every_family_lowers_keeps_its_numbers_and_compiles(target: Target, facts: Facts) {
    assert!(config::has_kernels(&target));
    if let Some(free) = facts.free_scores {
        let atom = target.mma.first().expect("a matrix core");
        assert_eq!(atom.accumulator_feeds(target.wave), free, "whether the scores feed the product as they stand");
    }
    let mut launches = families(&target);
    if target.arch == hopper().arch {
        assert_eq!((target.smem_bytes, target.group_mma.len()), (227 << 10, 2));
        launches.extend(group_families(&target));
    }
    let ptxas = ptxas();
    each(launches, |name, prog, lowering| {
        let mut failed: Vec<String> = vec![];
        let mut check = |ok: bool, what: &str| {
            if !ok {
                failed.push(what.to_string());
            }
        };
        let vars: Vec<(&str, i64)> = prog.vars.iter().map(|v| (v.name.as_str(), v.max)).collect();
        let params = inputs(name, &prog);
        let want = interp::run(&prog, params.clone(), &vars).unwrap();
        let low = lowered(prog.clone(), &lowering).unwrap();
        let tile = &low.tile;
        let got = interp::run(tile, params, &vars).unwrap();
        // A device launch digests the program's linear form before anything compiles.
        let linear = &low.linear;
        check(CanonicalGraph::from_root("identity", linear).is_ok(), "the program has no canonical identity");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let same = g.iter().zip(w).all(|(a, b)| a == b || (a.is_nan() && b.is_nan()));
            check(same, &format!("parameter {i} differs after lowering"));
        }

        let mut once = prog.clone();
        crate::lower::materialize_operands(&mut once, &lowering.device.target, lowering.core);
        insert_barriers(&mut once).unwrap();
        let mut twice = once.clone();
        insert_barriers(&mut twice).unwrap();
        check(twice == once, "the barrier pass fences what it fenced again");

        let Op::Linear(ops::Linear { ops: list }) = low.linear.op() else { panic!("a linear list") };
        let zero = |u: &Arc<UOp>| matches!(u.op(), Op::Const(v) if v.0.try_int() == Some(0));
        for u in list.iter() {
            let buf = match u.op() {
                Op::Index(ops::Index { buffer, .. }) => buffer,
                Op::Shrink(ops::Shrink { src, .. }) => src,
                _ => continue,
            };
            if let Op::Shrink(ops::Shrink { offsets, .. }) = buf.op() {
                check(zero(offsets), &format!("{} {} reads a crop at an offset", u.id, u.op().as_ref()));
            }
        }

        let along = |ring: &str| tile.smem.iter().find(|a| a.name == ring).map(|a| a.storage.along);
        let attention = name.starts_with("attention d");
        let rings = (along("k_s"), along("v_s"));
        if attention {
            check(rings == (Some(Axis::Col), Some(facts.values)), &format!("k_s and v_s lie along {rings:?}"));
            if let (Some(free), false) = (facts.free_scores, name.ends_with("bias")) {
                let n = tile_relayouts(tile, &tile.body);
                check((n == 0) == free, &format!("{n} tile relayouts"));
            }
        } else if name.starts_with("gemm") || name.starts_with("group gemm") || name.starts_with("conv") {
            check(tile.smem.iter().all(|a| a.storage.along == Axis::Col), "a GEMM tile stored column-major");
        }

        let ir = low.text(&target).unwrap();
        // Every read is reached by its definition, read off the text where
        // no clang is installed to refuse the module ([`unreached_reads`]).
        for unread in unreached_reads(&ir) {
            check(false, &unread);
        }
        let tr_loads = ir.matches("@llvm.amdgcn.global.load.tr.b128.").count();
        let transposing = match rings.1 {
            Some(Axis::Row) => target.tr_load,
            _ => target.tr_load && !name.starts_with("gemm #"),
        };
        check(tr_loads == 0 || transposing, &format!("{tr_loads} transposing loads"));
        if attention {
            check((tr_loads > 0) == transposing, &format!("{tr_loads} transposing loads of the values"));
            // The softmax's `exp2` is the hardware instruction alone, with no
            // denormal range reduction around it, rather than `llvm.exp2`.
            let hardware = match target.arch {
                crate::atoms::TargetArch::Gpu(GpuArch::Amd(_)) => "@llvm.amdgcn.exp2.f32(",
                _ => "@llvm.nvvm.ex2.approx.ftz.f(",
            };
            let (raw, exp2) = (ir.contains(hardware), ir.contains("@llvm.exp2.f32("));
            check(raw && !exp2, &format!("the hardware exp2 {raw}, llvm.exp2 {exp2}"));
        }
        if name == "gemm swiglu" {
            // SiLU's quotient is the hardware's approximate one where the target has it.
            let (approx, ieee) = (ir.contains("@llvm.nvvm.div.approx.f("), ir.contains("fdiv "));
            check((approx, ieee) == (target.approx_div, !target.approx_div), &format!("quotients: {approx} {ieee}"));
        }
        if let (Some(dpp), true) = (facts.dpp, name.ends_with("norm")) {
            let moves = (ir.contains("@llvm.amdgcn.update.dpp.i32("), ir.contains("@llvm.amdgcn.ds.bpermute("));
            check(moves == (dpp, !dpp), &format!("DPP and ds_bpermute: {moves:?}"));
        }
        if name.starts_with("gemm int8") {
            let cores = ["mma.m16n8k32.row.col.satfinite.s8", "wmma.i32.16x16x16.iu8", "mfma.i32.16x16x32.i8"];
            check(cores.iter().any(|c| ir.contains(c)), "no 8-bit product");
            check(ir.contains("ldmatrix") == target.ldmatrix, "fragments not read by ldmatrix where it is");
        }
        if name.starts_with("group attention") {
            let (bulk, bias) = (name.contains(" bulk"), name.ends_with(" bias"));
            check(ir.contains("wgmma.mma_async.sync.aligned.m64n"), "no warpgroup product");
            check(
                ir.contains("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes") == bulk,
                "the bulk fill",
            );
            // Filled in bulk alone, the ring is the async proxy's: no proxy
            // fence before a product; and a ring asking to leave its slots
            // has its two warpgroups leave them rather than meet at a block
            // barrier each trip, where one not asking keeps the barrier.
            let left = bulk && name.ends_with(" left");
            check(ir.contains("mbarrier.arrive.shared::cta.b64 state") == left, "the slots' leaving");
            check(ir.contains("fence.proxy.async") != (bulk && !bias), "the chain's proxy fence");
            // Bulk fills alone leave no copy group to commit or wait for,
            // the block barrier staying where the slots are not left.
            let alone = bulk && !bias;
            check(ir.contains("@llvm.nvvm.cp.async.commit.group") != alone, "a copy group beside bulk fills alone");
            check(ir.contains("@llvm.nvvm.cp.async.wait.group") != alone, "a copy wait beside bulk fills alone");
            let listing = crate::lower::listing::listing(tile);
            let steady = |s: &str| listing.lines().any(|l| l.trim_start().starts_with(s) && l.ends_with("[steady]"));
            check(steady("barrier") != left, "the trip's block barrier");
            check(steady("slot vacant") == left && steady("slot leave") == left, "the refill's wait");
        }
        if name.starts_with("group gemm") {
            let reg_operand = |s: &crate::ir::Stmt<crate::ir::Laid>| matches!(s, crate::ir::Stmt::Copy { dst, .. } if tile.value(*dst).place == crate::ir::Place::Reg && tile.value(*dst).dtype == ScalarDType::BFloat16);
            // The operands stay in shared memory: the one 16-bit load is a
            // staged output tile's, back from the ring.
            let loads = tile.walk().filter(|(_, s)| reg_operand(s)).count();
            let flushed = name.ends_with("flushed");
            check(loads == usize::from(name.ends_with("staged") || flushed), "an operand was loaded into registers");
            check(ir.contains("wgmma.mma_async.sync.aligned.m64n"), "no warpgroup product");
            check(!ir.contains("@llvm.nvvm.mma.") && !ir.contains("ldmatrix"), "a warp-level product");
            // A product fences only what the generic proxy wrote of its
            // operands before it: a ring filled in bulk is the async proxy's,
            // whoever stores a tile into a slot afterwards; a ring filled by
            // chunks fences every product.
            let chunk_fills = !name.contains(" bulk");
            let chain = "asm sideeffect \"fence.proxy.async.shared::cta;\\0Awgmma.fence";
            check(ir.contains(chain) == chunk_fills, "the chain's proxy fence");
            check(ir.contains("asm sideeffect \"wgmma.fence") == !chunk_fills, "an unfenced chain");
            check(ir.contains("wgmma.fence"), "no warpgroup fence");
            let in_flight =
                prog.walk().any(|(_, s)| matches!(s, crate::ir::Stmt::Pipeline(p) if p.schedule.stages() >= 3));
            check(ir.contains("@llvm.nvvm.wgmma.wait_group") == in_flight, "the template's wait");
            check(ir.contains("wgmma.wait_group.sync.aligned 0;") == !in_flight, "the chain's own wait");
            // A ring filled in bulk moves both operands by tensor map, on
            // its slots' barriers, and no thread copies a chunk.
            let bulk = name.contains(" bulk");
            check(
                ir.contains("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes") == bulk,
                "the bulk copies",
            );
            check(ir.contains("mbarrier.try_wait.parity") == bulk, "the slot barriers");
            check(ir.contains("@llvm.nvvm.cp.async.cg.shared.global") != bulk, "the threads' chunks");
            // A tile stored in bulk leaves by the output's tensor map, the
            // thread waiting for its copies.
            let maps = 2 * usize::from(bulk) + usize::from(flushed);
            check(ir.matches("\"nvvm.grid_constant\"").count() == maps, "a tensor map an operand, and the output");
            check(ir.contains("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group") == flushed, "the bulk store");
            check(ir.contains("cp.async.bulk.wait_group.read 0;") == flushed, "the bulk store's wait, for its reads");
            check(!ir.contains("cp.async.bulk.wait_group 0;"), "a full wait for the writes, not the reads alone");
            // Both clobber memory: a doubled brace in the template is no clobber.
            let clobbered = [
                r#"asm sideeffect "fence.proxy.async.shared::cta;", "~{memory}"()"#,
                r#"cp.async.bulk.wait_group.read 0;", "~{memory}"()"#,
            ];
            check(clobbered.iter().all(|n| ir.contains(n)) == flushed, "the store's fence and wait clobber memory");
            check(!ir.contains("~{{memory}}"), "no doubled brace in a clobber");
            if flushed {
                // The tile stored into its slot, the branch choosing the bulk
                // store, every thread's fence, the pass's barrier, the copy.
                let listing = crate::lower::listing::listing(tile);
                let lines: Vec<&str> = listing.lines().map(str::trim_start).collect();
                let at = lines.iter().position(|l| l.starts_with("store c from ")).expect("the bulk store");
                check(
                    lines[at - 4].starts_with("lds write ")
                        && lines[at - 3].starts_with("if/else")
                        && [lines[at - 2], lines[at - 1]] == ["proxy fence [epilogue]", "barrier [epilogue]"],
                    &format!("the store's fence and barrier: {:?}", &lines[at.saturating_sub(6)..=at]),
                );
            }
        }

        match target.arch {
            crate::atoms::TargetArch::Gpu(GpuArch::Amd(arch)) => {
                match built(svod_amd::compile_ir_to_amd_object(&ir, arch), NO_AMDGPU) {
                    Ok(Some(object)) => {
                        let descriptor = format!("{}.kd", prog.name);
                        check(object.starts_with(b"\x7fELF"), "an ELF code object");
                        check(
                            object.windows(descriptor.len()).any(|w| w == descriptor.as_bytes()),
                            &format!("no {descriptor}"),
                        );
                    }
                    Ok(None) => {}
                    Err(e) => check(false, &e),
                }
            }
            crate::atoms::TargetArch::Gpu(GpuArch::Cuda(arch)) => {
                match built(svod_cuda::compile_ir_to_ptx(&ir, arch), NO_NVPTX) {
                    Ok(Some(ptx)) => {
                        let sm = format!("sm_{}{}{}", arch.major, arch.minor, if arch.major >= 9 { "a" } else { "" });
                        check(String::from_utf8_lossy(&ptx).contains(&format!(".target {sm}")), &format!("not {sm}"));
                        if let Some(ptxas) = &ptxas {
                            let mut command = Command::new(ptxas);
                            command.args([&format!("-arch={sm}"), "-o", "/dev/null", "/dev/stdin"]);
                            if let Err(e) = run(command, &ptx, &format!("ptxas {sm}")) {
                                check(false, &e);
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(e) => check(false, &e),
                }
            }
            crate::atoms::TargetArch::Gpu(GpuArch::Metal(_)) | crate::atoms::TargetArch::Cpu(_) => {
                unreachable!("Metal/CPU have no GPU sweep families")
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("; "));
    });
}
proptest! {
    /// Over any dispatch and die count the die order is a permutation of the
    /// blocks on which each die's blocks (every `dies`th hardware position)
    /// form one contiguous run, the runs laid out die after die.
    #[test]
    fn the_die_order_lays_each_dies_blocks_end_to_end(total in 1u64..600, dies in 1u64..12) {
        let order: Vec<u64> = (0..total).map(|l| crate::lower::emit::die_order(l, total, dies)).collect();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        prop_assert_eq!(sorted, (0..total).collect::<Vec<_>>());
        let mut next = 0;
        for die in 0..dies {
            let on_die: Vec<u64> = (die..total).step_by(dies as usize).map(|l| order[l as usize]).collect();
            prop_assert_eq!(on_die.clone(), (next..next + on_die.len() as u64).collect::<Vec<_>>());
            next += on_die.len() as u64;
        }
        prop_assert_eq!(next, total);
    }
}

/// What a lowering derives from the block index alone, at every hardware
/// position of its grid (in linear order, x fastest): the values of the
/// expressions over the block index and constants that the rest of the
/// kernel reads (addresses, guards), sorted.
fn block_derived(prog: Program, lowering: &Lowering) -> Vec<Vec<String>> {
    use std::collections::{HashMap, HashSet};
    use svod_ir::ConstValue;
    use svod_ir::uop::eval::{eval_binary_op, eval_ternary_op, eval_unary_op};
    let root = linear(prog, lowering);
    let nodes = root.toposort();
    let axis = |u: &Arc<UOp>| match u.op() {
        Op::Special(ops::Special { name, .. }) => name.strip_prefix("gidx").map(|a| a.parse::<usize>().unwrap()),
        _ => None,
    };
    // Children come first: a node is pure when it is a constant, a block
    // index, or arithmetic over pure nodes.
    let mut pure: HashMap<u64, bool> = HashMap::new();
    for u in &nodes {
        let arith = matches!(u.op(), Op::Unary(..) | Op::Binary(..) | Op::Ternary(..) | Op::Cast(..));
        let leaf = matches!(u.op(), Op::Const(_)) || axis(u).is_some();
        let p = leaf || (arith && u.op().sources().iter().all(|s| pure[&s.id]));
        pure.insert(u.id, p);
    }
    let read: HashSet<u64> = nodes
        .iter()
        .filter(|u| !pure[&u.id] && !Arc::ptr_eq(u, &root))
        .flat_map(|u| u.op().sources().into_iter().map(|s| s.id))
        .collect();
    let derived: Vec<&Arc<UOp>> = nodes
        .iter()
        .filter(|u| pure[&u.id] && read.contains(&u.id) && u.toposort().iter().any(|s| axis(s).is_some()))
        .collect();
    fn eval(u: &Arc<UOp>, at: &dyn Fn(&Arc<UOp>) -> Option<i64>, memo: &mut HashMap<u64, ConstValue>) -> ConstValue {
        if let Some(v) = memo.get(&u.id) {
            return *v;
        }
        let mut arg = |s: &Arc<UOp>| eval(s, at, memo);
        let v = match (at(u), u.op()) {
            (Some(index), _) => ConstValue::Int(index),
            (None, Op::Const(c)) => c.0,
            (None, Op::Unary(op, x)) => eval_unary_op(*op, arg(x)).expect("a defined unary"),
            (None, Op::Binary(op, x, y)) => eval_binary_op(*op, arg(x), arg(y)).expect("a defined binary"),
            (None, Op::Ternary(op, x, y, z)) => {
                let (x, y, z) = (arg(x), arg(y), arg(z));
                eval_ternary_op(*op, x, y, z).expect("a defined ternary")
            }
            (None, Op::Cast(ops::Cast { src, dtype })) => arg(src).cast(dtype).expect("a defined cast"),
            (None, other) => unreachable!("not block arithmetic: {}", other.as_ref()),
        };
        memo.insert(u.id, v);
        v
    }
    let mut ends = [1i64; 3];
    for u in nodes.iter().filter(|u| axis(u).is_some()) {
        let Op::Special(ops::Special { end, .. }) = u.op() else { unreachable!() };
        ends[axis(u).unwrap()] = eval(end, &|_| None, &mut HashMap::new()).try_int().expect("a constant grid");
    }
    (0..ends.iter().product::<i64>())
        .map(|l| {
            let hw = [l % ends[0], l / ends[0] % ends[1], l / (ends[0] * ends[1])];
            let at = |u: &Arc<UOp>| axis(u).map(|a| hw[a]);
            let mut memo = HashMap::new();
            let mut values: Vec<String> = derived.iter().map(|u| format!("{:?}", eval(u, &at, &mut memo))).collect();
            values.sort();
            values
        })
        .collect()
}

/// A one-die target lowers the block index as the hardware's; on eight
/// dies the hardware position `l` computes every block-derived value (each
/// address and guard) the one-die kernel computes at `die_order(l)`, so
/// the blocks a die runs are a contiguous run of the kernel's order.
#[test]
fn the_block_index_is_renumbered_only_over_several_dies() {
    let cfg = config::gemm_cfg([64, 64, 32], 2, [2, 2], false);
    let spec = assumed(GemmSpec { batch: Batch::Static(3), ..gemm_spec(192, 320, 64) }, cfg);
    let lowering = |xcds: u32| {
        let target = Target { xcds, ..amd(AmdArch::Gfx942, 304) };
        cfg.lowering(&crate::atoms::Device { target, costs: super::costs() })
    };
    let (one, eight) =
        (block_derived(gemm::<BF16>(&spec), &lowering(1)), block_derived(gemm::<BF16>(&spec), &lowering(8)));
    let total = one.len() as u64;
    assert_eq!(total, 3 * 5 * 3, "the grid");
    for l in 0..total {
        let block = crate::lower::emit::die_order(l, total, 8);
        assert_eq!(eight[l as usize], one[block as usize], "position {l} runs block {block}");
    }
    assert_ne!(eight, one, "the blocks are renumbered");
    assert!(one.iter().all(|v| !v.is_empty()), "the block index reaches the kernel");
    let text = || render(gemm::<BF16>(&spec), &lowering(1));
    assert_eq!(text(), text(), "a one-die program is deterministic");
}

/// An `if`'s compare is listed with its scalar: a predicate first met inside
/// another branch still guards a later `if` on it outside that branch, and
/// the kernel compiles where the toolchain is installed.
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40); "gfx1151")]
fn a_predicate_met_inside_a_branch_guards_a_later_if(target: Target) {
    use crate::build::{I32, Kernel, Sc};
    use crate::ir::{Const, Shape};
    let crate::atoms::TargetArch::Gpu(GpuArch::Amd(arch)) = target.arch else { unreachable!() };
    let prog = Kernel::record("nested_if", |k| {
        k.grid([Sc::from(4), Sc::from(1), Sc::from(1)]);
        k.warps(2);
        let tile = Shape::new(16, 16);
        let y = k.output::<I32>("y", 4 * 2 * tile.elems());
        let slot = k.block(0) * 2 + k.warp();
        let dst = k.view(y, slot * tile.elems(), [tile.cols, 1], tile, [None, None]);
        let (outer, inner) = (k.block(0).lt(2), k.warp().eq(0));
        let ones = k.fill::<I32>(tile, Const::Int(1));
        let twos = k.fill::<I32>(tile, Const::Int(2));
        k.if_(outer, |k| k.if_(inner.clone(), |k| k.store(dst, ones), |_| {}), |_| {});
        k.if_(inner, |k| k.store(dst, twos), |_| {});
    });
    let device = crate::atoms::Device { target: target.clone(), costs: crate::atoms::Costs::default() };
    let lowering = Lowering::new(&device);
    if let Some(object) = amd_object(&render(prog, &lowering), arch) {
        assert_eq!(&object[..4], b"\x7fELF");
    }
}

/// Every output parameter of `prog` after launching it under `lowering` on
/// the default device, `None` for inputs.
pub(super) fn on_device(prog: Program, lowering: &Lowering, params: &[Vec<f64>]) -> Vec<Option<Vec<f64>>> {
    let vars: Vec<(String, i64)> = prog.vars.iter().map(|v| (v.name.clone(), v.max)).collect();
    let vars: Vec<(&str, i64)> = vars.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    on_device_with(prog, lowering, params, &vars)
}

/// [`on_device`] with the program's variables bound to `vars`.
pub(super) fn on_device_with(
    prog: Program,
    lowering: &Lowering,
    params: &[Vec<f64>],
    vars: &[(&str, i64)],
) -> Vec<Option<Vec<f64>>> {
    launched(prog, lowering, params, vars, false)
}

/// [`on_device_with`], the program lowered for its target alone first and
/// launched as that body where `lowered`, as the tuner launches it.
fn launched(
    prog: Program,
    lowering: &Lowering,
    params: &[Vec<f64>],
    vars: &[(&str, i64)],
    lowered: bool,
) -> Vec<Option<Vec<f64>>> {
    let decl = prog.params.clone();
    let tensors: Vec<Tensor> = decl
        .iter()
        .zip(params)
        .map(|(p, v)| match p.dtype {
            ScalarDType::Int32 => Tensor::from_slice(v.iter().map(|&x| x as i32).collect::<Vec<_>>()),
            dtype => Tensor::from_slice(v.iter().map(|&x| x as f32).collect::<Vec<_>>()).cast(DType::Scalar(dtype)),
        })
        .collect();
    let refs: Vec<&Tensor> = tensors.iter().collect();
    let outs = match lowered {
        true => {
            let body = crate::lower::standalone(prog.clone(), lowering).unwrap().program;
            crate::launch::graph_launch_lowered(&prog, lowering, body, &refs).unwrap()
        }
        false => graph_launch_all(prog, lowering, &refs).unwrap(),
    };
    decl.iter()
        .zip(outs)
        .map(|(p, t)| {
            (p.kind != ParamKind::In).then(|| {
                t.prepare().unwrap().execute_with_vars(vars).unwrap();
                let mut bytes = vec![0u8; p.elems * p.dtype.bytes()];
                t.buffer().unwrap().copyout(&mut bytes).unwrap();
                super::decode(p.dtype, &bytes)
            })
        })
        .collect()
}

/// Each family on the GPU against the interpreter: within two 16-bit ulps
/// of the output scale (accumulation order differs), NaN where it is NaN.
fn check_on_device(target: &Target) {
    // The warpgroup families fill their rings by `cp.async`.
    let group = !target.group_mma.is_empty() && target.fill == Fill::CpAsync;
    let group = if group { group_families(target) } else { vec![] };
    for (name, prog, lowering) in families(target).into_iter().chain(group) {
        let params = inputs(&name, &prog);
        let vars: Vec<(&str, i64)> = prog.vars.iter().map(|v| (v.name.as_str(), v.max)).collect();
        let want = interp::run(&prog, params.clone(), &vars).unwrap();
        let got = on_device(prog, &lowering, &params);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let Some(g) = g else { continue };
            let bad = g
                .iter()
                .zip(w)
                .position(|(g, w)| !(g == w || g.is_nan() && w.is_nan() || (g - w).abs() <= 2e-2 * w.abs().max(1.0)));
            let worst = g.iter().zip(w).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max);
            eprintln!("{name}: output {i} max abs diff {worst:.3e}");
            assert!(bad.is_none(), "{name}: output {i}[{}] = {} vs {}", bad.unwrap(), g[bad.unwrap()], w[bad.unwrap()]);
        }
    }
}

/// The device's own target (any vendor with tables): every family's first
/// candidate computes what the interpreter computes. The remote gate for a
/// new GPU; skips without one.
#[test]
fn families_match_the_interpreter_on_the_device() {
    let Some(target) = super::device_target() else { return };
    check_on_device(&target);
}

/// One tensor as both operands: a kernel reading the same memory twice, as a
/// self-join does, gets the same bytes both times.
#[test]
fn an_operand_read_twice_matches_the_interpreter_on_the_device() {
    let Some(planner) = super::device_planner() else { return };
    let (m, k) = (512, 256);
    let cfg = config::gemm_cfg([256, 256, 64], 1, [2, 4], false);
    let cfg = crate::kernels::gemm::GemmCfg {
        schedule: planner.device.target.kslice().map_or(cfg.schedule, Schedule::ping_pong),
        ..cfg
    };
    let prog = gemm::<BF16>(&assumed(gemm_spec(m, m, k), cfg));
    let mut seed = 5;
    let a = super::rounded(ScalarDType::BFloat16, m * k, &mut seed, |x| x);
    let want = interp::run(&prog, vec![a.clone(), a.clone(), vec![0.0; m * m]], &[]).unwrap().remove(2);
    let t = Tensor::from_slice(a.iter().map(|&x| x as f32).collect::<Vec<_>>()).cast(DType::BFloat16);
    let out = Tensor::empty(&[m * m], DType::BFloat16);
    let out = crate::launch::graph_launch(prog, &cfg.lowering(&planner.device), &[&t, &t, &out]).unwrap();
    out.prepare().unwrap().execute().unwrap();
    let mut bytes = vec![0u8; m * m * 2];
    out.buffer().unwrap().copyout(&mut bytes).unwrap();
    for (i, (g, w)) in super::decode(ScalarDType::BFloat16, &bytes).iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 2e-2 * w.abs().max(1.0), "[{i}] = {g} vs {w}");
    }
}

/// A parameter the kernel writes shares storage with no other, since the body
/// declares its buffers `noalias`: parameters all read may be one tensor (the
/// self-join above), an output that is one of them, or a window into one, is
/// refused, realized or still lazy.
#[test]
fn a_launch_refuses_an_output_sharing_storage() {
    let (m, k) = (64, 32);
    let cfg = config::gemm_cfg([64, 64, 32], 1, [2, 2], false);
    let prog = gemm::<BF16>(&assumed(gemm_spec(m, m, k), cfg));
    let aliased = |tensors: &[&Tensor]| matches!(aliasing(&prog, tensors, &[]), Err(launch::Error::Aliased { .. }));
    let (a, b, out) = (
        Tensor::from_slice(vec![0.5f32; m * k]),
        Tensor::from_slice(vec![1.0f32; m * k]),
        Tensor::from_slice(vec![0.0f32; m * m]),
    );
    assert!(!aliased(&[&a, &a, &out]), "two inputs may be one tensor");
    assert!(aliased(&[&a, &b, &a]), "an input is not the output");
    let window = out.try_shrink([(0usize, m)]).unwrap();
    assert!(aliased(&[&window, &b, &out]), "a window into the output shares its storage");
    let lazy = a.try_add(&b).unwrap();
    assert!(!aliased(&[&lazy, &lazy, &out]) && aliased(&[&lazy, &b, &lazy]), "a lazy node is itself");
    // Channel windows of one buffer: apart only where both name their channels.
    let ranged = |ranges: &[Option<std::ops::Range<usize>>]| {
        matches!(aliasing(&prog, &[&out, &b, &out], ranges), Err(launch::Error::Aliased { .. }))
    };
    assert!(!ranged(&[Some(0..16), None, Some(16..32)]), "disjoint windows of the output's buffer");
    assert!(ranged(&[Some(0..17), None, Some(16..32)]), "overlapping windows");
    assert!(ranged(&[None, None, Some(16..32)]), "the whole buffer beside a window of it");
}

/// Each family lowered for its target alone and launched as that body, as
/// the tuner launches a candidate it fingerprinted, writes bit for bit what
/// the same program lowered at its launch writes.
#[test]
fn a_program_lowered_alone_runs_as_one_lowered_at_launch() {
    let Some(target) = super::device_target() else { return };
    for (name, prog, lowering) in families(&target) {
        let params = inputs(&name, &prog);
        let vars: Vec<(String, i64)> = prog.vars.iter().map(|v| (v.name.clone(), v.max)).collect();
        let vars: Vec<(&str, i64)> = vars.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let bits = |outs: Vec<Option<Vec<f64>>>| -> Vec<Option<Vec<u64>>> {
            outs.into_iter().map(|o| o.map(|v| v.iter().map(|x| x.to_bits()).collect())).collect()
        };
        let at_launch = bits(launched(prog.clone(), &lowering, &params, &vars, false));
        assert_eq!(bits(launched(prog, &lowering, &params, &vars, true)), at_launch, "{name}");
    }
}

/// The device's occupancy facts come from the device where it reports them
/// (SIMDs per CU and waves per SIMD on AMD, the register file and waves per
/// SM on CUDA), and agree with the architecture's defaults the host tests
/// plan with: a lattice ranked on the host is the one the device runs.
#[test]
fn the_device_reports_the_architectures_occupancy() {
    let Some(target) = super::device_target() else { return };
    let arch = Target::for_arch(target.arch.as_gpu().unwrap());
    assert_eq!(target.occupancy, arch.occupancy, "{:?}", target.arch);
    assert!(target.sms.is_some_and(|n| n > 0));
}

/// The RDNA data path on an NVIDIA GPU: register-staged fills into the
/// chunk layout, vector shared-memory gathers instead of `ldmatrix`, and
/// two-slot rings, measured against the interpreter (a device without
/// `cp.async` runs them in the family test).
#[test]
fn register_staged_families_match_on_cuda() {
    let Some(target) = super::cp_async_target() else { return };
    check_on_device(&Target { fill: Fill::Staged, ldmatrix: false, ..target });
}

/// The launches of every candidate the op layer may plan on the planner's
/// target, each with the shared memory its ranking admitted it with: the
/// GEMM lists of a large, a small-M and a ragged shape (the large one as
/// deep as the shortlist compiles where `shortlist_deep`), the attention
/// lists of every head size and both query regimes, the convolution lists
/// of every YOLO class (a split's merge after its kernel, no shared memory
/// of its own), and the nearest lists of a shallow, a middle and a deep
/// self-join under several metrics, floors and groups, and of the depths
/// that stream the rows (a last chunk overhanging 800), a row's least
/// alone and lists of 4 to 32.
fn ranked_launches(planner: &Planner, shortlist_deep: bool) -> Vec<(Launch, (usize, usize))> {
    let mut launches = vec![];
    for (m, n, k) in [(4096, 4096, 4096), (704, 512, 512), (1500, 1280, 5120), (37, 96, 48)] {
        for gated in [false, true] {
            let epilogue = Epilogue { gated, ..Epilogue::DEFAULT };
            let ranked = planner.gemm_ranked(1, m, n, k, &epilogue);
            let deep = if m == 4096 && shortlist_deep { config::SHORTLIST } else { 8 };
            for cfg in config::distinct(&ranked).take(deep) {
                let spec = assumed(GemmSpec { epilogue, ..gemm_spec(100, 96, cfg.tile[2] * 2) }, cfg);
                let launch =
                    (format!("{m}x{n}x{k} g{gated} {cfg:?}"), gemm::<BF16>(&spec), cfg.lowering(&planner.device));
                launches.push((launch, (cfg.smem_bytes(gated, 2), 0)));
            }
        }
    }
    for d in [32, 48, 64, 128] {
        for t in [1, 16, 100] {
            for cfg in first_eight(&planner.attention_ranked(2, t, 100, d, t > 1, false)) {
                let mask = AttnMask { causal: t > 1, ..AttnMask::default() };
                let spec = assumed(AttnSpec { kv_heads: 1, scale: 0.125, ..probe_spec(1, 2, t, 100, d, mask) }, cfg);
                let launch = (format!("d{d} t{t} {cfg:?}"), attention::<BF16>(&spec), cfg.lowering(&planner.device));
                launches.push((launch, (cfg.smem_bytes(d, false), 0)));
            }
        }
    }
    for class in super::conv::YOLO {
        let g = super::conv::yolo_geom(class);
        let [ho, wo] = g.out_hw();
        for c in conv_first_eight(planner, 1, ho * wo, &g, &Epilogue::DEFAULT) {
            let spec = assumed(
                ConvSpec {
                    batch: Batch::Static(1),
                    geom: g,
                    epilogue: Epilogue::DEFAULT,
                    split: c.split,
                    windows: Default::default(),
                },
                c.gemm,
            );
            for (i, (prog, lowering)) in spec.programs::<F16>(&planner.device).into_iter().enumerate() {
                let smem = if i == 0 { c.gemm.smem_bytes(false, 2) } else { 0 };
                launches.push(((format!("{g:?} {c:?} #{i}"), prog, lowering), (smem, 0)));
            }
        }
    }
    let (none, both) = (Floors::default(), Floors { row: true, col: true });
    for (d, metric, floors, groups, k) in [
        (16, Metric::ShiftedL2, none, false, 1),
        (64, Metric::L2, both, true, 1),
        (128, Metric::SquaredL2, none, true, 1),
        (512, Metric::NegDot, none, false, 1),
        (800, Metric::SquaredL2, both, true, 1),
        (1024, Metric::ShiftedL2, none, false, 1),
        (64, Metric::SquaredL2, none, false, 4),
        (128, Metric::NegDot, none, true, 16),
        (768, Metric::SquaredL2, none, false, 8),
        (768, Metric::NegDot, none, false, 32),
    ] {
        let dtype = ScalarDType::Float16;
        let p = NearestProblem { n: 1 << 16, m: 1 << 16, d, dtype, metric, floors, groups, k };
        for cfg in first_eight(&planner.nearest_ranked(p)) {
            let spec = assumed(
                NearestSpec {
                    n: 100,
                    m: 150,
                    d,
                    metric,
                    floors,
                    groups,
                    k,
                    live: Default::default(),
                    dtype: ScalarDType::BFloat16,
                },
                cfg,
            );
            let name = format!("nearest d{d} {metric:?} {floors:?} {groups} k{k} {cfg:?}");
            let launch = (name, nearest::<BF16>(&spec), Lowering::new(&planner.device));
            launches.push((launch, (cfg.smem_bytes(d, dtype), 0)));
        }
    }
    launches
}

/// The static shared memory a lowered program declares: its rings and any
/// scratch the lowering added (a relayout through shared memory).
fn shared_bytes(linear: &Arc<UOp>) -> usize {
    let local = |u: &Arc<UOp>| match u.op() {
        Op::Buffer(ops::Buffer { shape, arg }) if arg.addrspace == Some(svod_dtype::AddrSpace::Local) => Some(
            shape.vmax().try_int().expect("a committed size") as usize * u.dtype().scalar().expect("a type").bytes(),
        ),
        _ => None,
    };
    linear.toposort().iter().filter_map(local).sum()
}

/// Every candidate the op layer may plan ([`ranked_launches`]) lowers (the
/// tune store would otherwise time a failure), declaring exactly the shared
/// memory its ranking admitted it with: the rings as the config's
/// `smem_bytes` counts them, so a `Rejected::Smem` is the kernel's own
/// count — the probabilities' relayout pinned to the lane exchange where
/// the accumulator cannot feed the product, a kernel of a no-feed config
/// declares no scratch for them.
#[test_case(amd(AmdArch::Gfx1100, 48), false; "gfx1100")]
#[test_case(amd(AmdArch::Gfx1201, 64), true; "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40), false; "gfx1151")]
#[test_case(amd(AmdArch::Gfx942, 304), false; "gfx942")]
#[test_case(crate::atoms::sm86(), true; "sm86")]
#[test_case(hopper(), false; "hopper")]
fn every_candidate_lowers(target: Target, shortlist_deep: bool) {
    let planner = planner(target.clone());
    let (launches, admitted): (Vec<Launch>, Vec<(usize, usize)>) =
        ranked_launches(&planner, shortlist_deep).into_iter().unzip();
    let admitted: std::collections::HashMap<String, (usize, usize)> =
        launches.iter().map(|(name, ..)| name.clone()).zip(admitted).collect();
    each(launches, |name, prog, lowering| {
        let declared = shared_bytes(&linear(prog, &lowering));
        let (smem, _) = admitted[name];
        assert_eq!(declared, smem, "declares its admission's shared memory");
    });
}

/// The attention program carries the softmax forms its config declares: a
/// cast toward zero where bf16 probabilities are truncated (an f16 stream
/// rounds either way), a `Scale` where the rescale is skipped, and the row
/// sum after the P·V product exactly where `sum_after` puts it, whether the
/// probabilities are truncated or not, before the rescale otherwise.
#[test_case(crate::atoms::sm86(), false, (false, false, false), (false, false, false); "sm_86 plain")]
#[test_case(crate::atoms::sm86(), false, (false, true, false), (false, true, false); "sm_86 rescale skipped")]
#[test_case(crate::atoms::sm86(), false, (false, false, true), (false, false, true); "sm_86 rounded, sum after")]
#[test_case(amd(AmdArch::Gfx1201, 64), false, (true, true, true), (true, true, true); "gfx1201 truncated, sum after")]
#[test_case(amd(AmdArch::Gfx1201, 64), false, (true, true, false), (true, true, false); "gfx1201 truncated, sum before")]
#[test_case(amd(AmdArch::Gfx1201, 64), true, (true, true, false), (false, true, false); "gfx1201 f16 rounds")]
#[test_case(amd(AmdArch::Gfx1201, 64), true, (true, false, true), (false, false, true); "gfx1201 f16, sum after")]
fn attention_softmax_takes_the_declared_forms(
    target: Target,
    f16: bool,
    (truncate_p, skip_rescale, sum_after): (bool, bool, bool),
    (truncated, skipped, after): (bool, bool, bool),
) {
    use crate::ir::{BinaryOp, ReduceOp, Round, TileOp};
    let lead = planner(target.clone()).attention_ranked(8, 100, 100, 64, true, false)[0];
    let forms = Forms { truncate_p, skip_rescale, sum_after, ..lead.forms };
    let cfg = crate::kernels::attention::FaCfg { forms, ..lead };
    let mask = AttnMask { causal: true, ..AttnMask::default() };
    let spec = assumed(AttnSpec { kv_heads: 2, ..probe_spec(2, 4, 100, 100, 64, mask) }, cfg);
    let prog = if f16 { attention::<F16>(&spec) } else { attention::<BF16>(&spec) };
    let casts = tile_ops(&prog.body, &|op| matches!(op, TileOp::Cast { round: Round::Zero, .. }));
    let scales = tile_ops(&prog.body, &|op| matches!(op, TileOp::Binary { f: BinaryOp::Scale, .. }));
    assert_eq!((casts > 0, scales > 0), (truncated, skipped), "{casts} casts toward zero, {scales} scales");
    let ops = tile_ops_in_order(&prog.body);
    let products: Vec<usize> =
        ops.iter().enumerate().filter(|(_, op)| matches!(op, TileOp::Mma { .. })).map(|(i, _)| i).collect();
    let sum = ops.iter().position(|op| matches!(op, TileOp::Reduce { f: ReduceOp::Sum, .. })).expect("a row sum");
    // The first step's products: `q·kᵀ`, then `p·v`.
    assert!(products.len() >= 2);
    assert_eq!(sum > products[1], after, "sum at {sum}, products at {products:?}");
}

/// The tile ops of `block` in program order, recursively.
fn tile_ops_in_order(block: &crate::ir::Block) -> Vec<crate::ir::TileOp> {
    use crate::ir::Stmt;
    block.walk().filter_map(|(_, s)| if let Stmt::Let { op, .. } = s { Some(op.clone()) } else { None }).collect()
}

/// The tile ops of `block` (recursively) that `f` picks.
fn tile_ops(block: &crate::ir::Block, f: &dyn Fn(&crate::ir::TileOp) -> bool) -> usize {
    block.walk().filter(|(_, s)| matches!(s, crate::ir::Stmt::Let { op, .. } if f(op))).count()
}

/// A bf16 tile summed into f32 lowers to the pair dot product where the
/// target has it (RDNA3 on, gfx950), and widens each element elsewhere.
#[test_case(amd(AmdArch::Gfx1201, 64), true; "gfx1201")]
#[test_case(amd(AmdArch::Gfx950, 256), true; "gfx950")]
#[test_case(amd(AmdArch::Gfx942, 304), false; "gfx942")]
#[test_case(crate::atoms::sm86(), false; "sm_86")]
fn a_bf16_sum_in_f32_takes_the_pair_dot_product_where_it_exists(target: Target, dot2: bool) {
    use crate::build::{F32, Kernel};
    use crate::ir::{ReduceOp, Shape};
    assert_eq!(target.dot2_bf16, dot2);
    let (rows, cols) = (4usize, 128usize);
    let prog = Kernel::record("held_sum", |k| {
        k.warps(1);
        let x = k.input::<F32>("x", rows * cols);
        let y = k.output::<F32>("y", rows);
        let xv = k.view(x, 0, [cols, 1], Shape::new(rows, cols), [None, None]);
        let xr = k.load(xv);
        let held = k.cast_toward_zero::<BF16>(xr);
        let sum = k.reduce_f32(held, Axis::Row, ReduceOp::Sum);
        let yv = k.view(y, 0, [1, 1], Shape::new(rows, 1), [None, None]);
        k.store(yv, sum);
    });
    let ir = render(prog, &Lowering::new(&declared(target)));
    assert_eq!(ir.contains("@llvm.amdgcn.fdot2.f32.bf16("), dot2, "{ir}");
    // A lane's odd member out is widened on every target.
    assert!(dot2 || ir.contains("fpext bfloat"), "{ir}");
}

/// `Sync::Fence` statements in `block`, recursively.
fn fences(block: &crate::ir::Block<crate::ir::Laid>) -> usize {
    use crate::ir::{Stmt, Sync};
    block.walk().filter(|(_, s)| matches!(s, Stmt::Sync(Sync::Fence))).count()
}

/// The register-staged template fences every trip between its loads and its
/// products, and over two slots again between its products and its commit,
/// on every target that runs it; the fences are instructions only where the
/// scheduler would otherwise move the loads or the commit past the products
/// (RDNA), and the interpreter never sees them, so
/// `every_family_lowers_keeps_its_numbers_and_compiles` covers their
/// placement. One slot's commit needs none: a barrier holds it back.
#[test_case(AmdArch::Gfx1201, true; "gfx1201 fences")]
#[test_case(AmdArch::Gfx1100, true; "gfx1100 fences")]
#[test_case(AmdArch::Gfx942, false; "gfx942 keeps order")]
fn register_staged_trips_are_fenced(arch: AmdArch, emitted: bool) {
    let target = amd(arch, 64);
    assert_eq!(target.sync.commit_fence, emitted);
    let device = declared(target);
    for (stages, want) in [(2, 2), (1, 1)] {
        let cfg = config::gemm_cfg([64, 64, 32], stages, [2, 2], stages == 2);
        let tile = lowered_tile(gemm::<BF16>(&assumed(gemm_spec(130, 192, 128), cfg)), &cfg.lowering(&device));
        assert_eq!(
            fences(&tile.body),
            want,
            "{stages} slots: a fence after the loads, one more before a two-slot commit"
        );
    }
}

/// Whether some barrier in `asm` is reached with a global load in flight: one
/// issued since the last wait that left none outstanding (`s_wait_loadcnt
/// 0x0` and its merged forms on gfx12, `vmcnt(0)` before).
fn a_load_crosses_a_barrier(asm: &str) -> bool {
    let mut in_flight = false;
    for op in asm.lines().map(str::trim).filter(|l| !l.starts_with(';')) {
        if op.starts_with("global_load") || op.starts_with("buffer_load") {
            in_flight = true;
        } else if (op.starts_with("s_wait_loadcnt") && op.ends_with(" 0x0")) || op.contains("vmcnt(0)") {
            in_flight = false;
        } else if (op == "s_barrier" || op.starts_with("s_barrier_signal ")) && in_flight {
            return true;
        }
    }
    false
}

/// Whether the `clang` on `PATH` is ROCm's fork (`AMD clang version …`) of an
/// LLVM before 23, whose plain workgroup fence on RDNA waits only for LDS under
/// `-mcumode`; the fork's later LLVM waits for every load, as upstream does.
fn rocm_clang_before_23() -> bool {
    std::process::Command::new("clang").arg("--version").output().is_ok_and(|out| {
        let version = String::from_utf8_lossy(&out.stdout);
        let major = version
            .split_once("clang version ")
            .and_then(|(_, rest)| rest.split(|c: char| !c.is_ascii_digit()).next().and_then(|m| m.parse::<u32>().ok()));
        version.starts_with("AMD clang") && major.is_some_and(|m| m < 23)
    })
}

/// A tk barrier fences shared memory only, so the one-slot register-staged
/// trip's barrier between its products and its commit leaves the next step's
/// loads in flight. A plain workgroup release fence on RDNA would wait for
/// them first (`s_wait_loadcnt 0x0` on gfx12, `vmcnt(0)` on gfx11) under
/// upstream LLVM and ROCm's LLVM 23 on; ROCm's earlier LLVM waits only for
/// LDS there under `-mcumode`, so its plain fence leaves them in flight too
/// ([`rocm_clang_before_23`]). CDNA's fence never waited, and its code is
/// unchanged.
#[test_case(AmdArch::Gfx1201, true; "gfx1201")]
#[test_case(AmdArch::Gfx1151, true; "gfx1151")]
#[test_case(AmdArch::Gfx1100, true; "gfx1100")]
#[test_case(AmdArch::Gfx942, false; "gfx942")]
#[test_case(AmdArch::Gfx950, false; "gfx950")]
fn prefetch_loads_stay_in_flight_across_a_barrier(arch: AmdArch, rdna: bool) {
    let device = declared(amd(arch, 64));
    let cfg = config::gemm_cfg([64, 64, 32], 1, [2, 2], false);
    let ir = render(gemm::<BF16>(&assumed(gemm_spec(256, 256, 512), cfg)), &cfg.lowering(&device));
    let mmra = r#", !mmra !{!"amdgpu-synchronize-as", !"local"}"#;
    let fences = ir.matches("fence syncscope(\"workgroup\")").count();
    assert!(fences > 0 && ir.matches(mmra).count() == fences, "every barrier fence is LDS-only:\n{ir}");
    let Some(local) = amd_asm(&ir, arch) else { return };
    let plain = amd_asm(&ir.replace(mmra, ""), arch).expect("clang targets the arch");
    assert!(a_load_crosses_a_barrier(&local), "the next step's loads drain at the barrier:\n{local}");
    if rdna {
        let lds_only = rocm_clang_before_23();
        assert_eq!(
            a_load_crosses_a_barrier(&plain),
            lds_only,
            "a plain workgroup fence drains unless ROCm's clang before LLVM 23 (that clang: {lds_only}):\n{plain}"
        );
    } else {
        assert_eq!(local, plain, "the LDS-only fence changed CDNA code");
    }
}

/// `Relayout` statements of tiles in `block`, recursively; vectors are not
/// counted.
fn tile_relayouts(prog: &Program<crate::ir::Laid>, block: &crate::ir::Block<crate::ir::Laid>) -> usize {
    use crate::ir::{Stmt, TileOp};
    let tile = |src: &crate::ir::ValId| prog.value(*src).shape.rows > 1 && prog.value(*src).shape.cols > 1;
    block.walk().filter(|(_, s)| matches!(s, Stmt::Let { op: TileOp::Relayout { src }, .. } if tile(src))).count()
}

/// The probe's plain attention at head size `d` under `cfg` on `target`.
fn attention_at(target: &Target, cfg: crate::kernels::attention::FaCfg, d: usize) -> (Program, Lowering) {
    let spec = assumed(AttnSpec { scale: 0.125, ..probe_spec(4, 8, 2048, 2048, d, AttnMask::default()) }, cfg);
    let device = crate::atoms::Device { target: target.clone(), costs: crate::atoms::Costs::default() };
    (attention::<BF16>(&spec), cfg.lowering(&device))
}

/// Two atom rows per warp: the same tile over half the warps, each
/// reading every key and value fragment once for two atom rows of
/// products, at more registers a lane; it lowers and renders on both
/// vendors, and the planner admits it only where the warps divide the
/// query block.
#[test_case(crate::atoms::sm86(); "sm86")]
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
#[test_case(amd(AmdArch::Gfx942, 304); "gfx942")]
fn two_atom_rows_per_warp_lower(target: Target) {
    use crate::kernels::attention::{FaCfg, Forms, WARP_ROWS};
    let all = Forms { truncate_p: true, skip_rescale: true, raw_max: true, sum_after: true, bias_direct: false };
    // A wave of 64 needs key blocks twice as deep to give every thread of
    // the 16-row tile a chunk.
    let deep = if target.wave == 64 { 2 } else { 1 };
    for (d, bq, bkv) in [(64, 128, 32 * deep), (128, 128, 16 * deep), (64, 64, 64)] {
        let one = FaCfg { schedule: Schedule::ring(2, true), forms: all, ..FaCfg::new(bq, bkv, 2) };
        let two = FaCfg { warp_rows: 2 * WARP_ROWS, ..one };
        assert!(one.fits(&target, d, false) && two.fits(&target, d, false));
        assert_eq!(two.warps() * 2, one.warps());
        let (r1, r2) = (one.registers(&target, d, false).unwrap(), two.registers(&target, d, false).unwrap());
        assert!(r2 > r1 && r2 < 2 * r1, "{r1} -> {r2}: twice the accumulators, the queries and fills shared");
        let (prog, lowering) = attention_at(&target, two, d);
        assert!(!render(prog, &lowering).is_empty());
    }
    let odd = FaCfg { warp_rows: 2 * WARP_ROWS, ..FaCfg::new(16, 16, 2) };
    assert!(!odd.fits(&target, 64, false), "a 16-row block holds no 32-row warp");
    let keyed = FaCfg { warp_rows: 2 * WARP_ROWS, key_warps: 2, ..FaCfg::new(32, 16, 2) };
    assert!(!keyed.fits(&target, 64, false), "key warps share a block of one atom row warp");
}

/// Four warps of one 256-wide row each: every row's maximum, and its sum
/// instead where the maximum is positive, the sums taken under
/// [`Kernel::where_any`](crate::build::Kernel::where_any) (rows 1 and 3 of
/// [`voted_input`] pass, so warps 0 and 2 skip them).
fn voted_rows() -> Program {
    use crate::build::{CmpOp, F32, Kernel};
    use crate::ir::{ReduceOp, Shape};
    let (rows, d) = (4, 256);
    Kernel::record("voted", |k| {
        let x = k.input::<F32>("x", rows * d);
        let y = k.output::<F32>("y", rows);
        k.warps(rows as u32);
        let xv = k.view(x, 0, [d, 1], Shape::new(rows, d), [None, None]);
        let xs = k.load(xv);
        let most = k.reduce(xs, Axis::Row, ReduceOp::Max);
        let zero = k.zeros::<F32>(Shape::new(rows, 1));
        let positive = k.compare(zero, most, CmpOp::Lt);
        let [out] = k.where_any(positive, |k| [k.reduce(xs, Axis::Row, ReduceOp::Sum)], [most]);
        let yv = k.view(y, 0, [1, 1], Shape::new(rows, 1), [None, None]);
        k.store(yv, out);
    })
}

/// Small integers, every one of rows 0 and 2 negative, so their sums and
/// maxima are exact and only rows 1 and 3 take their sums.
fn voted_input() -> Vec<f64> {
    (0..4 * 256).map(|e| if (e / 256) % 2 == 0 { -1.0 - (e % 5) as f64 } else { (e % 7) as f64 - 3.0 }).collect()
}

/// What [`voted_rows`] computes from [`voted_input`]: rows 0 and 2 their
/// maxima, rows 1 and 3 their sums.
fn voted_want() -> Vec<f64> {
    let x = voted_input();
    (0..4)
        .map(|r| {
            let row = &x[r * 256..(r + 1) * 256];
            let most = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if most > 0.0 { row.iter().sum() } else { most }
        })
        .collect()
}

/// The interpreter takes a branch on a vote as the block's one warp: the
/// sums are found for every row and kept where the rows pass.
#[test]
fn a_branch_on_a_vote_keeps_the_otherwise_where_the_tile_is_clear() {
    let prog = voted_rows();
    let out = interp::run(&prog, vec![voted_input(), vec![0.0; 4]], &[]).unwrap();
    assert_eq!(out[1], voted_want());
}

/// A branch on a vote is a warp's vote on each target, behind a compiler
/// memory barrier; the kernel compiles where the toolchain is installed.
#[test_case(amd(AmdArch::Gfx1201, 64), "call i32 @llvm.amdgcn.ballot.i32(i1"; "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40), "call i32 @llvm.amdgcn.ballot.i32(i1"; "gfx1151")]
#[test_case(amd(AmdArch::Gfx942, 304), "call i64 @llvm.amdgcn.ballot.i64(i1"; "gfx942")]
#[test_case(crate::atoms::sm86(), "call i1 @llvm.nvvm.vote.any.sync(i32 -1, i1"; "sm_86")]
#[test_case(hopper(), "call i1 @llvm.nvvm.vote.any.sync(i32 -1, i1"; "sm_90")]
fn a_branch_on_a_vote_lowers_to_the_warps_vote(target: Target, vote: &str) {
    let prog = voted_rows();
    let device = declared(target.clone());
    let ir = render(prog, &Lowering::new(&device));
    let (pin, at) = (ir.find(r#"asm sideeffect "", "~{memory}"()"#), ir.find(vote));
    assert!(pin.zip(at).is_some_and(|(p, v)| p < v), "a pinned vote:\n{ir}");
    assert_eq!(ir.matches(vote).count(), 1, "one vote:\n{ir}");
    if let crate::atoms::TargetArch::Gpu(GpuArch::Amd(arch)) = target.arch
        && let Some(object) = amd_object(&ir, arch)
    {
        assert_eq!(&object[..4], b"\x7fELF");
    }
}

/// On the device the warps whose rows all fail skip the sums and keep their
/// maxima; the others take them: the interpreter's numbers exactly.
#[test]
fn a_branch_on_a_vote_matches_the_interpreter_on_the_device() {
    let Some(target) = super::device_target() else { return };
    let prog = voted_rows();
    let device = declared(target);
    let got = on_device(prog, &Lowering::new(&device), &[voted_input(), vec![0.0; 4]]);
    assert_eq!(got[1].as_deref(), Some(&voted_want()[..]));
}

/// The labels the conditional branches on a vote mask in `asm` jump to
/// (`s_cbranch_vccz`/`vccnz`, the vote's mask in VCC), and whether a global
/// load lies between each such label and the next barrier: the next step's
/// loads sunk past the branch, waited on before the commit.
fn loads_sunk_past_a_vote(asm: &str) -> Vec<(String, bool)> {
    let lines: Vec<&str> = asm.lines().map(str::trim).filter(|l| !l.starts_with(';')).collect();
    let targets = lines.iter().filter_map(|l| {
        let rest = l.strip_prefix("s_cbranch_vccz ").or_else(|| l.strip_prefix("s_cbranch_vccnz "))?;
        Some(rest.trim().to_string())
    });
    targets
        .map(|label| {
            let head = lines.iter().position(|l| l.starts_with(&format!("{label}:"))).expect("a branch target");
            let block = lines[head + 1..].iter().take_while(|l| !l.starts_with("s_barrier"));
            let sunk = block.clone().any(|l| l.starts_with("global_load"));
            (label, sunk)
        })
        .collect()
}

/// A resident nearest kernel's steady trip issues the next step's global
/// loads before its products and branches on a vote after them; the loads
/// are used only past the branch, and without the vote's memory barrier the
/// backend sinks them there, where the commit waits on them at once. They
/// stay at the head of the trip.
#[test_case(AmdArch::Gfx1201; "gfx1201")]
#[test_case(AmdArch::Gfx1151; "gfx1151")]
fn the_next_steps_loads_stay_above_a_vote(arch: AmdArch) {
    use crate::kernels::nearest::NearestCfg;
    let device = declared(amd(arch, 64));
    let cfg = NearestCfg { warp_rows: 32, ..NearestCfg::new(128, 16, 2) };
    let spec = assumed(
        NearestSpec {
            n: 32768,
            m: 32768,
            d: 256,
            metric: Metric::NegDot,
            floors: Floors::default(),
            groups: false,
            k: 1,
            live: Default::default(),
            dtype: ScalarDType::BFloat16,
        },
        cfg,
    );
    let ir = render(nearest::<BF16>(&spec), &Lowering::new(&device));
    let Some(asm) = amd_asm(&ir, arch) else { return };
    let votes = loads_sunk_past_a_vote(&asm);
    assert!(!votes.is_empty(), "a branch on a vote:\n{asm}");
    assert!(votes.iter().all(|(_, sunk)| !sunk), "{votes:?}:\n{asm}");
}

/// A nearest list's steady trip over two register-staged slots signals the
/// block barrier once it has committed the next step (RDNA4), runs its vote
/// and pushes, and waits at the trip's end: a branch lies between a signal
/// and the next wait. RDNA3 has no split barrier (clang crashes on the
/// halves there): its whole barrier waits at the trip's end.
#[test_case(AmdArch::Gfx1201, true; "gfx1201")]
#[test_case(AmdArch::Gfx1151, false; "gfx1151")]
fn a_list_trip_signals_before_its_vote_and_waits_after(arch: AmdArch, split: bool) {
    use crate::kernels::nearest::{LaneQueue, NearestCfg, Pow2};
    let target = amd(arch, 64);
    assert_eq!(target.sync.split_barrier, split);
    let device = declared(target);
    let lanes = LaneQueue { width: Pow2::of(2), depth: Pow2::of(4), passes: true };
    let cfg = NearestCfg { warp_rows: 16, lanes: Some(lanes), ..NearestCfg::new(64, 16, 2) };
    let spec = assumed(
        NearestSpec {
            n: 16384,
            m: 16384,
            d: 128,
            metric: Metric::NegDot,
            floors: Floors::default(),
            groups: false,
            k: 16,
            live: Default::default(),
            dtype: ScalarDType::BFloat16,
        },
        cfg,
    );
    let ir = render(nearest::<BF16>(&spec), &Lowering::new(&device));
    assert_eq!(ir.contains("@llvm.amdgcn.s.barrier.signal"), split, "{ir}");
    let Some(asm) = amd_asm(&ir, arch) else { return };
    let ops: Vec<&str> = asm.lines().map(str::trim).filter(|l| !l.starts_with(';')).collect();
    if !split {
        assert!(ops.contains(&"s_barrier"), "the whole barrier:\n{asm}");
        return;
    }
    let signals: Vec<usize> = (0..ops.len()).filter(|&i| ops[i].starts_with("s_barrier_signal ")).collect();
    let parted = signals.iter().any(|&at| {
        let rest = &ops[at + 1..];
        let wait = rest.iter().position(|op| op.starts_with("s_barrier_wait")).unwrap_or(rest.len());
        rest[..wait].iter().any(|op| op.starts_with("s_cbranch"))
    });
    assert!(parted, "a branch between a signal and its wait:\n{asm}");
}

/// Where the accumulator cannot feed the P·V product (RDNA3), the
/// probabilities reach it through the lane exchange, never shared scratch,
/// whatever the costs and whatever the masks: pinned
/// ([`crate::layouts::TileLayout::relayout`]), a kernel of the config
/// declares its rings alone. Under the Strix Halo's store
/// ([`super::gfx1151_store_costs`]) the 32×128 block of head size 64
/// exchanged them through lanes already, with and without a key mask (the
/// mask's lens row one coalesced read, a `[1,128]` row of i32, its 512
/// bytes four lines however the lanes split them), where a line-an-element
/// count had once tipped it onto the crossing the card refused at its 64 KB
/// of rings alone ("local memory (73728) exceeds limit (65536)") — the pin
/// takes that choice away, so the 64 KB-exact tile a card has room for is
/// admitted and nothing declares past the limit.
#[test_case(AttnMask::default(); "plain")]
#[test_case(AttnMask { key_mask: true, ..AttnMask::default() }; "key mask")]
fn the_probabilities_reach_pv_through_the_lanes_on_a_no_feed_target(mask: AttnMask) {
    let target = amd(AmdArch::Gfx1151, 40);
    let device = crate::atoms::Device { target: target.clone(), costs: super::gfx1151_store_costs() };
    let cfg = crate::kernels::attention::FaCfg::new(32, 128, 2);
    let spec = assumed(probe_spec(2, 4, 100, 100, 64, mask), cfg);
    let declared = shared_bytes(&linear(attention::<F16>(&spec), &cfg.lowering(&device)));
    assert_eq!(declared, cfg.smem_bytes(64, false), "its rings alone, at the target's whole 64 KB");
}

/// A ring filled in bulk reads an operand that is a view into a larger
/// buffer, whose address is no multiple of the 16 bytes a tensor map's
/// buffer starts on, over trips enough to refill every slot three times:
/// each slot's barrier is waited for on both parities. Its tiles, all
/// within the output, leave in bulk too where stored so.
#[test_case(Store::Direct; "stored direct")]
#[test_case(Store::Bulk; "stored in bulk")]
fn a_bulk_fill_reads_an_offset_view_on_the_device(store: Store) {
    let Some(planner) = super::device_planner() else { return };
    if !planner.device.target.sync.slot_barrier {
        return;
    }
    let (m, k) = (256, 1024);
    let cfg = crate::kernels::gemm::GemmCfg {
        tile: [128, 128, 64],
        warps: [8, 1],
        core: Core::Group,
        schedule: Schedule::bulk(4, true),
        order: Default::default(),
        tail: None,
        store,
        packed: false,
    };
    let prog = gemm::<BF16>(&assumed(gemm_spec(m, m, k), cfg));
    let mut seed = 5;
    let a = super::rounded(ScalarDType::BFloat16, m * k + 3, &mut seed, |x| x);
    let want = interp::run(&prog, vec![a[3..].to_vec(), a[3..].to_vec(), vec![0.0; m * m]], &[]).unwrap().remove(2);
    let whole = Tensor::from_slice(a.iter().map(|&x| x as f32).collect::<Vec<_>>()).cast(DType::BFloat16);
    whole.prepare().unwrap().execute().unwrap();
    let t = whole.try_shrink([(3, m * k + 3)]).unwrap();
    let out = Tensor::empty(&[m * m], DType::BFloat16);
    let out = crate::launch::graph_launch(prog, &cfg.lowering(&planner.device), &[&t, &t, &out]).unwrap();
    out.prepare().unwrap().execute().unwrap();
    let mut bytes = vec![0u8; m * m * 2];
    out.buffer().unwrap().copyout(&mut bytes).unwrap();
    for (i, (g, w)) in super::decode(ScalarDType::BFloat16, &bytes).iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 2e-2 * w.abs().max(1.0), "[{i}] = {g} vs {w}");
    }
}
