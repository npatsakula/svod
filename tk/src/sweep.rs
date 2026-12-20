//! The kernels the host sweep lowers, shared by the tests and the
//! `tk_digest` tool: every family the op layer plans per target
//! ([`families`], [`group_families`]) and, for a byte-identical refactor
//! gate, the wider set of the planner's shortlists and the attention,
//! convolution, norm, heads and probe variants ([`digested`]), all under
//! the declared costs ([`costs`]) so a ranking is the same on any machine;
//! the targets of the sweep ([`targets`]); their LLVM text ([`try_render`],
//! as a device compiles it [`try_source`]);
//! and digests of it compared across builds ([`digest`], [`diff`]).
//! Fixtures, not an API: hidden from the docs.

use svod_dtype::{AmdArch, CudaArch, GpuArch, ScalarDType};

use crate::atoms::{Core, Costs, Device, Target};
use crate::build::{BF16, F16, F32, I8, I32};
use crate::kernels::{Admitted, Spec};
use std::num::NonZeroUsize;

use crate::ir::{Program, Schedule, Var};
use crate::kernels::attention::{AttnMask, AttnSpec, Bias, CacheLayout, Chunk, CombineSpec, FaCfg, attention, combine};
use crate::kernels::conv::{ConvCfg, ConvGeom, ConvSpec};
use crate::kernels::gemm::{
    Epilogue, GemmCfg, GemmSpec, Scale, Store, TailPlan, TailSpec, TailSplit, TileOrder, gemm, gemm_tail,
};
use crate::kernels::heads::{HeadsSpec, Rope, heads};
use crate::kernels::nearest::{
    Floors, Live, Metric, NearestCfg, NearestMergeSpec, NearestSpec, Pow2, RescoreSpec, SelectCfg, SelectSpec, Way,
    nearest, nearest_merge, nearest_rescore, nearest_select,
};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm};
use crate::kernels::scatter::{ScatterSpec, scatter_add};
use crate::kernels::{Act, Batch};
use crate::lower::Lowering;
use crate::ops::config::{self, NearestProblem, Planner};

/// `spec` under `cfg` taken as admitted ([`Admitted::assume`]) by a
/// fixture: the sweeps
/// and the tests are the callers that vouch for the configs they build — the
/// planner's ranked ones and the variants of them whose lowering the sweep
/// exists to cover.
pub(crate) fn assumed<'t, S: Spec>(spec: S, cfg: S::Cfg) -> Admitted<'t, S> {
    // SAFETY: a fixture's kernels are rendered for their digest or checked
    // against the interpreter, on configs a test chose for that purpose.
    unsafe { Admitted::assume(spec, cfg) }
}

/// `spec` under the config `f` makes of its own, taken as admitted
/// ([`assumed`]).
#[cfg(test)]
pub(crate) fn reassumed<'t, S: Spec>(spec: Admitted<'t, S>, f: impl FnOnce(S::Cfg) -> S::Cfg) -> Admitted<'t, S> {
    let cfg = f(spec.cfg());
    assumed(spec.into_spec(), cfg)
}

/// Costs a test declares where it needs a ranking or an orientation: the
/// guessed sm_86-class fixture, the warpgroup step free.
pub(crate) fn costs() -> Costs {
    Costs { step_group: 0.0, ..crate::probe::GUESSED }
}

/// `target` under the declared [`costs`].
pub(crate) fn declared(target: Target) -> Device {
    Device { target, costs: costs() }
}

/// The planner of `target` under the declared [`costs`].
pub(crate) fn planner(target: Target) -> Planner {
    Planner::new(declared(target)).expect("a target with an SM count")
}

/// The front of a ranking: its first eight tiles, what a host test judges
/// a ranking by (the tuner's shortlist, which compiles on a device, runs
/// [`SHORTLIST`](crate::ops::config::SHORTLIST) deep).
pub(crate) fn first_eight<C: crate::ops::config::Tiled>(ranked: &[C]) -> Vec<C> {
    crate::ops::config::distinct(ranked).take(8).collect()
}

/// The convolution candidates of a ranking's [`first_eight`] under `epilogue`.
pub(crate) fn conv_first_eight(
    planner: &Planner,
    batches: usize,
    m: usize,
    g: &ConvGeom,
    epilogue: &Epilogue,
) -> Vec<ConvCfg> {
    planner.conv_splits(batches, m, g, &first_eight(&planner.conv_ranked(batches, m, g, epilogue)))
}

/// One launch of a family: its name, program and lowering.
pub type Launch = (String, Program, Lowering);

/// Kernels of parameters past `i32` elements, each path their addressing
/// takes through a fill: bounded rows and columns, a batch's stride past it, a
/// gathered row map. Rendered only: no machine here holds their operands.
pub fn past_i32(target: &Target) -> Vec<Launch> {
    let mut out: Vec<Launch> = vec![];
    let planner = planner(target.clone());
    let device = &planner.device;
    let (m, n, k) = (50_001, 50_001, 50_048);
    for (batches, stages) in [(1, 1), (2, 1), (2, 2)] {
        let base = planner.gemm_ranked(batches, m, n, k, &Epilogue::DEFAULT)[0];
        let cfg = GemmCfg { schedule: Schedule::ring(stages, base.unroll()), ..base };
        let spec = assumed(
            GemmSpec {
                m,
                n,
                k,
                batch: Batch::Static(batches),
                live_m: None,
                flat: None,
                epilogue: Epilogue::DEFAULT,
                windows: Default::default(),
            },
            cfg,
        );
        out.push((format!("gemm {batches} batches s{stages}"), gemm::<BF16>(&spec), cfg.lowering(device)));
    }
    for (n, m) in [(2_800_001, 1024), (1024, 2_800_001)] {
        let p = NearestProblem {
            n,
            m,
            d: 768,
            dtype: ScalarDType::Float16,
            metric: Metric::NegDot,
            floors: Floors::default(),
            groups: false,
            k: 1,
        };
        let cfg = planner.nearest_ranked(p)[0];
        let spec = assumed(
            NearestSpec {
                n,
                m,
                d: 768,
                metric: Metric::NegDot,
                floors: Floors::default(),
                groups: false,
                k: 1,
                live: Default::default(),
                dtype: ScalarDType::Float16,
            },
            cfg,
        );
        out.push((format!("nearest {n}x{m}"), nearest::<F16>(&spec), Lowering::new(device)));
    }
    let (t, tk, d) = (1, 1_000_003, 64);
    let mask = AttnMask { key_lens: true, ..AttnMask::default() };
    if let Some(&cfg) = planner.attention_ranked(8, t, tk, d, false, false).first() {
        let cfg = FaCfg { splits: 2, ..cfg };
        let cache = Some(CacheLayout { rows: 6, heads_total: 6, row_map: true, appended: 1, app_lens: false });
        let batch = Batch::var("b", 1, 3);
        let spec = assumed(
            AttnSpec {
                batch,
                t,
                tk,
                live_t: None,
                live_tk: None,
                heads: 4,
                kv_heads: 2,
                d,
                mask,
                cache,
                packed: false,
                scale: 0.125,
            },
            cfg,
        );
        out.push(("attention row map".to_string(), attention::<F16>(&spec), cfg.lowering(device)));
    }
    // The bias's fill meets the column bound its keys end inside a block of.
    let (t, tk) = (37, 20_000_003);
    if let Some(&cfg) = planner.attention_ranked(8, t, tk, d, false, true).first() {
        let mask = AttnMask { bias: Some(Bias::PerBatch), ..mask };
        let batch = Batch::Static(2);
        let spec = assumed(
            AttnSpec {
                batch,
                t,
                tk,
                live_t: None,
                live_tk: None,
                heads: 4,
                kv_heads: 2,
                d,
                mask,
                cache: None,
                packed: false,
                scale: 0.125,
            },
            cfg,
        );
        out.push(("attention bias".to_string(), attention::<F16>(&spec), cfg.lowering(device)));
    }
    // A gathered candidate's row, gated on the candidate and bounded in depth.
    let (metric, floors, live) = (Metric::SquaredL2, Floors::default(), Live::default());
    let spec = RescoreSpec { n: 100, m: 2_800_001, d: 770, cols: 20, metric, floors, live };
    out.push(("nearest rescore".to_string(), nearest_rescore(&spec), Lowering::new(device)));
    out
}

/// The first candidate the op layer plans for each kernel family on `target`.
pub(crate) fn families(target: &Target) -> Vec<Launch> {
    let mut out: Vec<Launch> = vec![];
    let mut push = |name: &str, prog: Program, lowering: Lowering| out.push((name.to_string(), prog, lowering));
    let planner = planner(target.clone());

    // Shapes stay small for the interpreter; the tiles are those planned
    // for a large GEMM, so the biggest register tiles are lowered too.
    let gemm_spec = |m, n, k, epilogue: Epilogue| {
        let cfg = planner.gemm_ranked(1, 4096, 4096, k, &epilogue)[0];
        assumed(
            GemmSpec {
                m,
                n,
                k,
                batch: Batch::Static(1),
                live_m: None,
                flat: None,
                epilogue,
                windows: Default::default(),
            },
            cfg,
        )
    };
    if target.atomic_add {
        let scatter = ScatterSpec { rows: 40, pairs: 300, d: 3 };
        push("scatter_add i32", scatter_add::<I32>(&scatter), Lowering::new(&planner.device));
        push("scatter_add f32", scatter_add::<F32>(&scatter), Lowering::new(&planner.device));
    }
    let plain = gemm_spec(130, 192, 128, Epilogue::DEFAULT);
    for (i, cfg) in first_eight(&planner.gemm_ranked(1, 4096, 4096, 4096, &plain.epilogue)).into_iter().enumerate() {
        let spec = assumed((*plain).clone(), cfg);
        push(&format!("gemm #{i} {:?}x{}", cfg.tile, cfg.stages()), gemm::<BF16>(&spec), cfg.lowering(&planner.device));
    }
    // One slot holds a tile twice as deep in the same shared memory.
    let one_slot = assumed((*plain).clone(), config::gemm_cfg([64, 64, 64], 1, [2, 2], false));
    push("gemm one slot", gemm::<BF16>(&one_slot), one_slot.cfg().lowering(&planner.device));
    // Rasters besides the default: row-major, and groups of three tile rows
    // over seven, the last group one row.
    for rows in [1, 3] {
        let order = TileOrder::grouped(rows).expect("a group of rows");
        let cfg = GemmCfg { order, ..config::gemm_cfg([32, 64, 64], 2, [1, 2], false) };
        let spec = assumed(GemmSpec { m: 200, n: 192, k: 128, ..(*plain).clone() }, cfg);
        push(&format!("gemm raster {rows}"), gemm::<BF16>(&spec), cfg.lowering(&planner.device));
    }
    // A tail split under an epilogue over a ragged grid of four tile rows
    // by three walked in groups of three, waves of five tiles: the waves'
    // run, the tail's partials over a run of slots and their merge.
    let tail = TailSplit::new(2).expect("a split");
    let order = TileOrder::grouped(3).expect("a group of rows");
    let cfg = GemmCfg { order, tail: Some(tail), ..config::gemm_cfg([64, 64, 64], 2, [2, 2], false) };
    let epilogue = Epilogue { bias: true, residual: true, act: Act::Gelu, ..Epilogue::DEFAULT };
    let spec = assumed(
        GemmSpec {
            m: 200,
            n: 160,
            k: 256,
            batch: Batch::Static(1),
            live_m: None,
            flat: None,
            epilogue,
            windows: Default::default(),
        },
        cfg,
    );
    let plan = TailPlan::new(12, 5, tail).expect("a tail");
    let parts = ["waves", "partials", "merge"];
    for (part, prog) in parts.into_iter().zip(gemm_tail::<BF16>(&TailSpec { gemm: spec, plan })) {
        let lowering = if part == "merge" { Lowering::new(&planner.device) } else { cfg.lowering(&planner.device) };
        push(&format!("gemm tail {part}"), prog, lowering);
    }
    if let Some(kslice) = target.kslice().and_then(NonZeroUsize::new) {
        let schedule = Schedule::PingPong { kslice };
        let cfg = GemmCfg { schedule, ..config::gemm_cfg([64, 64, 64], 1, [2, 4], false) };
        let crews = assumed((*plain).clone(), cfg);
        push("gemm two crews", gemm::<BF16>(&crews), cfg.lowering(&planner.device));
    }
    let swiglu = gemm_spec(70, 64, 64, Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT });
    push("gemm swiglu", gemm::<F16>(&swiglu), swiglu.cfg().lowering(&planner.device));
    let half_step = Epilogue { residual: true, act: Act::Gelu, scale: Some(Scale::new(0.5)), ..Epilogue::DEFAULT };
    let half_step =
        assumed(gemm_spec(100, 96, 256, half_step).into_spec(), planner.gemm_ranked(1, 300, 512, 256, &half_step)[0]);
    push("gemm gelu scale residual", gemm::<BF16>(&half_step), half_step.cfg().lowering(&planner.device));
    // The 8-bit integer core where the target has one: its products exact
    // into f32, over a whole tile two atoms deep and over a lone warp row.
    if target.geometry_of(ScalarDType::Int8).is_some() {
        let out_f32 = Epilogue { out_f32: true, ..Epilogue::DEFAULT };
        for cfg in [config::gemm_cfg([64, 64, 64], 2, [2, 2], true), config::gemm_cfg([32, 64, 64], 1, [1, 2], false)] {
            let spec = assumed(
                GemmSpec {
                    m: 130,
                    n: 192,
                    k: 256,
                    batch: Batch::Static(1),
                    live_m: None,
                    flat: None,
                    epilogue: out_f32,
                    windows: Default::default(),
                },
                cfg,
            );
            let name = format!("gemm int8 {:?}x{}", cfg.tile, cfg.stages());
            push(&name, gemm::<I8>(&spec), cfg.lowering(&planner.device));
        }
    }
    // A fused projection's queries and keys turned in its store, on the
    // planner's lead tile for ModernBERT's that turns heads of 64: six heads
    // of nine, positions wrapping every 50 rows.
    let turning = planner.gemm_ranked(1, 4096, 2304, 768, &Epilogue::DEFAULT).iter().copied().find(|c| c.turns(64));
    if let Some(cfg) = turning {
        let rope = crate::kernels::gemm::Rope { heads: 6, head_dim: 64, seq: 50, per_batch: false, norm: None };
        let epilogue = Epilogue { rope: Some(rope), ..Epilogue::DEFAULT };
        let spec = assumed(
            GemmSpec {
                m: 130,
                n: 576,
                k: 128,
                batch: Batch::Static(1),
                live_m: None,
                flat: None,
                epilogue,
                windows: Default::default(),
            },
            cfg,
        );
        push("gemm rope", gemm::<BF16>(&spec), cfg.lowering(&planner.device));
    }
    // The same projection's turned heads normed first, on the lead tile
    // that carries the norm (a head's row within one warp).
    let normed =
        crate::kernels::gemm::Rope { heads: 6, head_dim: 64, seq: 50, per_batch: false, norm: Some(Scale::new(1e-6)) };
    let epilogue = Epilogue { rope: Some(normed), ..Epilogue::DEFAULT };
    if let Some(&cfg) = planner.gemm_ranked(1, 4096, 576, 768, &epilogue).first() {
        let spec = assumed(
            GemmSpec {
                m: 130,
                n: 576,
                k: 128,
                batch: Batch::Static(1),
                live_m: None,
                flat: None,
                epilogue,
                windows: Default::default(),
            },
            cfg,
        );
        push("gemm normed rope", gemm::<BF16>(&spec), cfg.lowering(&planner.device));
    }

    // The planner's lead for the shape; a head size it plans no kernel for
    // has no family.
    let fa = |t, tk, d, mask: AttnMask, cache: Option<CacheLayout>, batch| {
        let cfg = *planner.attention_ranked(8, t, tk, d, mask.causal, mask.bias.is_some()).first()?;
        let splits = if cache.is_some() { 2 } else { 1 };
        let cfg = crate::kernels::attention::FaCfg { splits, ..cfg };
        Some(assumed(
            AttnSpec {
                batch,
                t,
                tk,
                live_t: None,
                live_tk: None,
                heads: 4,
                kv_heads: 2,
                d,
                mask,
                cache,
                packed: false,
                scale: 0.125,
            },
            cfg,
        ))
    };
    let causal = AttnMask { causal: true, ..AttnMask::default() };
    for d in [64, 128] {
        let Some(spec) = fa(100, 100, d, causal, None, Batch::Static(2)) else { continue };
        for (i, cfg) in first_eight(&planner.attention_ranked(8, 100, 100, d, true, false)).into_iter().enumerate() {
            let spec = assumed((*spec).clone(), cfg);
            let name = format!("attention d{d} causal #{i} {}x{}x{}", cfg.bq, cfg.bkv, cfg.stages());
            push(&name, attention::<BF16>(&spec), cfg.lowering(&planner.device));
        }
    }
    let masked = AttnMask { key_lens: true, key_mask: true, ..AttnMask::default() };
    let spec = fa(37, 75, 64, masked, None, Batch::var("b", 1, 2)).expect("d 64 plans");
    push("attention d64 key masks", attention::<F16>(&spec), spec.cfg().lowering(&planner.device));
    // ModernBERT's: a packed projection under a key mask and a band.
    let banded = AttnMask { key_mask: true, window: Some((32, 32)), ..AttnMask::default() };
    let spec =
        fa(100, 100, 64, banded, None, Batch::Var(Var { name: "b".into(), min: 1, max: 2 })).expect("d 64 plans");
    let spec = spec.map(|spec| AttnSpec { packed: true, ..spec });
    push("attention d64 packed", attention::<BF16>(&spec), spec.cfg().lowering(&planner.device));
    // The bias streams through its own ring slot; its 75 keys end inside a
    // key block, so the ring's fill meets the column bound.
    let biased = AttnMask { key_lens: true, bias: Some(Bias::PerBatch), ..AttnMask::default() };
    let spec = fa(37, 75, 64, biased, None, Batch::Static(2)).expect("d 64 plans with a bias");
    push("attention d64 bias", attention::<F16>(&spec), spec.cfg().lowering(&planner.device));
    let cache = CacheLayout { rows: 6, heads_total: 6, row_map: true, appended: 1, app_lens: false };
    let lens = AttnMask { key_lens: true, ..AttnMask::default() };
    let spec = fa(1, 150, 64, lens, Some(cache), Batch::var("b", 1, 3)).expect("d 64 plans");
    push("attention d64 cache", attention::<F16>(&spec), spec.cfg().lowering(&planner.device));
    let cfg = crate::kernels::attention::FaCfg {
        key_warps: 4,
        splits: 2,
        ..crate::kernels::attention::FaCfg::new(16, 16, 2)
    };
    let spec = assumed(spec.into_spec(), cfg);
    push("attention d64 cache key warps", attention::<F16>(&spec), spec.cfg().lowering(&planner.device));
    // Key warps re-hold the biased score tile through their own regions of
    // the relayout scratch where the core's accumulator cannot feed a product.
    let spec = spec.map(|spec| AttnSpec { mask: AttnMask { bias: Some(Bias::PerBatch), ..lens }, ..spec });
    push("attention d64 cache key warps bias", attention::<F16>(&spec), spec.cfg().lowering(&planner.device));
    let merge = CombineSpec {
        batch: spec.batch.clone(),
        t: 1,
        live_t: None,
        heads: 4,
        d: 64,
        splits: 2,
        cfg: NormCfg { br: 4 },
    };
    push("attention combine", combine::<F16>(&merge), Lowering::new(&planner.device));

    for (name, kind, d, residual, bias) in [
        ("layer norm", Norm::Layer, 1024, true, true),
        ("layer norm 768", Norm::Layer, 768, false, false),
        ("rms norm", Norm::Rms, 512, false, false),
    ] {
        let cfg = config::norm_candidates(d)[0];
        let spec = NormSpec {
            norm: kind,
            rows: 37,
            d,
            batch: Batch::Static(1),
            live_rows: None,
            eps: 1e-5,
            residual,
            bias,
            cfg,
        };
        push(name, norm::<BF16>(&spec), Lowering::new(&planner.device));
    }

    for d in [64, 128] {
        let cfg = config::heads_candidates(d)[0];
        let spec = HeadsSpec {
            batch: Batch::Static(2),
            t: 20,
            live_t: None,
            heads: 4,
            kv_heads: 2,
            d,
            q_norm: true,
            k_norm: true,
            eps: 1e-6,
            rope: Some(Rope { per_batch: false }),
            cfg,
        };
        push(&format!("heads d{d}"), heads::<BF16>(&spec), Lowering::new(&planner.device));
    }

    // The tiles planned for a large self-join, over a ragged small one; a
    // row's least alone, and lists of its least scores.
    let both = Floors { row: true, col: true };
    for (name, d, metric, floors, groups, k) in [
        ("nearest squared l2", 64, Metric::SquaredL2, Floors::default(), false, 1),
        ("nearest l2 floors", 16, Metric::L2, both, false, 1),
        ("nearest groups", 32, Metric::ShiftedL2, Floors::default(), true, 1),
        ("nearest neg dot col floor", 64, Metric::NegDot, Floors { row: false, col: true }, false, 1),
        ("nearest streamed neg dot", 800, Metric::NegDot, Floors::default(), false, 1),
        ("nearest streamed l2 floors groups", 512, Metric::L2, both, true, 1),
        ("nearest 4 squared l2", 64, Metric::SquaredL2, Floors::default(), false, 4),
        ("nearest 16 l2 floors groups", 32, Metric::L2, both, true, 16),
        ("nearest 8 streamed neg dot", 768, Metric::NegDot, Floors::default(), false, 8),
        ("nearest 32 streamed shifted l2 groups", 512, Metric::ShiftedL2, Floors::default(), true, 32),
        ("nearest 64 queued squared l2", 64, Metric::SquaredL2, Floors::default(), false, 64),
        ("nearest 100 queued l2 floors groups", 32, Metric::L2, both, true, 100),
        ("nearest 256 queued streamed neg dot", 256, Metric::NegDot, Floors::default(), false, 256),
        ("nearest 48 registers l2 floors", 64, Metric::L2, both, false, 48),
    ] {
        let p = NearestProblem { n: 1 << 16, m: 1 << 16, d, dtype: ScalarDType::Float16, metric, floors, groups, k };
        // A named way's first config, else the ranking's first.
        let way = |c: &&NearestCfg| match name {
            _ if name.contains("queued") => c.queue().is_some(),
            _ if name.contains("registers") => c.list == Way::Registers,
            _ => true,
        };
        let Some(&cfg) = planner.nearest_ranked(p).iter().find(way) else { continue };
        let spec = assumed(
            NearestSpec {
                n: 100,
                m: 150,
                d,
                metric,
                floors,
                groups,
                k,
                live: Live::default(),
                dtype: ScalarDType::BFloat16,
            },
            cfg,
        );
        push(name, nearest::<BF16>(&spec), Lowering::new(&planner.device));
    }
    // Over 8-bit rows scaled per row, where the target has the core: the
    // planner's first config of each way, and a split.
    let int8 = [
        ("nearest int8 squared l2", 128, Metric::SquaredL2, Floors::default(), false, 1),
        ("nearest int8 streamed neg dot", 800, Metric::NegDot, Floors::default(), false, 1),
        ("nearest int8 16 l2 floors groups", 64, Metric::L2, both, true, 16),
        ("nearest int8 8 streamed neg dot", 768, Metric::NegDot, Floors::default(), false, 8),
        ("nearest int8 64 queued squared l2", 64, Metric::SquaredL2, Floors::default(), false, 64),
    ];
    for (name, d, metric, floors, groups, k) in
        int8.into_iter().filter(|_| target.geometry_of(ScalarDType::Int8).is_some())
    {
        let d = planner.nearest_depth(d, ScalarDType::Int8).expect("an 8-bit core");
        let dtype = ScalarDType::Int8;
        let p = NearestProblem { n: 1 << 16, m: 1 << 16, d, dtype, metric, floors, groups, k };
        let way = |c: &&NearestCfg| !name.contains("queued") || c.queue().is_some();
        let streamed = |c: &&NearestCfg| name.contains("streamed") == c.bk.is_some();
        let ranked = planner.nearest_ranked(p);
        let Some(&cfg) = ranked.iter().filter(way).find(streamed).or(ranked.iter().find(way)) else { continue };
        let spec = assumed(
            NearestSpec {
                n: 100,
                m: 150,
                d,
                metric,
                floors,
                groups,
                k,
                live: Live::default(),
                dtype: ScalarDType::Int8,
            },
            cfg,
        );
        push(name, nearest::<I8>(&spec), Lowering::new(&planner.device));
    }
    // A reranked search's exact pass: a ragged depth, floors, rows bound at launch.
    let n_var = Var { name: "n".into(), min: 1, max: 100 };
    for (name, metric, floors, live) in [
        ("nearest rescore l2 floors", Metric::L2, Floors { row: true, col: true }, Live::default()),
        (
            "nearest rescore live neg dot",
            Metric::NegDot,
            Floors::default(),
            Live { rows: Some((n_var.clone(), 0)), k: None },
        ),
    ] {
        let spec = RescoreSpec { n: 100, m: 150, d: 100, cols: 20, metric, floors, live };
        push(name, nearest_rescore(&spec), Lowering::new(&planner.device));
    }
    if target.geometry_of(ScalarDType::Int8).is_some() {
        let cfg = NearestCfg { splits: 2, ..NearestCfg::streamed(32, 32, 64, 2) };
        let (metric, floors, live) = (Metric::SquaredL2, Floors::default(), Live::default());
        let spec = assumed(
            NearestSpec { n: 100, m: 90, d: 128, metric, floors, groups: true, k: 8, live, dtype: ScalarDType::Int8 },
            cfg,
        );
        push("nearest int8 8 split", nearest::<I8>(&spec), Lowering::new(&planner.device));
    }
    // Split over the candidates (shares of one tile and of two), and a merge
    // of shares, of a least alone and of lists: in registers, the longest
    // there, and queued.
    let queued = Way::Queued(Pow2::of(32));
    for (k, list, name) in
        [(1, Way::Registers, ""), (8, Way::Registers, " 8"), (64, Way::Registers, " 64"), (256, queued, " 256 queued")]
    {
        let cfg = NearestCfg { splits: 2, list, ..NearestCfg::streamed(32, 32, 32, 2) };
        let (metric, floors, live) = (Metric::L2, Floors::default(), Live::default());
        let spec = assumed(
            NearestSpec { n: 100, m: 90, d: 64, metric, floors, groups: true, k, live, dtype: ScalarDType::BFloat16 },
            cfg,
        );
        push(&format!("nearest{name} split"), nearest::<BF16>(&spec), Lowering::new(&planner.device));
        let merge = NearestMergeSpec { n: 300, splits: 3, metric: Metric::L2, k, live: Live::default() };
        push(&format!("nearest{name} merge"), nearest_merge(&merge), Lowering::new(&planner.device));
    }

    // A score matrix, and its listing into empty lists of 100 and of 1024
    // (carried lists hold an order the scratch inputs would not).
    let select = SelectCfg { warps: 4, queue: 2, filter: false };
    let cfg = NearestCfg { list: Way::Matrix(select), ..NearestCfg::new(64, 32, 2) };
    let (metric, live) = (Metric::L2, Live::default());
    let spec = assumed(
        NearestSpec {
            n: 100,
            m: 150,
            d: 64,
            metric,
            floors: both,
            groups: true,
            k: 100,
            live,
            dtype: ScalarDType::BFloat16,
        },
        cfg,
    );
    push("nearest matrix", nearest::<BF16>(&spec), Lowering::new(&planner.device));
    for (k, queue, name) in [(100, 2, "100"), (100, 4, "100 queue 4"), (1024, 8, "1024")] {
        let select = SelectCfg { queue, ..select };
        let b = SelectSpec {
            n: 100,
            cols: 150,
            k,
            metric: Metric::L2,
            first: true,
            cfg: select,
            live: Live::default(),
            wide: select.wide(planner.device.target.wave),
            filter: None,
            shares: 1,
        };
        push(&format!("nearest select {name}"), nearest_select(&b), Lowering::new(&planner.device));
    }
    // Rows and lists bound at launch: a register list and a queued one, a
    // split and its merge, a score matrix's panel past its first row and its
    // listing into empty lists (carried lists hold an order the scratch
    // inputs would not).
    let var = |name: &str, max: i64| Var { name: name.into(), min: 1, max };
    let live = |from: usize, k: i64| Live { rows: Some((var("n", 100), from)), k: Some(var("k", k)) };
    for (name, d, k, queued) in [("nearest live 16", 64, 16, false), ("nearest live queued 256", 256, 256, true)] {
        let p = NearestProblem {
            n: 1 << 16,
            m: 1 << 16,
            d,
            dtype: ScalarDType::Float16,
            metric: Metric::SquaredL2,
            floors: both,
            groups: true,
            k,
        };
        let way = |c: &&NearestCfg| c.queue().is_some() == queued && c.select().is_none();
        let Some(&cfg) = planner.nearest_ranked(p).iter().find(way) else { continue };
        let (metric, floors, live) = (Metric::SquaredL2, both, live(0, k as i64));
        let spec = assumed(
            NearestSpec { n: 100, m: 150, d, metric, floors, groups: true, k, live, dtype: ScalarDType::Float16 },
            cfg,
        );
        push(name, nearest::<F16>(&spec), Lowering::new(&planner.device));
    }
    let cfg = NearestCfg { splits: 2, ..NearestCfg::streamed(32, 32, 32, 2) };
    let (metric, floors) = (Metric::NegDot, Floors::default());
    let spec = assumed(
        NearestSpec {
            n: 100,
            m: 90,
            d: 64,
            metric,
            floors,
            groups: false,
            k: 8,
            live: live(0, 8),
            dtype: ScalarDType::BFloat16,
        },
        cfg,
    );
    push("nearest live split", nearest::<BF16>(&spec), Lowering::new(&planner.device));
    let merge = NearestMergeSpec { n: 100, splits: 3, metric, k: 8, live: live(0, 8) };
    push("nearest live merge", nearest_merge(&merge), Lowering::new(&planner.device));
    let cfg = NearestCfg { list: Way::Matrix(select), ..NearestCfg::new(64, 32, 2) };
    let (metric, live) = (Metric::L2, live(30, 100));
    let spec = assumed(
        NearestSpec {
            n: 64,
            m: 150,
            d: 64,
            metric,
            floors: both,
            groups: true,
            k: 100,
            live: live.clone(),
            dtype: ScalarDType::BFloat16,
        },
        cfg,
    );
    push("nearest live matrix panel", nearest::<BF16>(&spec), Lowering::new(&planner.device));
    let wide = select.wide(planner.device.target.wave);
    let b =
        SelectSpec { n: 64, cols: 150, k: 100, metric, first: true, cfg: select, live, wide, filter: None, shares: 1 };
    push("nearest live select", nearest_select(&b), Lowering::new(&planner.device));
    // Filtered: the trips' leasts stored beside the scores, a listing bound
    // by them, in shares and merged.
    let filtered = SelectCfg { queue: 1, filter: true, ..select };
    let cfg = NearestCfg { list: Way::Matrix(filtered), splits: 2, ..NearestCfg::new(64, 32, 2) };
    let (metric, live) = (Metric::NegDot, Live::default());
    let spec = assumed(
        NearestSpec {
            n: 100,
            m: 300,
            d: 64,
            metric,
            floors: both,
            groups: true,
            k: 2,
            live: live.clone(),
            dtype: ScalarDType::Float16,
        },
        cfg,
    );
    push("nearest matrix filtered", nearest::<F16>(&spec), Lowering::new(&planner.device));
    let (wide, filter) = (filtered.wide(planner.device.target.wave), Some(32));
    let b = SelectSpec { n: 100, cols: 300, k: 2, metric, first: true, cfg: filtered, live, wide, filter, shares: 3 };
    push("nearest select filtered shares", nearest_select(&b), Lowering::new(&planner.device));

    let silu_bias = Epilogue { bias: true, act: Act::Silu, ..Epilogue::DEFAULT };
    for (name, g, images) in [
        ("conv 3x3", geom([12, 12], 64, 64, 3, 1, 1, 1), 2),
        ("conv 3x3 stride 2 split", geom([16, 16], 128, 64, 3, 2, 1, 1), 1),
    ] {
        let [ho, wo] = g.out_hw();
        let cfgs = conv_first_eight(&planner, 1, images * ho * wo, &g, &silu_bias);
        let c = cfgs.iter().find(|c| (c.split > 1) == name.ends_with("split")).unwrap_or(&cfgs[0]);
        let spec = assumed(
            ConvSpec {
                batch: Batch::Static(images),
                geom: g,
                epilogue: silu_bias,
                split: c.split,
                windows: Default::default(),
            },
            c.gemm,
        );
        for (i, (prog, lowering)) in spec.programs::<F16>(&planner.device).into_iter().enumerate() {
            push(&format!("{name} #{i}"), prog, lowering);
        }
    }
    out
}

/// An H100 SXM: sm_90 with 132 SMs.
pub(crate) fn hopper() -> Target {
    Target { sms: Some(132), ..Target::for_arch(GpuArch::Cuda(CudaArch { major: 9, minor: 0 })) }
}

/// GEMM tiles on Hopper's warpgroup core: one to four warpgroups down the
/// rows, one or two across, every swizzle span (16-, 32- and 64-deep rings
/// are 32-, 64- and 128-byte rows), a 96-wide tile of three `n32` and a
/// `k` of several trips, tiles staged through their rings on the way out,
/// stored from them in bulk, and rings filled in bulk; then attentions of
/// one and two warpgroups, their rings filled by chunks and in bulk (a bias
/// tile beside the keys stays its threads' chunks). Shapes stay small for
/// the interpreter.
pub(crate) fn group_families(target: &Target) -> Vec<Launch> {
    let planner = planner(target.clone());
    let (direct, staged, flushed) = (Store::Direct, Store::Staged, Store::Bulk);
    let (ring, bulk) = (Schedule::ring as fn(usize, bool) -> Schedule, Schedule::bulk as fn(usize, bool) -> Schedule);
    let tiles: [([usize; 3], [u32; 2], Schedule, Store); 16] = [
        ([128, 128, 64], [8, 1], ring(3, false), direct),
        ([128, 256, 64], [8, 1], ring(2, false), direct),
        ([64, 128, 32], [4, 1], ring(3, false), direct),
        ([64, 64, 16], [4, 1], ring(3, false), direct),
        ([128, 96, 64], [8, 1], ring(2, false), direct),
        ([256, 128, 64], [16, 1], ring(2, false), direct),
        ([128, 256, 64], [8, 2], ring(2, false), direct),
        ([128, 128, 64], [8, 1], ring(4, false), staged),
        ([64, 128, 32], [4, 1], ring(4, false), staged),
        ([128, 256, 64], [8, 2], ring(4, false), staged),
        ([128, 128, 64], [8, 1], bulk(4, true), direct),
        ([64, 128, 32], [4, 1], bulk(3, false), direct),
        ([64, 64, 16], [4, 1], bulk(3, false), direct),
        ([128, 256, 64], [8, 2], bulk(4, false), staged),
        ([128, 128, 64], [8, 1], ring(4, false), flushed),
        ([128, 256, 64], [8, 2], bulk(4, false), flushed),
    ];
    tiles
        .into_iter()
        .map(|(tile, warps, schedule, store)| {
            let cfg =
                GemmCfg { tile, warps, core: Core::Group, schedule, order: TileOrder::DEFAULT, tail: None, store };
            assert!(cfg.fits(target), "{cfg:?} fits the warpgroup core");
            // A bulk store takes rows whole 16-byte chunks apart: two tiles
            // across, the lower row of tiles cut at the output's edge.
            let n = if store == Store::Bulk { 2 * tile[1] } else { tile[1] - 3 };
            let (m, k) = (tile[0] + 2, 3 * tile[2]);
            let spec = assumed(
                GemmSpec {
                    m,
                    n,
                    k,
                    batch: Batch::Static(1),
                    live_m: None,
                    flat: None,
                    epilogue: Epilogue::DEFAULT,
                    windows: Default::default(),
                },
                cfg,
            );
            let fill = if matches!(schedule, Schedule::Bulk { .. }) { " bulk" } else { "" };
            let store = match store {
                Store::Direct => "",
                Store::Staged => " staged",
                Store::Bulk => " flushed",
            };
            let name = format!("group gemm {:?} {:?}{fill}{store}", cfg.tile, cfg.warps);
            (name, gemm::<BF16>(&spec), cfg.lowering(&planner.device))
        })
        .chain(group_attentions(target, &planner.device))
        .collect()
}

/// [`group_families`]' attentions over 128 keys, whole key blocks (a bulk
/// fill takes no bounded window), two heads over one; the biased one's
/// keys end at loaded lengths, so only its bias tile is filled in bulk. A
/// bulk ring of two warpgroups comes in both protocols: its trips meeting
/// at the block barrier, and its slots left ([`Schedule::leaving`]).
fn group_attentions(target: &Target, device: &Device) -> Vec<Launch> {
    let (ring, bulk) = (Schedule::ring as fn(usize, bool) -> Schedule, Schedule::bulk as fn(usize, bool) -> Schedule);
    let plain = AttnMask::default();
    let causal = AttnMask { causal: true, ..plain };
    let biased = AttnMask { bias: Some(Bias::PerBatch), key_lens: true, ..plain };
    let cases: [(usize, usize, usize, usize, Schedule, AttnMask, &str); 5] = [
        (128, 64, 64, 64, ring(3, false), causal, " causal"),
        (128, 64, 64, 64, bulk(3, false), causal, " bulk causal"),
        (128, 128, 64, 128, bulk(3, true), plain, " bulk"),
        (128, 128, 32, 64, bulk(2, false).leaving(), causal, " bulk causal left"),
        (128, 64, 64, 64, bulk(3, false), biased, " bulk bias"),
    ];
    let launch = |(t, bq, bkv, d, schedule, mask, how): (usize, usize, usize, usize, Schedule, AttnMask, &str)| {
        let cfg = FaCfg { core: Core::Group, schedule, ..FaCfg::new(bq, bkv, schedule.stages()) };
        assert!(cfg.fits(target, d, mask.bias.is_some()), "{cfg:?} fits the warpgroup core");
        let (batch, scale) = (Batch::Static(1), 0.125);
        let spec = AttnSpec {
            batch,
            t,
            tk: 128,
            live_t: None,
            live_tk: None,
            heads: 2,
            kv_heads: 1,
            d,
            mask,
            cache: None,
            packed: false,
            scale,
        };
        let name = format!("group attention [{bq}, {bkv}] d{d}{how}");
        (name, attention::<BF16>(&assumed(spec, cfg)), cfg.lowering(device))
    };
    cases.into_iter().map(launch).collect()
}

/// An AMD GPU with `cus` compute units and 64 KB of LDS per workgroup; a
/// CDNA3 one is an MI300X of eight dies.
pub(crate) fn amd(arch: AmdArch, cus: u32) -> Target {
    let xcds = if arch.is_cdna() { 8 } else { 1 };
    Target { sms: Some(cus), xcds, ..Target::for_arch(GpuArch::Amd(arch)) }
}

/// A square-kernel convolution of `cin` to `cout` channels over `hw`, its
/// stride, padding and dilation the same along both axes.
pub(crate) fn geom(hw: [usize; 2], cin: usize, cout: usize, k: usize, s: usize, p: usize, d: usize) -> ConvGeom {
    ConvGeom { h: hw[0], w: hw[1], cin, cout, kernel: [k, k], stride: [s, s], pad: [p, p], dilation: [d, d] }
}

/// `(cin, cout, k, [h, w], stride)` of the YOLO26x dense 3×3 convolution
/// classes at 640², padded `k / 2`.
pub(crate) const YOLO: [(usize, usize, usize, [usize; 2], usize); 9] = [
    (192, 192, 3, [40, 40], 1),
    (96, 96, 3, [80, 80], 1),
    (384, 384, 3, [160, 160], 2),
    (768, 768, 3, [80, 80], 2),
    (96, 192, 3, [320, 320], 2),
    (48, 48, 3, [160, 160], 1),
    (768, 768, 3, [40, 40], 2),
    (384, 96, 3, [80, 80], 1),
    (768, 96, 3, [20, 20], 1),
];

pub(crate) fn yolo_geom((cin, cout, k, hw, s): (usize, usize, usize, [usize; 2], usize)) -> ConvGeom {
    geom(hw, cin, cout, k, s, k / 2, 1)
}

#[cfg(test)]
pub(crate) fn device(target: &Target) -> svod_dtype::DeviceSpec {
    match target.arch {
        GpuArch::Cuda(_) => svod_dtype::DeviceSpec::Cuda { device_id: 0 },
        GpuArch::Amd(_) => svod_dtype::DeviceSpec::Amd { device_id: 0 },
        GpuArch::Metal(_) => svod_dtype::DeviceSpec::Metal { device_id: 0 },
    }
}

/// The lowered instruction list of `prog`.
#[cfg(test)]
pub(crate) fn linear(prog: Program, lowering: &Lowering) -> std::sync::Arc<svod_ir::UOp> {
    let params = prog
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| svod_ir::UOp::param(i, p.elems, svod_dtype::DType::Scalar(p.dtype), None))
        .collect();
    let name = prog.name.clone();
    let lowered = crate::lower::lower(prog, lowering, params, device(&lowering.device.target))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    lowered.linear
}

/// LLVM text of `prog` for its lowering's target.
#[cfg(test)]
pub(crate) fn render(prog: Program, lowering: &Lowering) -> String {
    let name = prog.name.clone();
    try_render(prog, lowering).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// `render`, a renderer's error returned. Through [`crate::lower::render`], so
/// the program's own rolled loops carry their hint.
pub fn try_render(prog: Program, lowering: &Lowering) -> Result<String, svod_codegen::Error> {
    let name = prog.name.clone();
    crate::lower::render(prog, lowering)
        .map_err(|e| svod_codegen::Error::InvalidGraph { reason: format!("{name}: {e}") })
}

/// The text a device compiles of `prog` [`standalone`](crate::lower::standalone):
/// on AMD its SOURCE stage, line table and listing included
/// ([`Lowered::source`](crate::lower::Lowered::source)), elsewhere [`try_render`]'s.
pub fn try_source(prog: Program, lowering: &Lowering) -> Result<String, svod_codegen::Error> {
    let GpuArch::Amd(arch) = lowering.device.target.arch else { return try_render(prog, lowering) };
    let name = prog.name.clone();
    let failed = |e: crate::lower::Error| svod_codegen::Error::InvalidGraph { reason: format!("{name}: {e}") };
    let program = crate::lower::standalone(prog, lowering).and_then(|l| l.source(arch)).map_err(failed)?;
    let svod_ir::Op::Program(svod_ir::ops::Program { source: Some(source), .. }) = program.op() else {
        unreachable!("a rendered PROGRAM")
    };
    let svod_ir::Op::Source(svod_ir::ops::Source { code, .. }) = source.op() else { unreachable!("a SOURCE stage") };
    Ok(code.clone())
}

/// The targets of the refactor sweep, by the names the gate files them
/// under: one of each CUDA generation and AMD family tk has kernels for.
pub fn targets() -> Vec<(&'static str, Target)> {
    let cuda = |major, minor, sms| Target::offline(GpuArch::Cuda(CudaArch { major, minor }), sms, 1);
    vec![
        ("sm_86", Target::card("rtx3060").expect("a listed card")),
        ("sm_89", cuda(8, 9, 76)),
        ("sm_90", hopper()),
        ("sm_100", cuda(10, 0, 148)),
        ("sm_120", cuda(12, 0, 84)),
        ("gfx1100", amd(AmdArch::Gfx1100, 96)),
        ("gfx1151", amd(AmdArch::Gfx1151, 40)),
        ("gfx1201", amd(AmdArch::Gfx1201, 64)),
        ("gfx942", amd(AmdArch::Gfx942, 304)),
        ("gfx950", amd(AmdArch::Gfx950, 256)),
    ]
}

/// Attention masks and caches beyond [`families`]': segments, windows,
/// chunks, key masks, biases, odd head sizes, and decode and prefill steps
/// over a cache with and without a row map and appended rows. Each is
/// `(name, t, tk, d, mask, cache, batch)`.
#[allow(clippy::type_complexity)]
fn attention_variants() -> Vec<(String, usize, usize, usize, AttnMask, Option<CacheLayout>, Batch)> {
    let var = |max| Batch::var("b", 1, max);
    let m = AttnMask::default();
    let lens = AttnMask { key_lens: true, ..m };
    let chunk = AttnMask { chunk: Some(Chunk { size: 32, left: Some(1), right: 0 }), ..lens };
    let mut cases = vec![
        ("seg".into(), 100, 100, 64, AttnMask { seg_start: true, ..m }, None, var(4)),
        ("seg_causal_lens".into(), 100, 100, 64, AttnMask { seg_start: true, causal: true, ..lens }, None, var(4)),
        ("seg_d128".into(), 100, 100, 128, AttnMask { seg_start: true, ..m }, None, var(4)),
        ("window_lens".into(), 100, 100, 64, AttnMask { window: Some((32, 0)), ..lens }, None, var(4)),
        ("chunk_lens".into(), 100, 100, 64, chunk, None, var(4)),
        ("keymask_lens_seg".into(), 37, 75, 64, AttnMask { key_mask: true, seg_start: true, ..lens }, None, var(2)),
        ("bias_lens".into(), 37, 75, 64, AttnMask { bias: Some(Bias::PerBatch), ..lens }, None, Batch::Static(2)),
        ("plain_d32".into(), 100, 100, 32, m, None, Batch::Static(1)),
        ("causal_d48".into(), 16, 100, 48, AttnMask { causal: true, ..m }, None, Batch::Static(1)),
    ];
    for row_map in [false, true] {
        for (appended, app_lens) in [(0, false), (4, true)] {
            let cache = CacheLayout { rows: 6, heads_total: 6, row_map, appended, app_lens };
            let tag = format!("rm{}_app{appended}", row_map as u8);
            cases.push((format!("decode_{tag}"), 1, 150, 64, lens, Some(cache), var(3)));
            cases.push((format!("prefill_{tag}"), 8, 150, 64, lens, Some(cache), var(3)));
        }
    }
    cases
}

/// Every kernel the refactor gate renders on `target`: [`families`] (and
/// [`group_families`] on a warpgroup core), the planner's GEMM shortlists
/// on four shapes plain and gated, the first eight attention configs per
/// head size and query count, the [attention variants](attention_variants)
/// with their key splits (and warpgroup tiles on a warpgroup core), the
/// YOLO convolution candidates with their merges, every norm and heads
/// candidate, and the device probes' programs. Shapes stay small; the
/// tiles are those planned for the large shapes.
pub fn digested(target: &Target) -> Vec<Launch> {
    let planner = planner(target.clone());
    let device = planner.device.clone();
    let group = !target.group_mma.is_empty();
    let mut out = families(target);
    if group {
        out.extend(group_families(target));
    }
    for (m, n, k) in [(4096, 4096, 4096), (704, 512, 512), (1500, 1280, 5120), (37, 96, 48)] {
        for gated in [false, true] {
            let epilogue = Epilogue { gated, ..Epilogue::DEFAULT };
            let ranked = planner.gemm_ranked(1, m, n, k, &epilogue);
            let deep = if m == 4096 { config::SHORTLIST } else { 8 };
            for cfg in config::distinct(&ranked).take(deep) {
                let spec = assumed(
                    GemmSpec {
                        m: 100,
                        n: 96,
                        k: cfg.tile[2] * 2,
                        batch: Batch::Static(1),
                        live_m: None,
                        flat: None,
                        epilogue,
                        windows: Default::default(),
                    },
                    cfg,
                );
                // A tail split's config names the kernel its tiles run whole.
                let name = format!("gemm {m}x{n}x{k} g{gated} {:?}", GemmCfg { tail: None, ..cfg });
                out.push((name, gemm::<BF16>(&spec), cfg.lowering(&device)));
            }
        }
    }
    for d in [32, 48, 64, 128] {
        for t in [1, 16, 100] {
            for cfg in first_eight(&planner.attention_ranked(2, t, 100, d, t > 1, false)) {
                let mask = AttnMask { causal: t > 1, ..AttnMask::default() };
                let spec = assumed(
                    AttnSpec {
                        batch: Batch::Static(1),
                        t,
                        tk: 100,
                        live_t: None,
                        live_tk: None,
                        heads: 2,
                        kv_heads: 1,
                        d,
                        mask,
                        cache: None,
                        packed: false,
                        scale: 0.125,
                    },
                    cfg,
                );
                out.push((format!("fa d{d} t{t} {cfg:?}"), attention::<BF16>(&spec), cfg.lowering(&device)));
            }
        }
    }
    for (name, t, tk, d, mask, cache, batch) in attention_variants() {
        let ranked = planner.attention_ranked(8, t, tk, d, mask.causal, mask.bias.is_some());
        let mut cfgs: Vec<FaCfg> = vec![];
        for cfg in first_eight(&ranked).into_iter().take(4) {
            for splits in if cache.is_some() { vec![1, 2] } else { vec![1] } {
                cfgs.push(FaCfg { splits, ..cfg });
            }
        }
        if cache.is_some() {
            cfgs.push(FaCfg { key_warps: 4, splits: 2, ..FaCfg::new(16, 16, 2) });
        }
        let wide_rows = target.geometry_on(Core::Wide).map(|atom| atom.m as usize);
        for (bq, bkv, warp_rows) in wide_rows.into_iter().flat_map(|m| [(4 * m, m, m), (2 * m, 2 * m, m)]) {
            let cfg = FaCfg { core: Core::Wide, warp_rows, ..FaCfg::new(bq, bkv, 2) };
            if cfg.fits(target, d, mask.bias.is_some()) && cache.is_none_or(|c| c.appended == 0) {
                cfgs.push(cfg);
            }
        }
        if group {
            for (bq, bkv) in [(64, 64), (128, 64), (64, 128)] {
                let cfg = FaCfg { core: Core::Group, ..FaCfg::new(bq, bkv, 2) };
                if cfg.fits(target, d, mask.bias.is_some()) && cache.is_none_or(|c| c.appended == 0) {
                    cfgs.push(cfg);
                }
            }
        }
        for cfg in cfgs {
            let spec = assumed(
                AttnSpec {
                    batch: batch.clone(),
                    t,
                    tk,
                    live_t: None,
                    live_tk: None,
                    heads: 4,
                    kv_heads: 2,
                    d,
                    mask,
                    cache,
                    packed: false,
                    scale: 0.125,
                },
                cfg,
            );
            out.push((format!("fa {name} {cfg:?}"), attention::<F16>(&spec), cfg.lowering(&device)));
        }
    }
    for class in YOLO {
        let g = yolo_geom(class);
        let [ho, wo] = g.out_hw();
        for c in conv_first_eight(&planner, 1, ho * wo, &g, &Epilogue::DEFAULT) {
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
            for (i, (prog, lowering)) in spec.programs::<F16>(&device).into_iter().enumerate() {
                out.push((format!("conv {g:?} {c:?} #{i}"), prog, lowering));
            }
        }
    }
    for d in [512, 1024, 2048] {
        for cfg in config::norm_candidates(d) {
            let spec = NormSpec {
                norm: Norm::Rms,
                rows: 37,
                d,
                batch: Batch::Static(1),
                live_rows: None,
                eps: 1e-5,
                residual: true,
                bias: false,
                cfg,
            };
            out.push((format!("rms d{d} {cfg:?}"), norm::<BF16>(&spec), Lowering::new(&device)));
        }
    }
    for d in [64, 128] {
        for cfg in config::heads_candidates(d) {
            let spec = HeadsSpec {
                batch: Batch::Static(2),
                t: 20,
                live_t: None,
                heads: 4,
                kv_heads: 2,
                d,
                q_norm: true,
                k_norm: true,
                eps: 1e-6,
                rope: Some(Rope { per_batch: false }),
                cfg,
            };
            out.push((format!("heads d{d} {cfg:?}"), heads::<BF16>(&spec), Lowering::new(&device)));
        }
    }
    let probes = crate::probe::probes(target).expect("the probes build");
    let cached = crate::probe::cache_probes(target).expect("the cache probes build").into_iter().map(|(_, p)| p);
    for probe in probes.into_iter().chain(cached) {
        for (i, candidate) in probe.candidates.iter().enumerate() {
            for (j, (prog, lowering)) in candidate.iter().enumerate() {
                out.push((format!("{} {i} {j}", probe.op), prog.clone(), lowering.clone()));
            }
        }
    }
    unique(out)
}

/// `launches` with every repeated name numbered (`name #2`, …) after its first.
pub(crate) fn unique(launches: Vec<Launch>) -> Vec<Launch> {
    let mut seen = std::collections::HashMap::<String, usize>::new();
    launches
        .into_iter()
        .map(|(name, prog, lowering)| {
            let n = seen.entry(name.clone()).or_default();
            *n += 1;
            let name = if *n == 1 { name } else { format!("{name} #{n}") };
            (name, prog, lowering)
        })
        .collect()
}

/// The rankings the planner makes on `target` for the shapes [`digested`]
/// draws from and a few more: GEMMs plain and gated, attention per head
/// size, query and key count with and without a causal mask or a bias, the
/// YOLO convolutions and their splits, nearest self-joins resident and
/// streamed. A ranking change moves no kernel's text but what the tuner
/// chooses among.
pub fn rankings(target: &Target) -> String {
    let planner = planner(target.clone());
    let mut s = String::new();
    for (m, n, k) in [(4096, 4096, 4096), (704, 512, 512), (1500, 1280, 5120), (37, 96, 48), (128, 4096, 1024)] {
        for gated in [false, true] {
            let epilogue = Epilogue { gated, ..Epilogue::DEFAULT };
            s += &format!("gemm {m}x{n}x{k} {gated}: {:?}\n", &*planner.gemm_ranked(1, m, n, k, &epilogue));
        }
    }
    for d in [32, 64, 128] {
        for (t, tk) in [(1, 150), (16, 100), (100, 100), (2048, 2048)] {
            for (causal, bias) in [(false, false), (true, false), (false, true)] {
                let ranked = planner.attention_ranked(8, t, tk, d, causal, bias);
                s += &format!("fa d{d} {t} {tk} {causal} {bias}: {:?}\n", &*ranked);
            }
        }
    }
    for class in YOLO {
        let g = yolo_geom(class);
        let [ho, wo] = g.out_hw();
        let ranked = planner.conv_ranked(1, ho * wo, &g, &Epilogue::DEFAULT);
        s += &format!("conv {g:?}: {:?}\n", &*ranked);
        s += &format!("splits: {:?}\n", planner.conv_splits(1, ho * wo, &g, &ranked[..ranked.len().min(8)]));
    }
    let self_join = |d, metric, k| {
        let dtype = ScalarDType::Float16;
        NearestProblem { n: 1 << 16, m: 1 << 16, d, dtype, metric, floors: Floors::default(), groups: false, k }
    };
    for d in [16, 64, 256, 512, 1024] {
        for metric in [Metric::SquaredL2, Metric::NegDot] {
            let p = self_join(d, metric, 1);
            let ranked = planner.nearest_ranked(p);
            s += &format!("nearest d{d} {metric:?}: {:?}\n", &*ranked);
            let split = planner.nearest_splits(&p, &first_eight(&ranked));
            s += &format!("splits: {split:?}\n");
        }
    }
    for (d, k) in [(128, 4), (256, 16), (768, 8), (768, 32)] {
        let p = self_join(d, Metric::SquaredL2, k);
        let ranked = planner.nearest_ranked(p);
        s += &format!("nearest d{d} k{k}: {:?}\n", &*ranked);
        s += &format!("splits: {:?}\n", planner.nearest_splits(&p, &first_eight(&ranked)));
    }
    s
}

/// The 64-bit FNV-1a digest of `text`: stable across builds, platforms and
/// toolchains, unlike `std`'s hasher.
pub fn digest(text: &[u8]) -> u64 {
    text.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Two digest indexes (`name`, digest) of one target compared by name.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Diff {
    /// In both, digests differing.
    pub changed: Vec<String>,
    /// Only in the first.
    pub removed: Vec<String>,
    /// Only in the second.
    pub added: Vec<String>,
}

impl Diff {
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.removed.is_empty() && self.added.is_empty()
    }
}

/// What differs from `a` to `b`, each list in `a`'s (then `b`'s) order.
pub fn diff(a: &[(String, u64)], b: &[(String, u64)]) -> Diff {
    let (in_a, in_b): (std::collections::HashMap<_, _>, std::collections::HashMap<_, _>) =
        (a.iter().map(|(n, d)| (n, d)).collect(), b.iter().map(|(n, d)| (n, d)).collect());
    Diff {
        changed: a.iter().filter(|(n, d)| in_b.get(n).is_some_and(|e| *e != d)).map(|(n, _)| n.clone()).collect(),
        removed: a.iter().filter(|(n, _)| !in_b.contains_key(n)).map(|(n, _)| n.clone()).collect(),
        added: b.iter().filter(|(n, _)| !in_a.contains_key(n)).map(|(n, _)| n.clone()).collect(),
    }
}
