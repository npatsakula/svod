//! The op layer's decisions on the host: which plan each shape, dtype and
//! target gets, and which requests are errors rather than fallbacks.

mod cpu;

use std::sync::Arc;

use svod_dtype::{AmdArch, DType, DeviceSpec, GpuArch, MetalFamily};
use svod_ir::SInt;
use svod_tensor::{Tensor, Variable};
use test_case::test_case;

use super::conv::geom;
use super::tune::Select;
use super::{costs, first_eight, gemm_spec, planner, self_join};
use crate::atoms::{Core, Costs, Device, Fill, Target, sm86};
use crate::build::BF16 as BF16T;
use crate::ir::Schedule;
use crate::kernels::LiveRows;
use crate::kernels::attention::{FaCfg, Forms, WARP_ROWS, narrowest_warp_rows};
use crate::kernels::conv::ConvCfg;
use crate::kernels::gemm::{Epilogue, GemmCfg, GemmSpec, Scale, Store, gemm};
use crate::kernels::nearest::{Floors, Metric, NearestCfg};
use crate::kernels::rows::NormCfg;
use crate::ops::attention::{descend, split_ranked};
use crate::ops::config::{self, Planner, SHORTLIST, Tiled, gemm_cfg};
use crate::ops::shape::{self, Extent, Fallback, Plan, extent};
use crate::ops::{self as tk, Act, Attn, Cache, Error, KeyMask, Linear, Qkv};
use crate::sweep::{amd, assumed};
use crate::tune::Compiled;

const BF16: DType = DType::BFloat16;

fn ext(dims: &[usize]) -> Extent {
    Extent::static_dims(dims)
}

fn ext_vars(dims: &[usize], vars: &[bool]) -> Extent {
    Extent { dims: dims.to_vec(), vars: vars.to_vec() }
}

/// The planner of `device`, whose target reports its SM count.
fn planned(device: Device) -> Planner {
    Planner::new(device).expect("a target with an SM count")
}

/// A target without an SM count has no planner: every ranking scales by it.
#[test]
fn a_target_without_an_sm_count_has_no_planner() {
    let target = Target { sms: None, ..sm86() };
    assert!(Planner::new(Device { target, costs: costs() }).is_none());
    assert_eq!(planned(Device { target: sm86(), costs: costs() }).sms(), 28);
}

/// The candidates of a plan that takes the kernel.
fn kernel_plan<C>(plan: Plan<C>) -> Arc<[C]> {
    match plan {
        Plan::Kernel(list) => list,
        Plan::Graph(why) => panic!("graph: {why:?}"),
    }
}

/// The untuned pick of a plan: its first candidate.
fn first<C: Clone>(plan: Plan<C>) -> Result<C, Fallback> {
    match plan {
        Plan::Kernel(c) => Ok(c[0].clone()),
        Plan::Graph(why) => Err(why),
    }
}

/// A target with a matrix core and no tables.
fn apple() -> Target {
    Target { sms: Some(10), ..Target::for_arch(GpuArch::Metal(MetalFamily::Apple(9))) }
}

// ---- linear ------------------------------------------------------------------------

/// The config measured fastest at 4096³ on the 3060 (25.4 TFLOP/s): the
/// 128×128 tile and three 32-deep slots over eight warps.
const BIG_MEASURED: GemmCfg = gemm_cfg([128, 128, 32], 3, [2, 4], false);

/// A list the planner offers for `k` on `target`: not empty, each config
/// once, lowering there with its ring in shared memory and dividing `k`;
/// its untested shortlist one pipeline per output tile and warp grid.
fn assert_valid(list: &[GemmCfg], target: &Target, k: usize, gated: bool) {
    assert!(!list.is_empty(), "{list:?}");
    for (i, c) in list.iter().enumerate() {
        assert!(c.fits(target) && k.is_multiple_of(c.tile[2]), "{c:?}");
        assert!(c.smem_bytes(gated, 2) <= target.smem_bytes, "{c:?}");
        assert!(!list[..i].contains(c), "{c:?} twice");
    }
    let short = first_eight(list);
    for (i, c) in short.iter().enumerate() {
        assert!(!short[..i].iter().any(|o| o.tile[..2] == c.tile[..2] && o.warps == c.warps), "{short:?}");
    }
}

/// Every shape the kernel takes on sm_86 plans a valid list (a reduction dim
/// off 32 takes 16-deep steps); the rest keep the graph for their reason.
/// A config whose accumulators and one matrix-core depth of operands pass
/// a lane's registers never compiles clean, so the ranking drops it: a
/// 256×96 tile over two warps (384 accumulators a lane on sm_86), never a
/// 64×64 one over four, gated or not.
#[test_case(sm86(), false; "sm_86")]
#[test_case(sm86(), true; "sm_86 gated")]
#[test_case(amd(AmdArch::Gfx1201, 64), false; "gfx1201")]
fn the_ranking_drops_what_a_lane_cannot_hold(target: Target, gated: bool) {
    let ranked = planner(target.clone()).gemm_ranked(1, 704, 1536, 512, &Epilogue { gated, ..Epilogue::DEFAULT });
    let halves = if gated { 2 } else { 1 };
    assert!(ranked.iter().all(|c| {
        let (acc, live) = c.live_registers(&target, halves).unwrap();
        target.occupancy.holds(acc, live)
    }));
    let has = |tile: [usize; 3], warps: [u32; 2]| ranked.iter().any(|c| c.tile == tile && c.warps == warps);
    assert_eq!((has([256, 96, 32], [2, 1]), has([64, 64, 32], [2, 2])), (false, true));
}

/// A warpgroup pipeline whose ring holds its output tile is ranked with its
/// staged twin right behind it, which stands for no tile and so is never
/// the untuned pick; a ring too small for the tile, a tail split and the
/// warp-level core carry none. A ring of products in flight carries its
/// bulk-filled twin alike where the target fills in bulk, and every variant
/// follows a config of its tile.
#[test_case(crate::sweep::hopper(), true; "sm_90")]
#[test_case(sm86(), false; "sm_86")]
#[test_case(amd(AmdArch::Gfx942, 304), false; "gfx942")]
fn a_staged_store_is_a_twin_of_its_warpgroup_pipeline(target: Target, staged: bool) {
    let ranked = planner(target.clone()).gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let twins: Vec<usize> = (0..ranked.len()).filter(|&i| ranked[i].store == Store::Staged).collect();
    assert_eq!(!twins.is_empty(), staged, "{target:?}");
    for i in twins {
        let (twin, plain) = (ranked[i], ranked[i - 1]);
        assert_eq!(GemmCfg { store: Store::Direct, ..twin }, plain, "behind its pipeline");
        assert!(twin.core == Core::Group && twin.stages_output(2) && twin.tail.is_none(), "{twin:?}");
        assert!(!twin.represents() && twin.tile() == plain.tile() && twin.fits(&target), "{twin:?}");
    }
    let plain = |c: &&GemmCfg| c.core == Core::Group && c.store == Store::Direct && c.tail.is_none();
    for c in ranked.iter().filter(plain) {
        let twin = GemmCfg { store: Store::Staged, ..*c };
        assert_eq!(ranked.contains(&twin), c.stages_output(2), "{c:?}");
    }
    assert!(config::representatives(&ranked).iter().all(|c| c.store == Store::Direct));
    let bulk = |c: &GemmCfg| matches!(c.schedule, Schedule::Bulk { .. });
    for c in ranked.iter().filter(|c| c.core == Core::Group && c.tail.is_none() && !bulk(c)) {
        let filled = target.sync.slot_barrier && crate::schedule::in_flight(target.fill, Core::Group, c.stages());
        assert_eq!(c.twins(&ranked).iter().any(bulk), filled, "{c:?}");
    }
    variants_follow(&ranked);
}

/// Every config of a ranking that stands for no tile follows, on its own
/// tile, one that does: a variant reaches the tuner only as a twin.
fn variants_follow<C: Tiled + std::fmt::Debug>(ranked: &[C]) {
    for (i, c) in ranked.iter().enumerate().filter(|(_, c)| !c.represents()) {
        assert!(ranked[..i].iter().any(|b| b.represents() && b.tile() == c.tile()), "{c:?} alone");
    }
}

/// A bulk twin holds its slots' barriers, a kilobyte beside its pipeline's
/// ring: a pipeline whose ring fills the target's shared memory is ranked
/// without it, as admission would refuse it (the twin lowers there all the
/// same, so the lowering alone would offer it).
#[test]
fn a_bulk_twin_needs_its_barriers_in_shared_memory() {
    let hopper = crate::sweep::hopper();
    let plain = planner(hopper.clone()).gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let Some(&base) = plain.iter().find(|c| c.core == Core::Group && c.represents()) else { panic!("{plain:?}") };
    let tight = Target { smem_bytes: base.smem_bytes(false, 2), ..hopper };
    let bulk = GemmCfg { schedule: Schedule::bulk(base.stages(), base.unroll()), ..base };
    assert!(bulk.fits(&tight), "the twin lowers: only its barriers are past the room");
    assert!(config::GemmProblem::feasible(&bulk, &tight, &(1, None)).is_err());
    let ranked = planner(tight).gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    assert!(ranked.contains(&base) && !ranked.contains(&bulk), "{ranked:?}");
}

/// Under sm_86's shared memory and under a static 48 KB cap alike.
#[test_case(&[4096, 4096], 4096, false, Ok(()); "large grid")]
#[test_case(&[4096, 4096], 4096, true, Ok(()); "gated")]
#[test_case(&[8, 256, 512], 2048, false, Ok(()); "a static batch counts toward the grid")]
#[test_case(&[2048, 512], 1024, false, Ok(()); "half the big grid")]
#[test_case(&[704, 2048], 512, false, Ok(()); "small m")]
#[test_case(&[8, 37, 512], 512, false, Ok(()); "medium grid")]
#[test_case(&[37, 64], 96, false, Ok(()); "few rows")]
#[test_case(&[37, 48], 96, false, Ok(()); "k a multiple of 16 only")]
#[test_case(&[300, 48], 200, false, Ok(()); "bk 16")]
#[test_case(&[1000, 96], 64, true, Ok(()); "bk 32 only, gated")]
#[test_case(&[37, 40], 96, false, Err(Fallback::Config); "k off every bk")]
#[test_case(&[37, 64], 100, false, Err(Fallback::Shape); "n not a multiple of 8")]
#[test_case(&[0, 64], 96, false, Err(Fallback::Shape); "no rows")]
fn linear_plans(x: &[usize], n: usize, gated: bool, want: Result<(), Fallback>) {
    for smem in [sm86().smem_bytes, 48 << 10] {
        let target = Target { smem_bytes: smem, ..sm86() };
        match linear_plan(target.clone(), &ext(x), n, gated) {
            Plan::Kernel(list) => {
                assert_eq!(want, Ok(()), "{smem} bytes: {list:?}");
                assert_valid(&list, &target, *x.last().unwrap(), gated);
            }
            Plan::Graph(why) => assert_eq!(Err(why), want, "{smem} bytes"),
        }
    }
}

/// The plan of a bf16 `x·wᵀ` of `n` outputs on `target`, `gated` or not.
fn linear_plan(target: Target, x: &Extent, n: usize, gated: bool) -> Plan<GemmCfg> {
    shape::linear(Some(&planner(target)), &[BF16, BF16], Some(x), n, &Epilogue { gated, ..Epilogue::DEFAULT })
}

/// Nemotron's projections (704 rows under a batch variable of capacity 1)
/// rank more than eight configs, so the shortlist spans eight tiles and
/// grids.
#[test_case(512, 512, false; "qkv-sized out")]
#[test_case(1536, 512, false; "fused qkv")]
#[test_case(2048, 512, false; "ffn up")]
#[test_case(512, 2048, false; "ffn down")]
#[test_case(2048, 512, true; "gated up")]
fn small_m_gemm_candidates(n: usize, k: usize, gated: bool) {
    let x = ext_vars(&[1, 704, k], &[true, false, false]);
    let list = kernel_plan(linear_plan(sm86(), &x, n, gated));
    assert!(list.len() >= 8, "{list:?}");
    assert_valid(&list, &sm86(), k, gated);
}

/// A gated weight stages a B tile twice the config's width and holds two
/// accumulators: by the layout count the 128×128 tile over eight warps
/// holds 216 registers a lane gated where its half-width form holds 128, and
/// its 64-deep form more than gfx1201's 256, whose two-slot ring of a
/// 384-wide fill is past the 64 KB of LDS besides. The ranking keeps steps
/// at least two matrix-core depths deep.
#[test]
fn a_gated_gemm_is_a_double_width_problem() {
    let target = amd(AmdArch::Gfx1201, 64);
    let eight = gemm_cfg([128, 128, 32], 2, [2, 4], true);
    let half = gemm_cfg([128, 64, 32], 2, [2, 4], true);
    let deep = gemm_cfg([128, 128, 64], 2, [2, 4], true);
    assert_eq!((eight.registers(&target, 2), half.registers(&target, 2)), (Some(216), Some(128)));
    assert!(deep.registers(&target, 2).is_some_and(|r| r > 256), "{:?}", deep.registers(&target, 2));
    let gated =
        planner(target.clone()).gemm_ranked(1, 4096, 3072, 1024, &Epilogue { gated: true, ..Epilogue::DEFAULT });
    assert_valid(&gated, &target, 1024, true);
    assert!(gated.iter().all(|c| c.tile[2] >= 32), "{gated:?}");
    let p = config::GemmProblem::new(1, 4096, 3072, 1024, &Epilogue { gated: true, ..Epilogue::DEFAULT });
    assert!(deep.smem_bytes(true, 2) > target.smem_bytes && p.admit(&planner(target), &deep).is_err());
}

/// The layout count over-counts gfx11's replicated WMMA fragments: at
/// `d = 128` it puts 64×16 and 128×16 past the 256 registers a lane holds,
/// yet both compile without spilling, rolled. So no count admits: both are
/// ranked, and the compiled kernel decides.
#[test]
fn no_register_count_admits() {
    let target = amd(AmdArch::Gfx1100, 48);
    let ranked = planner(target.clone()).attention_ranked(8, 1500, 1500, 128, false, false);
    for (bq, bkv) in [(64, 16), (128, 16)] {
        let over = FaCfg::new(bq, bkv, 2).registers(&target, 128, false).is_some_and(|r| r > 256);
        assert!(over, "{bq}×{bkv} counts past the cap");
        assert!(ranked.iter().any(|c| (c.bq, c.bkv) == (bq, bkv)), "{bq}×{bkv} not in {ranked:?}");
    }
}

/// The run that pays a trip's pipes ([`Planner::priced`]): a block of
/// `waves` waves holding `atoms` independent accumulators a wave, `trips`
/// trips over a ring `stages` deep.
#[derive(Clone, Copy)]
struct Grid {
    waves: usize,
    atoms: usize,
    trips: usize,
    stages: usize,
}

/// The four pipes of [`Grid`]'s trips — reads, work, fill, epilogue — as ns
/// of SM time: the counts whose pricing under the planner's own costs
/// multiplies out to them, so the tests state their arithmetic in pipe ns
/// as they always have.
impl Planner {
    fn priced(&self, blocks: usize, resident: usize, pipes: [f64; 4], g: Grid) -> f64 {
        let [reads, work, fill, epilogue] = pipes;
        let (costs, target) = (&self.device.costs, &self.device.target);
        let unit = config::pair_op(&self.device) * costs.score;
        self.price(&config::Claim {
            blocks,
            smem: target.smem_bytes / resident,
            regs: 0,
            waves: g.waves,
            atoms: g.atoms,
            steps: config::Steps::F16(work / costs.step),
            trips: g.trips,
            reads: reads / costs.smem_byte,
            ops: config::Ops::of(config::Kind::Epilogue, epilogue / unit),
            fill: config::Stream { bytes: fill / costs.global_byte, ..config::Stream::default() },
            side: config::Stream::default(),
            stores: 0.0,
            out: 0.0,
            ring: g.stages,
            ahead: g.stages.saturating_sub(1),
            unroll: false,
            waits: 0.0,
            sections: [config::Spread::default(); 2],
        })
    }

    /// [`Self::priced`] of `resident` blocks on every SM at once, one round.
    fn round(&self, resident: usize, pipes: [f64; 4], g: Grid) -> f64 {
        self.priced(resident * self.sms(), resident, pipes, g)
    }
}

impl Grid {
    /// One trip of `waves` waves, an accumulator each, over a ring `stages` deep.
    const fn trip(waves: usize, stages: usize) -> Self {
        Grid { waves, atoms: 1, trips: 1, stages }
    }
}

/// The fixture's costs without latency or trip overhead, a lone step the
/// step's own cost: the pipes' work alone.
fn flat() -> Costs {
    Costs { latency: 0.0, step_lone: costs().step, trip: 0.0, ..costs() }
}

/// The SM time of `rounds` rounds of `actual` resident blocks of `waves`
/// waves, each `trips` trips of `work`, on sm_86 under `costs`: blocks
/// filling the SMs `rounds` times over, each holding `1/actual` of an SM's
/// shared memory (at most twelve resident: sm_86's 48 waves over four).
fn pipelined(costs: Costs, [rounds, trips, actual, waves, stages]: [usize; 5], work: f64) -> f64 {
    // A flat chain (the lone step is the step's own cost) and no trip
    // overhead: the work alone.
    let costs = Costs { step_lone: costs.step, trip: 0.0, trip_rolled: 0.0, trip_one: 0.0, ..costs };
    let planner = planned(Device { target: sm86(), costs });
    planner.priced(
        rounds * actual * planner.sms(),
        actual,
        [0.0, work, 0.0, 0.0],
        Grid { trips, ..Grid::trip(waves, stages) },
    )
}

/// The busiest SM issues `⌈blocks / sms⌉` blocks' work, not whole rounds of
/// what it holds: nine blocks an SM over rounds of four cost nine blocks.
#[test]
fn an_sm_issues_its_share_of_blocks() {
    let planner = planned(Device { target: sm86(), costs: flat() });
    let sms = planner.sms();
    let cost = |blocks| planner.priced(blocks, 4, [0.0, 100.0, 0.0, 0.0], Grid::trip(4, 2));
    assert_eq!(cost(9 * sms), 900.0);
    assert_eq!(cost(9 * sms + 1), 1000.0);
}

/// A ring's trips are charged at the probe of its depth: charged a dear
/// one, a one-slot ring ranks behind the deeper pipeline of the same tile,
/// on every fill (the cp.async target's one slot is its single-stage
/// expansion, here waiting what the deeper ring does), and the deeper ring
/// never pays it. A register-staged slot loads a trip ahead as two do and
/// halves a tile's shared memory, so more of its blocks run at once and
/// fewer rounds wait out the latency: it wins while its trip (the commit's
/// barrier pair) costs little more than the two-slot one. Every block-trip
/// pays its trip whole, so a residency shares none of it.
#[test_case(sm86(), 32, false; "sm86 three slots against one")]
#[test_case(amd(AmdArch::Gfx1100, 48), 32, true; "rdna3 two slots against one")]
fn a_one_slot_ring_is_charged_its_own_trip(target: Target, bk: usize, cheap_wins: bool) {
    let problem = config::GemmProblem::new(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    // A small tile: its residency is bound by shared memory, not registers.
    let two = gemm_cfg([64, 64, bk], target.fill.stages(3), [2, 2], false);
    let one = GemmCfg { schedule: Schedule::ring(1, two.unroll()), ..two };
    let c = costs();
    let latency_one = c.latency / (two.stages() - 1) as f64;
    let cost = |trip_one: f64, cfg: &GemmCfg| {
        let costs = Costs { trip_one, latency: latency_one * (two.stages() - 1) as f64, latency_one, ..c };
        let planner = planned(Device { target: target.clone(), costs });
        problem.admit(&planner, cfg).expect("admitted").0
    };
    assert_eq!(cost(c.trip_rolled, &one) < cost(c.trip_rolled, &two), cheap_wins, "a cheap one-slot trip");
    assert!(cost(10.0 * c.trip_rolled, &one) > cost(10.0 * c.trip_rolled, &two), "a dear one loses");
    assert_eq!(cost(c.trip_rolled, &two), cost(10.0 * c.trip_rolled, &two), "the two-slot ring never pays it");
}

/// A trip's fixed overhead, measured with the SM full of blocks, is paid
/// by every block-trip, however many blocks the SM holds at once; a block
/// alone on its SM pays at least that.
#[test_case(1; "one block an SM")]
#[test_case(4; "four")]
fn a_trip_overhead_is_paid_by_every_block_trip(resident: usize) {
    let cost = |trip| {
        let planner = planned(Device { target: sm86(), costs: Costs { trip, ..flat() } });
        planner.round(resident, [0.0, 100.0, 0.0, 0.0], Grid::trip(4, 2))
    };
    assert_eq!(cost(40.0) - cost(0.0), resident as f64 * 40.0);
}

/// A block-trip pays a lone block's trip overhead (`trip_lone`) over the
/// square of the blocks its SM runs at once, never less than the trip with
/// the SM full; an unmeasured lone trip (zero) costs that.
#[test_case(400.0, 1 => 500.0; "alone")]
#[test_case(400.0, 2 => 2.0 * 200.0; "two share out their waits")]
#[test_case(400.0, 4 => 4.0 * 140.0; "four hide them under the full trip")]
#[test_case(0.0, 1 => 140.0; "unmeasured")]
fn a_trip_overhead_shrinks_with_the_blocks_at_once(trip_lone: f64, resident: usize) -> f64 {
    let planner = planned(Device { target: sm86(), costs: Costs { trip: 40.0, trip_lone, ..flat() } });
    planner.round(resident, [0.0, 100.0, 0.0, 0.0], Grid::trip(4, 2))
}

/// A one-slot `cp.async` ring copies, waits and then computes: a block
/// alone pays its fill after its steps, two at once overlap one another's
/// fills with their steps; a register-staged slot loads a trip ahead and
/// overlaps its own.
#[test]
fn a_one_slot_cp_async_block_fills_alone() {
    let cost = |target: Target, stages: usize, resident: usize| {
        let costs = Costs { latency_one: 0.0, trip_rolled: 0.0, trip_one: 0.0, ..flat() };
        planned(Device { target, costs }).round(resident, [0.0, 100.0, 60.0, 0.0], Grid::trip(16, stages))
    };
    assert_eq!(cost(sm86(), 1, 1), 160.0);
    assert_eq!(cost(sm86(), 2, 1), 115.0);
    assert_eq!(cost(sm86(), 1, 2), 2.0 * 115.0);
    assert_eq!(cost(amd(AmdArch::Gfx1100, 48), 1, 1), cost(amd(AmdArch::Gfx1100, 48), 2, 1));
}

/// A SIMD holding fewer waves than hide a matrix-core chain (`step_lone /
/// step` of them) runs their steps that many times slower, the fill and the
/// reads never: a block of one wave per SIMD alone on its SM pays the whole
/// ratio on its steps and nothing on its fill, four blocks of them at once
/// pay nothing, and a device whose lone step costs its throughput step (or
/// has none measured) hides nothing to pay for.
#[test]
fn a_lone_wave_pays_its_chain() {
    let waves = sm86().occupancy.simds as usize;
    let cost = |step_lone, resident, work, epilogue| {
        let planner = planned(Device { target: sm86(), costs: Costs { step: 5.0, step_lone, ..flat() } });
        planner.round(resident, [0.0, work, 0.0, epilogue], Grid::trip(waves, 2))
    };
    // The chain's ratio on the steps alone; the epilogue rides beside them.
    assert_eq!(cost(15.0, 1, 100.0, 0.0), 300.0);
    assert_eq!(cost(15.0, 1, 100.0, 50.0), 350.0);
    assert_eq!(cost(15.0, 1, 0.0, 100.0), 100.0);
    assert_eq!(cost(15.0, 4, 100.0, 0.0), 400.0);
    assert_eq!(cost(5.0, 1, 100.0, 0.0), 100.0);
    assert_eq!(cost(0.0, 1, 100.0, 0.0), 100.0);
}

/// A wave's independent accumulators hide a matrix-core chain as other
/// waves do: alone on its SIMD with one accumulator a wave pays the whole
/// ratio on its steps, with as many as the ratio nothing; its reads never
/// pay it.
#[test]
fn independent_accumulators_hide_the_chain() {
    let planner = planned(Device { target: sm86(), costs: Costs { step: 5.0, step_lone: 15.0, ..flat() } });
    let waves = sm86().occupancy.simds as usize;
    let cost = |atoms, work, reads| planner.round(1, [reads, work, 0.0, 0.0], Grid { atoms, ..Grid::trip(waves, 2) });
    assert_eq!(cost(1, 100.0, 0.0), 300.0);
    assert_eq!(cost(3, 100.0, 0.0), 100.0);
    assert_eq!(cost(1, 0.0, 100.0), 100.0);
}

/// A trip's pipes overlap across the waves a SIMD holds: a block of one
/// wave per SIMD pays its reads, steps and fill in full, one of four per
/// SIMD the longest and a quarter of the rest, one of eight no less (four
/// waves overlap all there is), and the blocks an SM holds at once pool
/// their waves, so four one-per-SIMD blocks pay as the four-per-SIMD block
/// does, four times over.
#[test]
fn pipes_overlap_across_the_waves_a_simd_holds() {
    let planner = planned(Device { target: sm86(), costs: flat() });
    let simds = sm86().occupancy.simds as usize;
    let cost = |resident, waves| planner.round(resident, [40.0, 100.0, 60.0, 0.0], Grid::trip(waves, 2));
    assert_eq!(cost(1, simds), 200.0);
    assert_eq!(cost(1, 4 * simds), 125.0);
    assert_eq!(cost(1, 8 * simds), 125.0);
    assert_eq!(cost(4, simds), 4.0 * 125.0);
}

/// Every round of every trip pays the latency its ring leaves on top of
/// its issue; a deeper ring leaves less.
#[test]
fn a_round_pays_the_latency_its_ring_leaves() {
    let c = Costs { step_lone: costs().step, ..costs() };
    assert_eq!(pipelined(c, [1, 1, 1, 4, 2], 100.0), 100.0 + c.latency);
    assert_eq!(pipelined(c, [1, 1, 1, 4, 3], 100.0), 100.0 + c.latency / 2.0);
    assert_eq!(pipelined(c, [2, 3, 1, 4, 2], 100.0), 3.0 * 2.0 * (100.0 + c.latency));
}

/// The 64×64 tile that ran 54 µs on four warps and 78 on one (measured on
/// sm_86 at 4096³; here a grid of one block per SM): the one-warp grid
/// leaves three schedulers idle and exposes every pipe, so the ranking has
/// the four above it; a warp of that tile holds more independent
/// accumulators than hide the chain, so a lone step dearer than the step
/// changes nothing.
#[test]
fn a_one_warp_tile_yields_to_four_at_one_wave_per_scheduler() {
    let cfg = |warps| gemm_cfg([64, 64, 32], 3, warps, false);
    let p = config::GemmProblem::new(1, 64 * 28, 64 * 28, 4096, &Epilogue::DEFAULT);
    let ratio = |step_lone| {
        let planner = planned(Device { target: sm86(), costs: Costs { step_lone, ..costs() } });
        let cost = |c| p.admit(&planner, &c).expect("admitted").0;
        cost(cfg([1, 1])) / cost(cfg([2, 2]))
    };
    let (flat, lone) = (ratio(costs().step), ratio(costs().step_lone));
    assert!(flat > 1.0 && lone == flat, "one warp over four: {lone} with a lone step, {flat} without");
}

/// An attention fill's byte is priced as a GEMM's: the keys and values of
/// every tile are the distinct bytes, and where they fit the cache the query
/// blocks of a tile re-read them from it, so a cached cost is below the
/// DRAM one; a cache too small for them still serves the query blocks in
/// flight at once, which share a tile's keys, so the cost sits between.
#[test]
fn an_attention_fill_is_priced_by_where_it_comes_from() {
    let a = config::AttentionProblem { tiles: 32, t: 2048, tk: 2048, d: 64, causal: false, bias: false };
    let unique = (a.tiles * a.tk * a.d * 4) as f64;
    assert!((unique / (1 << 20) as f64 - 16.0).abs() < 1e-9, "a 16 MB working set");
    let cost = |rungs: &[(usize, f64)]| {
        let planner = planned(Device { target: sm86(), costs: ladder(rungs, 0.08) });
        a.admit(&planner, &FaCfg::new(64, 64, 3)).expect("admitted").0
    };
    let holds = [(1 << 20, 0.01), (4 << 20, 0.01), (64 << 20, 0.01)];
    let small = [(1 << 20, 0.01), (4 << 20, 0.01), (8 << 20, 0.05), (16 << 20, 0.08)];
    let dram = planned(Device { target: sm86(), costs: Costs { global_byte: 0.08, ..costs() } });
    let (dram, cached, small) = (a.admit(&dram, &FaCfg::new(64, 64, 3)).unwrap().0, cost(&holds), cost(&small));
    assert!(cached < small && small < dram, "{cached} cached, {small} under a small cache, {dram} from DRAM");
}

/// A fill's byte is DRAM's where no cache was measured; where one was, each
/// distinct byte comes from DRAM once and its re-reads at the ladder's
/// measured rate for a working set of the stream's distinct bytes — the
/// cache's under the smallest footprint, DRAM's past the last rung for all
/// but the share of it the ladder shows the cache answering, between the
/// rungs interpolated. A fill that reads each byte once pays DRAM whatever
/// the cache.
#[test]
fn a_fill_is_priced_by_where_its_bytes_come_from() {
    let mb = (1 << 20) as f64;
    let rungs = [(1 << 20, 0.01), (2 << 20, 0.011), (4 << 20, 0.03), (8 << 20, 0.06), (16 << 20, 0.075)];
    let cached = planned(Device { target: sm86(), costs: ladder(&rungs, 0.08) });
    let none = planned(Device { target: sm86(), costs: Costs { global_byte: 0.08, ..costs() } });
    assert_eq!(none.fill_byte(&stream(mb, 0.0), 100.0 * mb), 0.08);
    // 1 MB read 100 times over: one byte in a hundred from DRAM, the rest at
    // the smallest rung's rate.
    assert!((cached.fill_byte(&stream(mb, 0.0), 100.0 * mb) - (0.01 * 0.99 + 0.08 * 0.01)).abs() < 1e-12);
    // Between two rungs the rate interpolates on the log of both axes, and it
    // never falls as the working set grows.
    let edge: Vec<f64> =
        [0.5, 1.0, 3.0, 5.0, 12.0, 16.0, 32.0, 64.0].iter().map(|&u| cached.device.costs.rate(u * mb)).collect();
    assert!(edge.windows(2).all(|w| w[0] <= w[1] + 1e-12), "{edge:?}");
    assert!((edge[1] - 0.01).abs() < 1e-12 && (edge[5] - 0.075).abs() < 1e-12, "{edge:?}");
    assert!((edge[3] - 0.03 * 1.25).abs() < 1e-12, "{edge:?}");
    // Past the last rung the cache answers the share the last rung showed of
    // its own footprint, its bytes' worth of the larger set: 16 MB's 7.1 % of
    // 64 MB at the cache's rate, the rest DRAM.
    let share = (0.08 - 0.075) / (0.08 - 0.01) * 16.0 / 64.0;
    let want = share * 0.01 + (1.0 - share) * 0.08;
    assert!((edge[7] - want).abs() < 1e-12, "{} of {want}", edge[7]);
    // A fill that reads each byte once pays DRAM whatever the cache.
    assert_eq!(cached.fill_byte(&stream(5.0 * mb, 0.0), 5.0 * mb), 0.08);
}

/// Where the whole operands overflow the cache, the blocks in flight at
/// once still re-read one another's lines: that share is priced from the
/// cache, a fill shared by nothing stays at the ladder's rate, and the
/// share never lowers a fill the cache already serves. A 4096³ GEMM on
/// sm_86 (its operands twenty times its cache) is so priced nearer the
/// cache than DRAM.
#[test]
fn blocks_in_flight_share_their_lines_past_the_cache() {
    let mb = (1 << 20) as f64;
    let rungs = [(1 << 20, 0.01), (2 << 20, 0.01), (4 << 20, 0.02), (8 << 20, 0.06)];
    let c = ladder(&rungs, 0.08);
    let planner = planned(Device { target: sm86(), costs: c });
    let rate = planner.device.costs.rate(100.0 * mb);
    let streamed = 0.99 * rate + 0.01 * 0.08;
    assert!((planner.fill_byte(&stream(100.0 * mb, 0.75), 1e4 * mb) - (0.75 * 0.01 + 0.25 * streamed)).abs() < 1e-12);
    assert!((planner.fill_byte(&stream(100.0 * mb, 0.0), 1e4 * mb) - streamed).abs() < 1e-12);
    assert!(planner.fill_byte(&stream(mb, 0.5), 100.0 * mb) < planner.fill_byte(&stream(mb, 0.0), 100.0 * mb));
    let p = config::GemmProblem::new(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let cfg = gemm_cfg([128, 128, 32], 3, [2, 4], false);
    let dram = planned(Device { target: sm86(), costs: Costs { l2_bytes: 0.0, ..c } });
    let (cached, at_dram) = (p.admit(&planner, &cfg).unwrap().0, p.admit(&dram, &cfg).unwrap().0);
    // The cache saves the fill its share of; the epilogue term both sides
    // carry the same (a representative layer's tile operations, an eighth of
    // this GEMM's modeled cost at the fixture costs) bounds the ratio away
    // from the fill's alone.
    assert!(cached < 0.85 * at_dram, "{cached} cached, {at_dram} from DRAM");
}

/// The costs a cache ladder of `rungs` (footprint bytes, ns a streamed byte)
/// implies under a DRAM rate of `global`: what measuring them would leave.
fn ladder(rungs: &[(usize, f64)], global: f64) -> Costs {
    let mut c = Costs { global_byte: global, ..costs() };
    super::set_ladder(&mut c, rungs);
    c
}

/// The ranking's front spreads over the band's block tiles: a block tile's
/// second tile comes after every class's first, and every config is kept.
#[test]
fn the_ranking_leads_with_a_tile_of_each_block() {
    let cfg = |tile, warps, stages| gemm_cfg(tile, stages, warps, false);
    let ranked = vec![
        (100.0, cfg([128, 128, 64], [2, 2], 3)),
        (100.0, cfg([128, 128, 64], [2, 2], 2)),
        (101.0, cfg([128, 128, 64], [1, 4], 3)),
        (102.0, cfg([128, 128, 32], [2, 2], 3)),
        (110.0, cfg([64, 64, 32], [2, 2], 3)),
        (120.0, cfg([64, 128, 32], [1, 2], 2)),
        (200.0, cfg([32, 64, 32], [1, 1], 2)),
    ];
    let spread = config::spread(ranked.clone(), |c| [c.tile[0], c.tile[1]]);
    let blocks: Vec<[usize; 2]> = config::distinct(&spread).take(3).map(|c| [c.tile[0], c.tile[1]]).collect();
    assert_eq!(blocks, [[128, 128], [64, 64], [64, 128]]);
    // A tile's pipelines follow it; the band's second tiles come next; then
    // what lies past the band.
    assert_eq!(spread[..2], [ranked[0].1, ranked[1].1]);
    assert_eq!(spread[spread.len() - 1], ranked[6].1);
    let mut sorted = spread.clone();
    sorted.sort_by_key(|c| format!("{c:?}"));
    let mut want: Vec<GemmCfg> = ranked.iter().map(|(_, c)| *c).collect();
    want.sort_by_key(|c| format!("{c:?}"));
    assert_eq!(sorted, want);
}

/// Without latency, and with nothing for a lone wave to hide, a round is
/// its issue work: linear in the work, the resident blocks, the trips and
/// the rounds, whatever the ring.
#[test]
fn without_latency_a_round_is_its_work() {
    let cost = |rounds, trips, actual, work, stages| pipelined(flat(), [rounds, trips, actual, 4, stages], work);
    assert_eq!(cost(1, 1, 1, 100.0, 2), 100.0);
    assert_eq!(cost(1, 1, 1, 300.0, 2), 3.0 * cost(1, 1, 1, 100.0, 2));
    assert_eq!(cost(2, 3, 4, 100.0, 3), 24.0 * cost(1, 1, 1, 100.0, 3));
    assert_eq!(cost(1, 1, 1, 100.0, 2), cost(1, 1, 1, 100.0, 3));
}

proptest::proptest! {
    /// A block of fewer waves than the SM's SIMDs leaves SIMDs idle: with
    /// no latency, a one-warp block never beats a block of as many warps as
    /// SIMDs doing the same work, and is that many times slower alone.
    #[test]
    fn a_one_warp_block_never_beats_a_full_one(
        rounds in 1usize..8,
        trips in 1usize..64,
        actual in 1usize..12,
        work in 1.0f64..1e4,
    ) {
        let flat = Costs { latency: 0.0, ..costs() };
        let simds = sm86().occupancy.simds as usize;
        let one = pipelined(flat, [rounds, trips, actual, 1, 2], work);
        let full = pipelined(flat, [rounds, trips, actual, simds, 2], work);
        proptest::prop_assert!(one >= full, "{one} < {full}");
        let alone = pipelined(flat, [rounds, trips, 1, 1, 2], work);
        proptest::prop_assert_eq!(alone, simds as f64 * pipelined(flat, [rounds, trips, 1, simds, 2], work));
    }
}

/// Under a latency no work covers, a round costs the latency its ring
/// leaves, so a register file holding twice the resident blocks halves the
/// rounds and the cost; a deeper ring hides more of it.
#[test]
fn under_latency_resident_blocks_halve_the_cost() {
    let slow = Costs { latency: 1e9, ..costs() };
    let p = config::GemmProblem::new(112, 128, 128, 4096, &Epilogue::DEFAULT);
    let cfg = gemm_cfg([128, 128, 32], 3, [2, 4], false);
    let full = sm86();
    let starved = Target { occupancy: crate::atoms::Occupancy { waves: 2, ..full.occupancy }, ..sm86() };
    let cost = |target: Target| p.admit(&planned(Device { target, costs: slow }), &cfg).expect("admitted").0;
    let (starved, full) = (cost(starved), cost(full));
    assert!((starved / full - 2.0).abs() < 1e-3, "{starved} starved, {full} full");
    assert!(pipelined(slow, [1, 1, 1, 4, 3], 1.0) < pipelined(slow, [1, 1, 1, 4, 2], 1.0));
}

/// A target of two crews ranks two-crew configs beside the uniform ones:
/// one slot, the two warp rows, k-slices of a product each; a one-crew
/// target ranks none.
#[test_case(AmdArch::Gfx942, true; "gfx942 two crews")]
#[test_case(AmdArch::Gfx1201, false; "gfx1201 one crew")]
fn two_crews_are_ranked_only_where_the_target_interleaves_them(arch: AmdArch, some: bool) {
    let target = amd(arch, 64);
    assert_eq!(target.crews >= 2, some);
    let ranked = planner(target.clone()).gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let crews: Vec<&GemmCfg> = ranked.iter().filter(|c| c.crews() == 2).collect();
    assert_eq!(!crews.is_empty(), some, "{ranked:?}");
    assert!(crews.iter().all(|c| c.core == Core::Warp
        && c.stages() == 1
        && c.warps[0] == 2
        && !c.unroll()
        && c.tile[2] >= 32
        && c.fits(&target)));
}

/// CDNA keeps the f32 accumulators in a file of their own: a 256×256 tile
/// over four waves holds on gfx942 (256 accumulators a lane, its whole AGPR
/// file) and not on gfx1201, where accumulators and operands share the 256
/// vector registers of a lane.
#[test_case(AmdArch::Gfx942, true; "gfx942 accumulator file")]
#[test_case(AmdArch::Gfx1201, false; "gfx1201 one file")]
fn four_waves_of_256x256_hold_only_with_an_accumulator_file(arch: AmdArch, holds: bool) {
    let target = amd(arch, 64);
    let (acc, live) = gemm_cfg([256, 256, 32], 2, [2, 2], false).live_registers(&target, 1).unwrap();
    assert!(acc >= 256 && live > 0, "{acc} accumulators, {live} operands");
    assert_eq!(target.occupancy.holds(acc, live), holds);
}

/// What a lane holds: with an accumulator file the two counts are judged
/// apart, without one together.
#[test_case(0, 200, 56 => true; "one file, fits")]
#[test_case(0, 200, 57 => false; "one file, one over")]
#[test_case(256, 256, 256 => true; "two files, both full")]
#[test_case(256, 257, 0 => false; "two files, accumulators over")]
#[test_case(256, 0, 257 => false; "two files, vector over")]
fn a_lane_holds_what_its_files_take(acc_file: u32, acc: u32, rest: u32) -> bool {
    crate::atoms::Occupancy { simds: 4, file: 512, waves: 8, registers: 256, acc_file, blocks: 16 }.holds(acc, rest)
}

/// A ring of one stage or none waits what a one-slot ring leaves
/// (`latency_one`), never a division by zero; under costs probed before it
/// (zero) at least what a ring one trip ahead does.
#[test_case(0; "no ring")]
#[test_case(1; "one stage")]
fn a_ring_without_prefetch_waits_the_latency(stages: usize) {
    let c = Costs { trip_one: costs().trip, ..costs() };
    assert_eq!(pipelined(c, [1, 1, 1, 4, stages], 0.0), c.latency_one);
    let unprobed = Costs { latency_one: 0.0, ..c };
    assert_eq!(pipelined(unprobed, [1, 1, 1, 4, stages], 0.0), pipelined(unprobed, [1, 1, 1, 4, 2], 0.0));
}

/// A register-staged slot loads a trip ahead as two do: its round waits
/// what a two-slot ring's does, whatever `latency_one` says.
#[test]
fn a_register_staged_slot_waits_what_two_slots_do() {
    let costs = Costs {
        latency_one: 10.0 * costs().latency,
        trip: 0.0,
        trip_rolled: 0.0,
        trip_one: 0.0,
        step_lone: costs().step,
        ..costs()
    };
    let planner = planned(Device { target: amd(AmdArch::Gfx1100, 48), costs });
    let cost = |stages| planner.round(1, [0.0; 4], Grid::trip(4, stages));
    assert_eq!(cost(1), cost(2));
    assert_eq!(cost(1), costs.latency);
}

/// A ranked config of the shortlist tests: its position, and the tile it
/// is a pipeline of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Pipe {
    at: usize,
    tile: usize,
}

impl config::Tiled for Pipe {
    fn tile(&self) -> Self {
        Pipe { at: 0, ..*self }
    }

    fn twins(&self, ranked: &[Self]) -> Vec<Self> {
        ranked.iter().filter(|p| p.tile == self.tile).copied().collect()
    }
}

impl config::Field for Pipe {
    fn put(&self, out: &mut Vec<String>) {
        out.extend([self.at.to_string(), self.tile.to_string()]);
    }

    fn take(fields: &mut std::iter::Peekable<std::str::Split<'_, char>>) -> Option<Self> {
        Some(Pipe { at: fields.next()?.parse().ok()?, tile: fields.next()?.parse().ok()? })
    }
}

proptest::proptest! {
    /// A ranking keeps every config within [`PRUNED_PAST`](config::PRUNED_PAST)
    /// of the cheapest one's cost, and past it the configs ahead of the
    /// [`KEPT_TILES`](config::KEPT_TILES)th tile kept, in ranked order: a
    /// config dropped is past the factor with that many tiles ahead of it.
    #[test]
    fn a_ranking_drops_what_cannot_win(
        costs in proptest::collection::vec((1.0f64..10.0, 0usize..24), 0..80),
    ) {
        let mut ranked: Vec<(f64, u32, Pipe)> =
            costs.iter().enumerate().map(|(at, &(cost, tile))| (cost, 0, Pipe { at, tile })).collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all = ranked.clone();
        config::prune(&mut ranked);
        let reach = all.first().map_or(0.0, |c| c.0 * config::PRUNED_PAST);
        let mut kept = ranked.iter().peekable();
        let mut tiles = std::collections::HashSet::new();
        for config in &all {
            let ahead = tiles.len();
            if kept.next_if(|k| k.2 == config.2).is_some() {
                tiles.insert(config.2.tile);
                proptest::prop_assert!(config.0 <= reach || ahead < config::KEPT_TILES, "{config:?} kept");
            } else {
                proptest::prop_assert!(config.0 > reach && ahead >= config::KEPT_TILES, "{config:?} dropped");
            }
        }
        proptest::prop_assert!(kept.next().is_none(), "kept in ranked order");
    }
}

/// A ranking of `tiles` tiles at costs `1, 1 + step, …`, one pipeline
/// each, keeps the first [`KEPT_TILES`](config::KEPT_TILES) and those
/// within [`PRUNED_PAST`](config::PRUNED_PAST) of the cheapest.
#[test_case(4, 1.0 => 4; "a short ranking stays whole")]
#[test_case(30, 1.0 => 16; "past the kept tiles the costly ones go")]
#[test_case(30, 0.05 => 30; "a close ranking stays whole")]
#[test_case(30, 0.06 => 26; "up to the factor of the cheapest")]
fn a_ranking_keeps_its_cheapest_tiles(tiles: usize, step: f64) -> usize {
    let mut ranked: Vec<(f64, u32, Pipe)> =
        (0..tiles).map(|at| (1.0 + step * at as f64, 0, Pipe { at, tile: at })).collect();
    config::prune(&mut ranked);
    ranked.len()
}

/// The tuner's shortlist is the first [`SHORTLIST`] ranked configs whose
/// compiled kernels do not spill, one per tile (its first clean pipeline),
/// in ranked order. A config is compiled only where a walk in ranked order
/// would: never past the [`SHORTLIST`]th clean tile, never once a pipeline
/// of its tile ahead of it is clean. The tiles none of whose pipelines
/// compile clean follow the clean ones within the [`SHORTLIST`], a
/// pipeline each; where nothing compiles there is nothing to judge. `twins` are `(config, the config
/// whose tile it shares)`; `ranked` is in shortlists; `compiled` counts the
/// configs compiled.
#[test_case(&[], &[], &[], 1.5, Some(&(0..SHORTLIST).collect::<Vec<_>>()), SHORTLIST; "nothing spills: the first tiles")]
#[test_case(&[1, 4, 9], &[], &[], 1.5, Some(&(0..SHORTLIST + 3).filter(|i| ![1, 4, 9].contains(i)).collect::<Vec<_>>()), SHORTLIST + 3; "spills skipped, order kept")]
#[test_case(&[0, 1, 2], &[], &[], 0.0, Some(&[3, 4, 0, 1, 2]), 5; "a short ranking times its spilling tiles after the clean")]
#[test_case(&[0, 2, 3], &[1], &[], 0.0, Some(&[4, 0, 2, 3]), 5; "a failure is never timed")]
#[test_case(&[0, 1], &[], &[], 0.0, Some(&[0, 1]), 2; "every config spills: they are timed anyway")]
#[test_case(&[0], &[], &[], 0.0, Some(&[0]), 1; "a single spilling config is timed alike")]
#[test_case(&[], &[], &[], 0.0, Some(&[0]), 1; "a single clean config")]
#[test_case(&(0..2 * SHORTLIST).collect::<Vec<_>>(), &[], &[], 2.0, Some(&(0..SHORTLIST).collect::<Vec<_>>()), 2 * SHORTLIST; "every config spills")]
#[test_case(&[0, 1], &[2], &[], 0.0, Some(&[0, 1]), 3; "spilled and failed: the spilled")]
#[test_case(&[], &[0, 1, 2], &[], 0.0, None, 3; "nothing compiles")]
#[test_case(&[], &[], &[], 0.0, None, 0; "nothing ranked")]
#[test_case(&[0], &[], &[(1, 0)], 0.0, Some(&[1, 2]), 3; "a spilling unrolled ring yields to its clean rolled twin")]
#[test_case(&[], &[], &[(1, 0)], 0.0, Some(&[0, 2]), 2; "two clean pipelines of one tile: the first, the second never compiled")]
#[test_case(&[], &[], &[(1, 0), (3, 2)], 1.5, Some(&[0, 2].into_iter().chain(4..SHORTLIST + 2).collect::<Vec<_>>()), SHORTLIST; "tiles, not configs")]
#[test_case(&[0, 1], &[], &[(1, 0)], 0.0, Some(&[0]), 2; "both pipelines spill: the first is timed, its twin after")]
fn the_shortlist_is_the_first_tiles_that_do_not_spill(
    spilled: &[usize],
    failed: &[usize],
    twins: &[(usize, usize)],
    ranked: f64,
    want: Option<&[usize]>,
    compiled: usize,
) {
    // Short rankings are as long as what they name.
    let ranked = if ranked == 0.0 {
        spilled
            .iter()
            .chain(failed)
            .chain(twins.iter().map(|(c, _)| c))
            .max()
            .map_or(0, |m| m + 1)
            .max(want.map_or(0, |w| w.iter().max().map_or(0, |m| m + 1)))
    } else {
        (ranked * SHORTLIST as f64) as usize
    };
    let tile = |at: usize| twins.iter().find(|(c, _)| *c == at).map_or(at, |(_, t)| *t);
    let ranked: Vec<Pipe> = (0..ranked).map(|at| Pipe { at, tile: tile(at) }).collect();
    let verdicts: Vec<Compiled> = (0..ranked.len()).map(|at| verdict(at, spilled, failed)).collect();
    let mut compiles =
        Verdicts { verdicts: &verdicts, order: [0].iter().cycle(), room: 0, flight: vec![], asked: vec![] };
    let got = config::shortlist(&ranked, &mut compiles);
    assert_eq!(got.as_deref(), want);
    let mut asked = compiles.asked;
    asked.sort_unstable();
    assert_eq!(asked, walked(&ranked, &verdicts), "compiled as a walk compiles");
    assert_eq!(asked.len(), compiled);
}

/// The verdict on config `at`: failed, else spilled, else clean.
fn verdict(at: usize, spilled: &[usize], failed: &[usize]) -> Compiled {
    if failed.contains(&at) {
        Compiled::Failed
    } else if spilled.contains(&at) {
        Compiled::Spilled
    } else {
        Compiled::Clean
    }
}

/// The configs a walk in ranked order compiling one at a time compiles
/// for the shortlist: until [`SHORTLIST`] tiles are clean, each config
/// whose tile has no clean pipeline ahead of it.
fn walked(ranked: &[Pipe], verdicts: &[Compiled]) -> Vec<usize> {
    let mut clean = std::collections::HashSet::new();
    let mut out = vec![];
    for (at, p) in ranked.iter().enumerate() {
        if clean.len() == SHORTLIST {
            break;
        }
        if clean.contains(&p.tile) {
            continue;
        }
        out.push(at);
        if verdicts[at] == Compiled::Clean {
            clean.insert(p.tile);
        }
    }
    out
}

/// The shortlist as it was judged before the search: batches of
/// [`SHORTLIST`] in ranked order, every pipeline of a batch compiled, until
/// a batch ends with that many clean tiles; the spilling tiles none of
/// whose pipelines compiled clean follow the clean ones.
fn batched(ranked: &[Pipe], verdicts: &[Compiled]) -> Option<Vec<usize>> {
    let (mut clean, mut spilled, mut tiles) = (vec![], vec![], std::collections::HashSet::new());
    for (n, chunk) in ranked.chunks(SHORTLIST).enumerate() {
        for (i, p) in chunk.iter().enumerate() {
            let at = n * SHORTLIST + i;
            match verdicts[at] {
                Compiled::Clean if tiles.insert(p.tile) => clean.push(at),
                Compiled::Clean | Compiled::Failed => {}
                Compiled::Spilled => spilled.push(at),
            }
        }
        if clean.len() >= SHORTLIST {
            break;
        }
    }
    let mut out = clean;
    out.extend(spilled.into_iter().filter(|&at| tiles.insert(ranked[at].tile)));
    out.truncate(SHORTLIST);
    (!out.is_empty()).then_some(out)
}

proptest::proptest! {
    /// Whatever the tiles and verdicts, and in whatever order compiles
    /// finish, the search admits what the batched shortlist admitted and
    /// compiles what a walk in ranked order compiles, only that where the
    /// compiler has no room to start pipelines early.
    #[test]
    fn the_search_admits_what_the_batches_did(
        configs in proptest::collection::vec((0usize..120, 0u8..10), 0..400),
        order in proptest::collection::vec(proptest::num::usize::ANY, 1..64),
        room in 1usize..12,
    ) {
        let ranked: Vec<Pipe> = configs.iter().enumerate().map(|(at, &(tile, _))| Pipe { at, tile }).collect();
        let verdicts: Vec<Compiled> = configs
            .iter()
            .map(|&(_, v)| match v {
                0 => Compiled::Failed,
                1..=2 => Compiled::Spilled,
                _ => Compiled::Clean,
            })
            .collect();
        let want = batched(&ranked, &verdicts);
        let walk = walked(&ranked, &verdicts);
        for (order, room) in [(vec![0], 0), (order.clone(), 0), (order, room)] {
            let mut compiles = Verdicts { verdicts: &verdicts, order: order.iter().cycle(), room, flight: vec![], asked: vec![] };
            let got = config::shortlist(&ranked, &mut compiles);
            proptest::prop_assert_eq!(&got, &want);
            compiles.asked.sort_unstable();
            if room == 0 {
                proptest::prop_assert_eq!(&compiles.asked, &walk);
            } else {
                proptest::prop_assert!(walk.iter().all(|at| compiles.asked.contains(at)), "the walk's compiles");
            }
        }
    }
}

/// Compiles whose verdicts are known, finished in the order `order` picks
/// among those in flight (`[0]`: the order started, as one at a time), idle
/// with fewer than `room` in flight (0: never, nothing started early).
struct Verdicts<'a, I> {
    verdicts: &'a [Compiled],
    order: I,
    room: usize,
    flight: Vec<usize>,
    asked: Vec<usize>,
}

impl<'a, C, I: Iterator<Item = &'a usize>> config::Compiles<C> for Verdicts<'a, I> {
    fn start(&mut self, at: usize, _: C) {
        assert!(!self.asked.contains(&at), "started once");
        self.flight.push(at);
        self.asked.push(at);
    }

    fn idle(&self) -> bool {
        self.flight.len() < self.room
    }

    fn finished(&mut self) -> Option<(usize, Compiled)> {
        let pick = self.order.next().copied().unwrap_or(0) % self.flight.len().max(1);
        let at = (!self.flight.is_empty()).then(|| self.flight.remove(pick))?;
        Some((at, self.verdicts[at]))
    }
}

/// The first clean config is searched for in ranked batches of eight, the
/// search stopping at the batch that holds one: a spill or a failure ahead
/// of it is skipped, every config spilling yields the first that compiles,
/// and nothing compiling finds nothing. `count` configs are ranked.
#[test_case(&[], &[], 20, Some(0), 1; "the first is clean")]
#[test_case(&[0, 1], &[2], 20, Some(3), 1; "spills and a failure skipped")]
#[test_case(&(0..9).collect::<Vec<_>>(), &[], 20, Some(9), 2; "the second batch")]
#[test_case(&[0, 1, 2], &[], 3, Some(0), 1; "every config spills: the first")]
#[test_case(&[1], &[0, 2], 3, Some(1), 1; "the spilled over the failed")]
#[test_case(&[], &[0, 1, 2], 3, None, 1; "nothing compiles")]
#[test_case(&[], &[], 0, None, 0; "nothing ranked")]
fn the_first_clean_config_is_searched_in_small_batches(
    spilled: &[usize],
    failed: &[usize],
    count: usize,
    want: Option<usize>,
    batches: usize,
) {
    let ranked: Vec<Pipe> = (0..count).map(|at| Pipe { at, tile: at }).collect();
    let mut asked = vec![];
    let got = config::first_clean(&ranked, |batch| {
        asked.push(batch.to_vec());
        batch.iter().map(|p| verdict(p.at, spilled, failed)).collect()
    });
    assert_eq!(got, want);
    assert_eq!(asked.len(), batches, "{asked:?}");
    assert!(asked.iter().all(|b| b.len() <= 8), "small batches: {asked:?}");
    assert!(asked.iter().flatten().eq(ranked.iter().take(8 * batches)), "ranked batches: {asked:?}");
}

/// A tile's twins are judged by the time alone: every one that compiles,
/// in order, spilling or not, none set aside for sharing the tile; only a
/// failure is dropped; nothing compiling, nothing.
#[test_case(&[], &[], 4, Some(&[0, 1, 2, 3]); "all clean")]
#[test_case(&[1], &[3], 4, Some(&[0, 1, 2]); "a spill kept, a failure dropped")]
#[test_case(&[0, 1, 2], &[], 3, Some(&[0, 1, 2]); "every one spills")]
#[test_case(&[0], &[1], 2, Some(&[0]); "the spilled when nothing else compiles")]
#[test_case(&[], &[0, 1], 2, None; "nothing compiles")]
fn twins_are_judged_by_time_alone(spilled: &[usize], failed: &[usize], count: usize, want: Option<&[usize]>) {
    let twins: Vec<Pipe> = (0..count).map(|at| Pipe { at, tile: 0 }).collect();
    let got = config::compiled(&twins, |batch| {
        assert_eq!(batch.len(), count, "one batch");
        batch.iter().map(|p| verdict(p.at, spilled, failed)).collect()
    });
    assert_eq!(got.as_deref(), want);
}

/// A GEMM config's twins are the ranking's configs of its block tile and
/// warp grid: every reduction depth, ring depth and unrolling, itself
/// among them, in ranked order.
#[test]
fn a_gemm_tiles_twins_are_its_pipelines() {
    let planner = planner(sm86());
    let ranked = planner.gemm_ranked(1, 704, 1536, 512, &Epilogue::DEFAULT);
    let winner = ranked.iter().find(|c| c.tile[..2] == [64, 64] && c.warps == [2, 2]).copied().unwrap();
    let twins = winner.twins(&ranked);
    assert!(twins.contains(&winner));
    assert!(twins.len() >= 4, "{twins:?}");
    assert!(twins.iter().all(|c| c.tile[..2] == [64, 64] && c.warps == [2, 2]), "{twins:?}");
    assert!(twins.iter().any(|c| c.tile[2] != winner.tile[2]) && twins.iter().any(|c| c.stages() != winner.stages()));
    let order: Vec<usize> = twins.iter().map(|t| ranked.iter().position(|c| c == t).unwrap()).collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
    assert_eq!(config::distinct_configs(&twins), twins);
}

/// A cached or length-masked shape is timed at its capacity and at half of
/// it, no shorter than its splits' key blocks; a plain shape at its keys alone.
#[test_case(448, false, 1, 16 => vec![448]; "plain shape")]
#[test_case(448, true, 1, 16 => vec![448, 224]; "cache at half")]
#[test_case(448, true, 8, 32 => vec![448, 256]; "splits need their blocks")]
#[test_case(16, true, 1, 16 => vec![16]; "one block is its own half")]
fn a_cached_shape_is_timed_at_half_its_capacity_too(tk: usize, below: bool, splits: usize, bkv: usize) -> Vec<usize> {
    let cfg = FaCfg { splits, bkv, ..FaCfg::new(64, bkv, 2) };
    crate::ops::attention::timed_keys(tk, below, &cfg)
}

/// A split convolution's twins keep its split; a split attention's keep its
/// splits and its tuned softmax forms, the ranking's being plain; a norm
/// config is its own only twin.
#[test]
fn variants_keep_their_variant_across_twins() {
    let planner = planner(sm86());
    let ranked: Vec<ConvCfg> =
        planner.conv_ranked(1, 6400, &geom([80, 80], 64, 64, 3, 1, 1, 1), &Epilogue::DEFAULT).to_vec();
    let winner = ConvCfg { split: 3, ..ranked[0] };
    let twins = winner.twins(&ranked);
    assert!(twins.len() >= 2 && twins.iter().all(|c| c.split == 3 && c.gemm.tile() == winner.gemm.tile()), "{twins:?}");
    assert!(twins.iter().all(|c| c.gemm.tile[2] == winner.gemm.tile[2]), "a split keeps its depth: {twins:?}");
    let ranked = planner.attention_ranked(8, 2048, 2048, 64, false, false);
    let forms = Forms { raw_max: true, ..Forms::default() };
    let winner = FaCfg { splits: 4, forms, ..ranked[0] };
    let twins = winner.twins(&ranked);
    assert!(twins.len() >= 2, "{twins:?}");
    assert!(
        twins
            .iter()
            .all(|c| (c.bq, c.bkv, c.key_warps, c.splits, c.forms)
                == (winner.bq, winner.bkv, winner.key_warps, 4, forms)),
        "{twins:?}"
    );
    assert!(twins.iter().any(|c| (c.stages(), c.unroll()) != (winner.stages(), winner.unroll())));
    let norm = NormCfg { br: 8 };
    assert_eq!(norm.twins(&[NormCfg { br: 4 }, norm, NormCfg { br: 16 }]), vec![norm]);
}

/// A split convolution's twins each run whole trips under its split: a
/// tile's depths divide the taps differently, and a twin the kernel cannot
/// build panics the tuner instead of timing (gfx1151's 384→96 probe
/// geometry, split 4 at a depth of 32 handed a depth-64 twin of 54 trips).
#[test_case(sm86(); "sm86")]
#[test_case(amd(AmdArch::Gfx1151, 40); "gfx1151")]
fn a_split_convolutions_twins_divide_its_trips(target: Target) {
    let planner = planner(target);
    let geometries = [([80, 80], 384, 96), ([40, 40], 768, 96), ([80, 80], 64, 64), ([20, 20], 192, 192)];
    let mut checked = 0;
    for (hw, cin, cout) in geometries {
        let g = geom(hw, cin, cout, 3, 1, 1, 1);
        let ranked: Vec<ConvCfg> = planner.conv_ranked(1, hw[0] * hw[1], &g, &Epilogue::DEFAULT).to_vec();
        for &cfg in &ranked {
            for split in [2, 3, 4, 6, 9] {
                if !(g.k() / cfg.gemm.tile[2]).is_multiple_of(split) {
                    continue;
                }
                let winner = ConvCfg { split, ..cfg };
                for twin in winner.twins(&ranked) {
                    let trips = g.k() / twin.gemm.tile[2];
                    assert!(trips.is_multiple_of(split), "{g:?} {winner:?} -> {twin:?}: {trips} trips");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100, "{checked} twins checked");
}

/// The bias form is offered only under a bias: a forms pass asks five
/// pairs with one, the last flipping the direct read, and four without.
#[test]
fn the_bias_form_is_flipped_only_under_a_bias() {
    let winner = FaCfg::new(64, 32, 2);
    for (bias, flips) in [(false, 4), (true, 5)] {
        let mut asked = vec![];
        let kept = crate::ops::attention::forms(winner, bias, |[current, flipped]| {
            asked.push(flipped.forms);
            current
        });
        assert_eq!(kept, winner);
        assert_eq!(asked.len(), flips, "{asked:?}");
        assert_eq!(asked.iter().filter(|f| f.bias_direct).count(), usize::from(bias), "{asked:?}");
    }
}

/// A bias rides a ring slot of its own: admission charges its tile's bytes
/// beside K and V's, refuses a tile whose bias fill does not split into a
/// 16-byte chunk per thread (16 queries by 16 keys on a wave of 64), counts
/// its staged chunks where the fill goes through registers, and every
/// config a biased ranking admits fits with the bias and costs more than
/// it does without one, on every target.
#[test_case(sm86(); "sm86")]
#[test_case(amd(AmdArch::Gfx1151, 40); "gfx1151")]
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
#[test_case(Target { sms: Some(304), ..Target::for_arch(GpuArch::Amd(AmdArch::Gfx942)) }; "gfx942")]
fn a_bias_rides_its_own_ring_slot(target: Target) {
    let cfg = FaCfg::new(64, 32, 2);
    assert_eq!(cfg.smem_bytes(64, true) - cfg.smem_bytes(64, false), 2 * 64 * 32 * 2);
    let small = FaCfg::new(16, 16, 2);
    assert!(small.fits(&target, 64, false));
    assert_eq!(small.fits(&target, 64, true), target.wave == 32, "{:?}", target.arch);
    let regs = |bias| cfg.registers(&target, 64, bias).expect("a lowered tile");
    assert_eq!(
        regs(true) > regs(false),
        target.fill == Fill::Staged,
        "{} with a bias, {} without",
        regs(true),
        regs(false)
    );
    let planner = planner(target.clone());
    let ranked = planner.attention_ranked(8, 512, 512, 64, false, true);
    assert!(!ranked.is_empty());
    let within = |c: &FaCfg| c.smem_bytes(64, true) <= target.smem_bytes;
    assert!(ranked.iter().all(|c| c.fits(&target, 64, true) && within(c)), "{ranked:?}");
    let biased = config::AttentionProblem { tiles: 8, t: 512, tk: 512, d: 64, causal: false, bias: true };
    let plain = config::AttentionProblem { bias: false, ..biased };
    let cost = |a: &config::AttentionProblem, c: &FaCfg| a.admit(&planner, c).expect("admitted").0;
    assert!(ranked.iter().all(|c| cost(&biased, c) > cost(&plain, c)), "{ranked:?}");
}

/// A planner whose device left a field unmeasured (zero) ranks on: the
/// rankings stay non-empty with finite, positive costs, and the planner
/// names the field.
#[test]
fn a_planner_over_a_zero_field_still_ranks() {
    let measured = crate::probe::Measured { costs: Costs { step: 0.0, ..costs() }, unmeasured: vec!["step"] };
    let planner = Planner::measured(sm86(), measured).expect("an SM count");
    assert_eq!(planner.unmeasured, ["step"]);
    let p = config::GemmProblem::new(1, 704, 1536, 512, &Epilogue::DEFAULT);
    let ranked = p.ranked(&planner);
    assert!(!ranked.is_empty());
    assert!(ranked.iter().all(|c| p.admit(&planner, c).is_ok_and(|(cost, _)| cost.is_finite() && cost > 0.0)));
    assert!(!planner.attention_ranked(8, 512, 512, 128, true, false).is_empty());
}

/// At zero costs every config ties: the ranking is degenerate (fewest
/// registers first) but finite, and still lists what lowers.
#[test]
fn a_ranking_at_zero_costs_is_finite() {
    let planner = planned(Device { target: sm86(), costs: Costs::default() });
    let p = config::GemmProblem::new(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let ranked = p.ranked(&planner);
    assert!(!ranked.is_empty());
    assert!(ranked.iter().all(|c| p.admit(&planner, c).is_ok_and(|(cost, _)| cost == 0.0)));
    let a = config::AttentionProblem { tiles: 8, t: 100, tk: 100, d: 64, causal: true, bias: false };
    let ranked = a.ranked(&planner);
    assert!(!ranked.is_empty());
    assert!(ranked.iter().all(|c| a.admit(&planner, c).is_ok_and(|(cost, _)| cost == 0.0)));
}

/// A target capped at static shared memory drops a stage for the gated GEMM:
/// the three-slot ring of the 128×128 tile's 384-wide fill is 72 KB.
#[test]
fn gated_linear_drops_a_stage_under_a_static_cap() {
    let target = Target { smem_bytes: 48 << 10, ..sm86() };
    let list = kernel_plan(linear_plan(target.clone(), &ext(&[4096, 4096]), 4096, true));
    assert_valid(&list, &target, 4096, true);
    assert!(!list.iter().any(|c| c.tile == [128, 128, 32] && c.stages() == 3), "{list:?}");
}

#[test_case(None, &[BF16, BF16], true, Fallback::Target; "no target")]
#[test_case(Some(apple()), &[BF16, BF16], true, Fallback::Target; "no tables for the arch")]
#[test_case(Some(sm86()), &[DType::Float32, DType::Float32], true, Fallback::Dtype; "f32 keeps the graph")]
#[test_case(Some(sm86()), &[BF16, DType::Float32], true, Fallback::Dtype; "mixed operand types")]
#[test_case(Some(sm86()), &[DType::Int32, DType::Int32], true, Fallback::Dtype; "integers")]
#[test_case(Some(sm86()), &[BF16, BF16], false, Fallback::Symbolic; "symbolic past the batch")]
fn every_op_falls_back_alike(target: Option<Target>, dtypes: &[DType], static_dims: bool, why: Fallback) {
    let x = static_dims.then(|| ext(&[2, 128, 1024]));
    let kv = static_dims.then(|| ext(&[2, 128, 16, 64]));
    let q = static_dims.then(|| ext(&[2, 128, 16, 64]));
    let image = static_dims.then(|| ext(&[2, 20, 20, 64]));
    let planner = target.map(planner);
    let target = planner.as_ref();
    assert_eq!(shape::linear(target, dtypes, x.as_ref(), 1024, &Epilogue::DEFAULT), Plan::Graph(why));
    assert_eq!(shape::attention(target, dtypes, q.as_ref(), kv.as_ref(), false, false), Plan::Graph(why));
    assert_eq!(shape::norm(target, dtypes, x.as_ref()), Plan::Graph(why));
    assert_eq!(shape::heads(target, dtypes, x.as_ref(), 64), Plan::Graph(why));
    let g = conv_geom(20, 64, 64, 3, 1);
    assert_eq!(
        shape::conv2d(target, dtypes, dtypes[0].clone(), None, image.as_ref(), &g, 1, &Epilogue::DEFAULT),
        Plan::Graph(why)
    );
}

/// A bound variable that is the reduced dim itself is no batch.
#[test]
fn a_variable_reduced_dim_falls_back() {
    let x = ext_vars(&[64], &[true]);
    assert_eq!(
        shape::linear(Some(&planner(sm86())), &[BF16; 2], Some(&x), 64, &Epilogue::DEFAULT),
        Plan::Graph(Fallback::Symbolic)
    );
    let x = ext_vars(&[1024], &[true]);
    assert_eq!(shape::norm(Some(&planner(sm86())), &[BF16; 2], Some(&x)), Plan::Graph(Fallback::Symbolic));
    let x = ext_vars(&[2, 64, 512], &[false, false, true]);
    assert_eq!(
        shape::linear(Some(&planner(sm86())), &[BF16; 2], Some(&x), 512, &Epilogue::DEFAULT),
        Plan::Graph(Fallback::Symbolic)
    );
    assert_eq!(shape::norm(Some(&planner(sm86())), &[BF16; 2], Some(&x)), Plan::Graph(Fallback::Symbolic));
}

#[test]
fn f16_takes_the_kernels() {
    let f16 = [DType::Float16, DType::Float16];
    let plan = shape::linear(Some(&planner(sm86())), &f16, Some(&ext(&[64, 64])), 64, &Epilogue::DEFAULT);
    assert!(matches!(plan, Plan::Kernel(_)));
}

/// The tune store keys a GEMM by its epilogue's text: without a scale it
/// reads as it did before the field, so stored choices still apply; a scale
/// is its own key and its own program.
#[test]
fn an_unscaled_epilogue_keeps_its_tune_key() {
    let plain = Epilogue { bias: true, residual: true, ..Epilogue::default() };
    assert_eq!(format!("{plain:?}"), "Epilogue { bias: true, act: None, gated: false, residual: true }");
    let half = Epilogue { scale: Some(Scale::new(0.5)), ..plain };
    assert_eq!(format!("{half:?}"), "Epilogue { bias: true, act: None, gated: false, residual: true, scale: 0.5 }");
    let spec = |epilogue| assumed(GemmSpec { epilogue, ..gemm_spec(64, 64, 64) }, BIG_MEASURED);
    assert_ne!(gemm::<BF16T>(&spec(plain)), gemm::<BF16T>(&spec(half)));
}

/// The graph fallback (f32 here) applies the scale between the activation and
/// the residual: `scale·act(x·wᵀ + b) + r`.
#[test_case(Act::None, false; "plain")]
#[test_case(Act::Silu, false; "silu")]
#[test_case(Act::Gelu, true; "geglu")]
fn the_graph_scales_before_the_residual(act: Act, gated: bool) {
    let f = |shape: &[usize], seed: usize| {
        let len = shape.iter().product::<usize>();
        let data: Vec<f32> = (0..len).map(|i| ((i * 7 + seed * 13) % 17) as f32 / 8.0 - 1.0).collect();
        Tensor::from_slice(data).try_reshape(shape.iter().map(|&d| d as isize).collect::<Vec<_>>()).unwrap()
    };
    let (m, n, k) = (5, 6, 4);
    let rows = if gated { 2 * n } else { n };
    let (x, w, b, r) = (f(&[m, k], 1), f(&[rows, k], 2), f(&[rows], 3), f(&[m, n], 4));
    let opts = Linear { bias: Some(&b), act, gated, residual: Some(&r), scale: Some(-0.75), rope: None, into: None };
    let got = tk::linear(&x, &w, opts).unwrap().to_vec::<f32>().unwrap();
    let unscaled = Linear { residual: None, scale: None, ..opts };
    let y = tk::linear(&x, &w, unscaled).unwrap().to_vec::<f32>().unwrap();
    let r = r.to_vec::<f32>().unwrap();
    for (i, g) in got.iter().enumerate() {
        let want = -0.75 * y[i] + r[i];
        assert!((g - want).abs() <= 1e-5 * want.abs().max(1.0), "[{i}] = {g}, want {want}");
    }
}

#[test]
fn by_token_rope_plans_per_batch_with_symbolic_dims() {
    use crate::ops::Rotary;
    use crate::ops::linear::rope_for_linear;

    let b_bound = Variable::new("b", 1, 4).bind(2).unwrap();
    let l_bound = Variable::new("l", 1, 32).bind(16).unwrap();
    fn rotary<'a>(cos: &'a Tensor, sin: &'a Tensor) -> Rotary<'a> {
        Rotary { heads: 2, head_dim: 64, cos, sin, norm: None }
    }

    // Symbolic b and symbolic l -> per_batch: true, seq: 32
    let x_bl = Tensor::empty(&[4, 32, 128], BF16)
        .try_shrink([Some((SInt::Const(0), b_bound.as_sint())), Some((SInt::Const(0), l_bound.as_sint())), None])
        .unwrap();
    let cos_bl = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([Some((SInt::Const(0), b_bound.as_sint())), Some((SInt::Const(0), l_bound.as_sint())), None, None])
        .unwrap();
    let sin_bl = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([Some((SInt::Const(0), b_bound.as_sint())), Some((SInt::Const(0), l_bound.as_sint())), None, None])
        .unwrap();
    let ext_bl = extent(&x_bl.shape().unwrap()).unwrap();
    let (batches, m, _, live_ax) = shape::row_partition(&ext_bl).unwrap();
    assert_eq!((batches, m, live_ax), (4, 32, Some((1, 1))));
    let r = rope_for_linear(Some(rotary(&cos_bl, &sin_bl)), BF16, &ext_bl, batches, m, live_ax.is_some()).unwrap();
    assert!(r.per_batch);
    assert_eq!(r.seq, 32);

    // Static b > 1 and symbolic l -> per_batch: true, seq: 32
    let x_sl =
        Tensor::empty(&[4, 32, 128], BF16).try_shrink([None, Some((SInt::Const(0), l_bound.as_sint())), None]).unwrap();
    let cos_sl = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([None, Some((SInt::Const(0), l_bound.as_sint())), None, None])
        .unwrap();
    let sin_sl = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([None, Some((SInt::Const(0), l_bound.as_sint())), None, None])
        .unwrap();
    let ext_sl = extent(&x_sl.shape().unwrap()).unwrap();
    let (batches, m, _, live_ax) = shape::row_partition(&ext_sl).unwrap();
    assert_eq!((batches, m, live_ax), (4, 32, Some((1, 1))));
    let r = rope_for_linear(Some(rotary(&cos_sl, &sin_sl)), BF16, &ext_sl, batches, m, live_ax.is_some()).unwrap();
    assert!(r.per_batch);
    assert_eq!(r.seq, 32);

    // Symbolic b and static l -> per_batch: true, seq: 32
    let x_bs =
        Tensor::empty(&[4, 32, 128], BF16).try_shrink([Some((SInt::Const(0), b_bound.as_sint())), None, None]).unwrap();
    let cos_bs = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([Some((SInt::Const(0), b_bound.as_sint())), None, None, None])
        .unwrap();
    let sin_bs = Tensor::empty(&[4, 32, 1, 32], BF16)
        .try_shrink([Some((SInt::Const(0), b_bound.as_sint())), None, None, None])
        .unwrap();
    let ext_bs = extent(&x_bs.shape().unwrap()).unwrap();
    let (batches, m, _, live_ax) = shape::row_partition(&ext_bs).unwrap();
    assert_eq!((batches, m, live_ax), (4, 32, None));
    let r = rope_for_linear(Some(rotary(&cos_bs, &sin_bs)), BF16, &ext_bs, batches, m, live_ax.is_some()).unwrap();
    assert!(r.per_batch);
    assert_eq!(r.seq, 32);

    // Mismatched cos capacity is refused (falls back to graph rotation)
    let cos_bad = Tensor::empty(&[2, 32, 1, 32], BF16);
    let sin_bad = Tensor::empty(&[2, 32, 1, 32], BF16);
    assert!(rope_for_linear(Some(rotary(&cos_bad, &sin_bad)), BF16, &ext_sl, 4, 32, true).is_none());

    // Static batch and length keeps flat B * L mode (per_batch: false)
    let x_static = Tensor::empty(&[4, 32, 128], BF16);
    let cos_static = Tensor::empty(&[4, 32, 1, 32], BF16);
    let sin_static = Tensor::empty(&[4, 32, 1, 32], BF16);
    let ext_static = extent(&x_static.shape().unwrap()).unwrap();
    let (batches, m, _, live_ax) = shape::row_partition(&ext_static).unwrap();
    assert_eq!((batches, m, live_ax), (1, 128, None));
    let r = rope_for_linear(Some(rotary(&cos_static, &sin_static)), BF16, &ext_static, batches, m, false).unwrap();
    assert!(!r.per_batch);
    assert_eq!(r.seq, 128);
}

// ---- attention ---------------------------------------------------------------------

/// Every head size whose K/V fills divide among a block's threads plans
/// valid attention configs on sm_86 (a prefill of 100 queries over 37 keys),
/// with and without a bias. One whose layout count is past the register
/// file plans too: the compiled kernels decide, and the graph runs where
/// every one spills.
#[test_case(64, Ok(()); "d 64")]
#[test_case(128, Ok(()); "d 128")]
#[test_case(48, Ok(()); "d 48")]
#[test_case(32, Ok(()); "d 32")]
#[test_case(256, Ok(()); "d 256")]
#[test_case(40, Err(Fallback::Shape); "d 40 off the atoms")]
fn attention_plans(d: usize, want: Result<(), Fallback>) {
    let target = sm86();
    let (q, kv) = (ext(&[2, 100, 8, d]), ext(&[2, 37, 2, d]));
    for dtypes in [&[BF16; 3][..], &[BF16; 4]] {
        match shape::attention(Some(&planner(target.clone())), dtypes, Some(&q), Some(&kv), false, false) {
            Plan::Kernel(list) => {
                assert!(want.is_ok() && !list.is_empty(), "{list:?}");
                assert!(
                    list.iter().all(|c| c.fits(&target, d, false) && c.smem_bytes(d, false) <= target.smem_bytes),
                    "{list:?}"
                );
            }
            Plan::Graph(why) => assert_eq!(Err(why), want),
        }
    }
}

/// A bias takes the kernel in the stream type only.
#[test_case(BF16, true; "bf16")]
#[test_case(DType::Float16, false; "f16 under bf16")]
#[test_case(DType::Float32, false; "f32")]
fn biased_attention_plans(bias: DType, kernel: bool) {
    let (q, kv) = (ext(&[2, 100, 8, 64]), ext(&[2, 100, 8, 64]));
    let plan = shape::attention(Some(&planner(sm86())), &[BF16, BF16, BF16, bias], Some(&q), Some(&kv), false, false);
    assert_eq!(matches!(plan, Plan::Kernel(_)), kernel, "{plan:?}");
    if !kernel {
        assert_eq!(plan, Plan::Graph(Fallback::Dtype));
    }
}

fn attention_list(d: usize, smem: usize) -> (Target, Arc<[FaCfg]>) {
    let target = Target { smem_bytes: smem, ..sm86() };
    let (q, kv) = (ext(&[2, 100, 8, d]), ext(&[2, 37, 2, d]));
    let list =
        kernel_plan(shape::attention(Some(&planner(target.clone())), &[BF16; 3], Some(&q), Some(&kv), false, false));
    (target, list)
}

/// The ranking spans query and key block sizes within shared memory at one
/// or two atom rows per warp, each config once, its untested shortlist one
/// pipeline per tile (a tile's rows per warp are part of it). The score
/// tile needs no scratch there: the `mma.sync` accumulator is its A operand.
#[test_case(64, 99 << 10; "d 64")]
#[test_case(128, 99 << 10; "d 128")]
#[test_case(128, 48 << 10; "d 128 under a static cap")]
fn attention_candidates(d: usize, smem: usize) {
    let (target, list) = attention_list(d, smem);
    assert!(list.len() >= 4, "{list:?}");
    assert!(list.iter().all(|c| c.smem_bytes(d, false) <= smem && c.fits(&target, d, false)), "{list:?}");
    for (i, c) in list.iter().enumerate() {
        assert!(!list[..i].contains(c), "{c:?} twice");
    }
    let short = first_eight(&list);
    assert!(short.len() >= 4, "{short:?}");
    for (i, c) in short.iter().enumerate() {
        let tile = |c: &FaCfg| (c.bq, c.bkv, c.warp_rows);
        assert!(!short[..i].iter().any(|o| tile(o) == tile(c)), "one pipeline per tile: {short:?}");
    }
    assert!(list.iter().any(|c| c.warp_rows == 32) && list.iter().any(|c| c.warp_rows == 16), "{list:?}");
}

/// A warp past the queries adds the work of its padded rows. Where the
/// tiles fill the device, a decoder step's lead has one warp per 16
/// queries, no more; where they leave SIMDs idle, a padded warp runs on one
/// of them, so the lead has at most as many warps as an SM has SIMDs.
#[test_case(4, 1, 64; "one query, d 64, 32 tiles")]
#[test_case(4, 16, 128; "sixteen queries, d 128, 32 tiles")]
#[test_case(4, 17, 64; "seventeen queries, 32 tiles")]
#[test_case(4, 100, 64; "a prefill fills a block")]
#[test_case(64, 1, 64; "one query, d 64, 512 tiles")]
#[test_case(64, 16, 128; "sixteen queries, d 128, 512 tiles")]
fn decode_attention_leads_with_the_queries_warps(batch: usize, t: usize, d: usize) {
    let (q, kv) = (ext(&[batch, t, 8, d]), ext(&[batch, 1500, 8, d]));
    let list = kernel_plan(shape::attention(Some(&planner(sm86())), &[BF16; 3], Some(&q), Some(&kv), false, false));
    let (lead, queries) = (list[0], t.div_ceil(16) * 16);
    let filled = batch * 8 >= 16 * sm86().sms.unwrap() as usize;
    let most = if filled { queries } else { queries.max(16 * sm86().occupancy.simds as usize) };
    assert!(lead.bq <= most, "{lead:?} for {t} queries");
    if filled && t <= 16 {
        assert_eq!(lead.bq, 16, "{list:?}");
    }
}

/// One and two always; around two blocks per SM otherwise, never past the
/// key blocks.
#[test_case(20, 24, &[1, 2, 3, 6]; "twenty tiles on 28 SMs")]
#[test_case(20, 2, &[1, 2]; "two key blocks")]
#[test_case(224, 24, &[1, 2]; "enough tiles already")]
#[test_case(1, 24, &[1, 2, 24]; "one tile: the blocks cap")]
fn split_candidates(tiles: usize, blocks: usize, want: &[usize]) {
    assert_eq!(planner(sm86()).splits(tiles, blocks), want);
}

/// Under gfx1151's probed costs the probe shapes' rankings (B 4, H 8, T
/// 2048) hold the tiles measured fastest on that chip in their first eight:
/// `(64, 16)` at `d = 64`, and `(64, 16)` or `(128, 16)` at `d = 128`
/// (26 TFLOP/s, 2026-10-13).
#[test_case(64, false, &[(64, 16)]; "d 64")]
#[test_case(64, true, &[(64, 16)]; "d 64 causal")]
#[test_case(128, false, &[(64, 16), (128, 16)]; "d 128")]
#[test_case(128, true, &[(64, 16), (128, 16)]; "d 128 causal")]
fn gfx1151_attention_shortlists_hold_the_measured_tiles(d: usize, causal: bool, measured: &[(usize, usize)]) {
    let planner = planned(Device { target: amd(AmdArch::Gfx1151, 40), costs: super::gfx1151_costs() });
    let list = first_eight(&planner.attention_ranked(32, 2048, 2048, d, causal, false));
    let tiles: Vec<(usize, usize)> = list.iter().map(|c| (c.bq, c.bkv)).collect();
    assert!(measured.iter().any(|m| tiles.contains(m)), "{measured:?} not in {tiles:?}");
}

/// Under gfx1151's probed costs no block of fewer warps than the CU's two
/// SIMDs leads the 4096³ ranking (one-warp 256×256 tiles led it, measured
/// at 1–3 TFLOP/s, before a round was bound by one wave's issue).
#[test]
fn gfx1151_gemm_ranking_leads_with_full_blocks() {
    let planner = planned(Device { target: amd(AmdArch::Gfx1151, 40), costs: super::gfx1151_costs() });
    let list = first_eight(&planner.gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT));
    let simds = planner.device.target.occupancy.simds;
    assert!(list.iter().all(|c| c.warps[0] * c.warps[1] >= simds), "{list:?}");
}

/// A named split count is honoured: the configs with that many key blocks
/// stay, at that count; past the most any config has, it is capped there;
/// without one every config stays unsplit.
#[test_case(Some(2), 128, &[(16, 64, 2), (16, 32, 2)]; "two splits drop the one-block config")]
#[test_case(Some(4), 128, &[(16, 32, 4)]; "four splits keep the four-block config")]
#[test_case(Some(9), 128, &[(16, 32, 4)]; "past every config: capped at the most")]
#[test_case(Some(2), 16, &[(16, 128, 1), (16, 64, 1), (16, 32, 1)]; "one key block: unsplit")]
#[test_case(None, 128, &[(16, 128, 1), (16, 64, 1), (16, 32, 1)]; "none named: unsplit")]
fn a_named_split_count_is_honoured(splits: Option<usize>, tk: usize, want: &[(usize, usize, usize)]) {
    let ranked = [FaCfg::new(16, 128, 2), FaCfg::new(16, 64, 2), FaCfg::new(16, 32, 2)];
    let got: Vec<_> = split_ranked(&ranked, splits, tk).iter().map(|c| (c.bq, c.bkv, c.splits)).collect();
    assert_eq!(got, want);
}

/// The decoder step that lost its named splits on gfx1151 (sixteen queries
/// at `d = 48` over 128 cached keys, two splits): its whole ranking keeps
/// the two splits, whichever config leads.
#[test]
fn a_decoder_steps_ranking_keeps_its_named_splits() {
    let planner = planned(Device { target: amd(AmdArch::Gfx1151, 40), costs: super::gfx1151_costs() });
    let ranked = planner.attention_ranked(5 * 16, 16, 128, 48, false, false);
    let split = split_ranked(&ranked, Some(2), 128);
    assert!(!split.is_empty() && split.iter().all(|c| c.splits == 2 && 128usize.div_ceil(c.bkv) >= 2), "{split:?}");
}

/// The softmax forms and the tiles are tuned in turn: a forms pass on the
/// ranking's first clean config, the tiles over the ranking under the
/// forms it kept, and a forms pass on their winner. A pass visits each form
/// once, in order, and keeps a flip only where it measured faster (a tie
/// keeps the forms so far), the store choosing as the tuner's does.
#[test]
fn the_forms_and_tiles_are_tuned_in_turn() {
    use crate::tune::{TuneKey, TuneStore};
    #[derive(Debug, PartialEq)]
    enum Asked {
        FirstClean,
        Pair(FaCfg, FaCfg),
        Tiles(Vec<FaCfg>),
    }
    let store = TuneStore::at(None);
    let ranked = [FaCfg::new(128, 32, 2), FaCfg::new(64, 16, 2)];
    // Truncation and the late sum measure faster, the raw maximum ties, and
    // under truncation the second tile wins.
    let ns = |c: &FaCfg| {
        let f = c.forms;
        100 - 10 * u64::from(f.truncate_p) - 5 * u64::from(f.sum_after) + u64::from(f.skip_rescale)
            - 20 * u64::from(f.truncate_p && c.bq == 64)
    };
    let asked = std::cell::RefCell::new(vec![]);
    let fastest = |list: &[FaCfg]| {
        let key = TuneKey::new("attention", &sm86(), 0, svod_dtype::ScalarDType::BFloat16, &[], &format!("{list:?}"));
        let chosen = store.select(&key, list.len(), || 0, || list.iter().map(|c| Some(ns(c))).collect());
        list[chosen.unwrap_or(0)]
    };
    let tuned = descend(
        &ranked,
        false,
        |r| {
            asked.borrow_mut().push(Asked::FirstClean);
            r[0]
        },
        |r| {
            asked.borrow_mut().push(Asked::Tiles(r.to_vec()));
            fastest(r)
        },
        |[current, flipped]| {
            asked.borrow_mut().push(Asked::Pair(current, flipped));
            fastest(&[current, flipped])
        },
    );
    let asked = asked.into_inner();
    assert_eq!(asked.len(), 10, "{asked:?}");
    assert_eq!(asked[0], Asked::FirstClean);
    let pairs = |at: std::ops::Range<usize>, tile: (usize, usize)| {
        for (k, a) in asked[at].iter().enumerate() {
            let Asked::Pair(current, flipped) = a else { panic!("a forms pair, not {a:?}") };
            assert_eq!((current.bq, current.bkv), tile);
            assert_eq!(flipped.forms, crate::ops::attention::FORMS[k](current.forms), "form {k} flipped");
        }
    };
    pairs(1..5, (128, 32));
    let forms = Forms { truncate_p: true, sum_after: true, ..Forms::default() };
    let formed = ranked.map(|c| FaCfg { forms, ..c }).to_vec();
    assert_eq!(asked[5], Asked::Tiles(formed), "the tiles under the first pass's forms");
    pairs(6..10, (64, 16));
    assert_eq!(tuned, FaCfg { forms, ..FaCfg::new(64, 16, 2) });
}

#[test]
fn attention_with_symbolic_keys_falls_back() {
    let q = ext(&[2, 100, 8, 64]);
    assert_eq!(
        shape::attention(Some(&planner(sm86())), &[BF16; 3], Some(&q), None, false, false),
        Plan::Graph(Fallback::Symbolic)
    );
}

// ---- heads -------------------------------------------------------------------------

#[test_case(64, Ok(NormCfg { br: 4 }); "d 64")]
#[test_case(128, Ok(NormCfg { br: 4 }); "d 128")]
#[test_case(48, Err(Fallback::Shape); "d 48")]
#[test_case(512, Err(Fallback::Shape); "d 512")]
fn heads_plan(d: usize, want: Result<NormCfg, Fallback>) {
    let x = ext(&[2, 100, 12 * d]);
    assert_eq!(first(shape::heads(Some(&planner(sm86())), &[BF16], Some(&x), d)), want);
}

#[test]
fn heads_keep_the_graph_for_a_weight_off_the_stream_dtype() {
    let x = ext(&[2, 100, 12 * 64]);
    assert_eq!(
        shape::heads(Some(&planner(sm86())), &[BF16, DType::Float16], Some(&x), 64),
        Plan::Graph(Fallback::Dtype)
    );
}

#[test]
fn heads_need_three_dims() {
    let x = ext(&[200, 12 * 64]);
    assert_eq!(shape::heads(Some(&planner(sm86())), &[BF16], Some(&x), 64), Plan::Graph(Fallback::Shape));
}

// ---- nearest -----------------------------------------------------------------------

/// The plan of rows `x` against candidates `c`, both of `dtype`, keeping `k`
/// scores a row under `metric`, without floors, `groups` or not.
fn nearest_plan(
    planner: &Planner,
    dtype: DType,
    x: &Extent,
    c: &Extent,
    metric: Metric,
    groups: bool,
    k: usize,
) -> Plan<NearestCfg> {
    shape::nearest(Some(planner), &[dtype.clone(), dtype], Some(x), Some(c), metric, Floors::default(), groups, k)
}

/// The nearest gate: any depth (padded to the core's, rows past what a lane
/// holds streamed), 16-bit operands of one type, rows and candidates
/// present, no more candidates than the f32 index holds, a list of any
/// length (none empty); each listed config fits, holds its ring and its
/// list's registers.
#[test_case(&[1000, 5], &[2000, 5], BF16, 1, Ok(()); "a shallow depth pads")]
#[test_case(&[1 << 16, 64], &[1 << 16, 64], BF16, 1, Ok(()); "a large self-join")]
#[test_case(&[37, 130], &[1, 130], DType::Float16, 1, Ok(()); "one candidate")]
#[test_case(&[1000, 64], &[1000, 64], DType::Float32, 1, Err(Fallback::Dtype); "f32 keeps the graph")]
#[test_case(&[0, 64], &[10, 64], BF16, 1, Err(Fallback::Shape); "no rows")]
#[test_case(&[10, 64], &[(1 << 24) + 1, 64], BF16, 1, Err(Fallback::Shape); "past the f32 index")]
#[test_case(&[1000, 4096], &[1000, 4096], BF16, 1, Ok(()); "rows too deep to hold stream")]
#[test_case(&[1 << 16, 64], &[1 << 16, 64], BF16, 2, Ok(()); "a list of two")]
#[test_case(&[1 << 16, 768], &[1 << 16, 768], DType::Float16, 16, Ok(()); "a list of 16 streamed")]
#[test_case(&[37, 130], &[5, 130], BF16, 8, Ok(()); "a list longer than the candidates")]
#[test_case(&[1 << 16, 128], &[1 << 16, 128], BF16, 32, Ok(()); "the longest register list")]
#[test_case(&[1 << 16, 128], &[1 << 16, 128], BF16, 33, Ok(()); "past the register list")]
#[test_case(&[1 << 16, 768], &[1 << 16, 768], DType::Float16, 1024, Ok(()); "a list of 1024 streamed")]
#[test_case(&[1000, 64], &[1 << 20, 64], BF16, 100, Ok(()); "a long list of many candidates")]
#[test_case(&[1 << 16, 768], &[1 << 16, 768], DType::Int8, 8, Ok(()); "8-bit rows streamed")]
#[test_case(&[1000, 100], &[1 << 20, 100], DType::Int8, 80, Ok(()); "8-bit rows at a padded depth")]
#[test_case(&[37, 130], &[5, 130], DType::Int8, 1, Ok(()); "8-bit rows past the candidates")]
#[test_case(&[1000, 64], &[1000, 64], DType::Float32, 8, Err(Fallback::Dtype); "an f32 list keeps the graph")]
#[test_case(&[1000, 64], &[1000, 64], BF16, 0, Err(Fallback::Shape); "an empty list")]
fn nearest_plans(x: &[usize], c: &[usize], dtype: DType, k: usize, want: Result<(), Fallback>) {
    for target in [sm86(), amd(AmdArch::Gfx1201, 64), amd(AmdArch::Gfx942, 304)] {
        let planner = planner(target.clone());
        let scalar = dtype.scalar().unwrap();
        match nearest_plan(&planner, dtype.clone(), &ext(x), &ext(c), Metric::L2, true, k) {
            Plan::Kernel(list) => {
                assert_eq!(want, Ok(()), "{list:?}");
                let d = planner.nearest_depth(x[1], scalar).unwrap();
                let atom = target.geometry_of(scalar).unwrap();
                assert!(d >= x[1] && d.is_multiple_of(atom.k as usize) && d.is_multiple_of(16));
                for (i, cfg) in list.iter().enumerate() {
                    assert!(cfg.fits(&target, d, scalar) && cfg.smem_bytes(d, scalar) <= target.smem_bytes, "{cfg:?}");
                    let held = cfg.held(&target, d, k, scalar).unwrap();
                    assert!(held <= target.lane_budget(cfg.warps()), "{cfg:?} holds {held}");
                    assert!(!list[..i].contains(cfg), "{cfg:?} twice");
                }
            }
            Plan::Graph(why) => assert_eq!(Err(why), want),
        }
    }
}

/// A list holds its pairs of `[rows, w]` tiles (and half as many again for
/// a merge's network) and its lanes' queue beside the scores
/// ([`LaneQueue`](crate::kernels::nearest::LaneQueue)), their
/// columns spread over the lanes sharing a row (one register per 16 rows a
/// column pair of a row's two lanes where RDNA issues the product swapped,
/// two for a quad of lanes on CUDA), and four row vectors (the vote's slot
/// and the pass), and in rounds the trip's deals; its deals and merges
/// cost: the cost and registers rise
/// with `k`, from a least alone, whose registers the scores' count covers;
/// past [`REGISTER_K`](config::REGISTER_K) a list is left out.
#[test_case(sm86(), 2, 4; "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64), 1, 2; "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40), 1, 2; "gfx1151")]
fn a_list_costs_its_registers_and_merges(target: Target, per_16_rows: u32, sharing: u32) {
    use crate::kernels::nearest::LaneQueue;
    use crate::ops::config::{REGISTER_K, Rejected, TargetRejected};
    let planner = planner(target.clone());
    let cfg = NearestCfg::new(64, 32, 2);
    let p = |k| self_join(1 << 16, 1 << 16, 64, Metric::SquaredL2, k);
    let regs = |k| cfg.registers(&target, 64, k, svod_dtype::ScalarDType::Float16).unwrap();
    let LaneQueue { width, depth, .. } = LaneQueue::PORTABLE;
    let (width, depth) = (width.get(), depth.get());
    assert_eq!(cfg.sharing(&target, 64, svod_dtype::ScalarDType::Float16), Some(sharing as usize));
    let deals = (cfg.bkv / width) as u32;
    for k in [2, 8, 32] {
        let pairs = (k as u32).next_power_of_two().max(width as u32) / width as u32;
        let tile = per_16_rows * width as u32 / sharing;
        let want = (3 * pairs + 2 * depth as u32 + deals) * tile + 4 * per_16_rows;
        assert_eq!(regs(k) - regs(1), want, "k {k}");
        let passes = NearestCfg { lanes: Some(LaneQueue { passes: true, ..LaneQueue::PORTABLE }), ..cfg };
        let held = passes.registers(&target, 64, k, svod_dtype::ScalarDType::Float16).unwrap() - regs(1);
        assert_eq!(held, want - deals * tile, "k {k} in passes");
    }
    let costs: Vec<f64> = [1, 2, 4, 8, 16].map(|k| p(k).admit(&planner, &cfg).unwrap().0).to_vec();
    assert!(costs.is_sorted_by(|a, b| a < b), "{costs:?}");
    let past = REGISTER_K + 1;
    assert_eq!(
        p(past).admit(&planner, &cfg),
        Err(Rejected::Target(TargetRejected::TopK { k: past, most: REGISTER_K }))
    );
}

/// A list past 32 is ranked two ways besides the registers (up to
/// [`REGISTER_K`](config::REGISTER_K)): a register queue merged into the
/// outputs, whose lanes hold its tiles and the merge's beside them (not the
/// list's), and a score matrix whose listing kernel holds the list (its
/// product holds none). Both cost more the longer the list; a register list
/// past its most is left out.
#[test_case(sm86(); "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40); "gfx1151")]
fn a_long_list_is_queued_or_listed_from_a_matrix(target: Target) {
    use crate::kernels::nearest::{Pow2, SelectCfg, Way};
    use crate::ops::config::{REGISTER_K, Rejected, TargetRejected};
    let planner = planner(target.clone());
    let p = |k| self_join(1 << 15, 1 << 15, 64, Metric::SquaredL2, k);
    let base = NearestCfg::new(32, 16, 2);
    let queued = NearestCfg { list: Way::Queued(Pow2::of(32)), ..base };
    let matrix = NearestCfg { list: Way::Matrix(SelectCfg { warps: 4, queue: 2, filter: false }), ..base };
    let regs = |cfg: &NearestCfg, k| cfg.registers(&target, 64, k, svod_dtype::ScalarDType::Float16).unwrap();
    for k in [64, 256, 1024] {
        assert_eq!(regs(&queued, k), regs(&queued, 64), "a queue's registers whatever its list's length");
        assert_eq!(regs(&matrix, k), regs(&base, 1), "a score matrix's product holds no list");
    }
    assert!(regs(&queued, 64) > regs(&base, REGISTER_K), "the merge's tiles beside the queue's");
    for cfg in [queued, matrix] {
        let costs: Vec<f64> = [64, 128, 256, 1024].map(|k| p(k).admit(&planner, &cfg).unwrap().0).to_vec();
        assert!(costs.is_sorted_by(|a, b| a < b), "{cfg:?}: {costs:?}");
    }
    let past = REGISTER_K + 1;
    assert_eq!(
        p(past).admit(&planner, &base),
        Err(Rejected::Target(TargetRejected::TopK { k: past, most: REGISTER_K }))
    );
    assert_eq!(
        p(16).admit(&planner, &queued),
        Err(Rejected::Target(TargetRejected::Lowers)),
        "a queue as long as the list"
    );
    let ways = |k| {
        let lattice = p(k).lattice(&target);
        let has = |f: fn(&NearestCfg) -> bool| lattice.iter().any(f);
        [has(|c| c.list == Way::Registers), has(|c| c.queue().is_some()), has(|c| c.select().is_some())]
    };
    assert_eq!(ways(32), [true, false, false], "a list of 32 in registers alone");
    assert_eq!(ways(REGISTER_K), [true, true, true], "a list of {REGISTER_K} every way");
    assert_eq!(ways(REGISTER_K + 1), [false, true, true], "past the registers");
}

/// Modern embeddings plan a kernel: past the depth a lane holds (`held`,
/// of the depths here) the ranking leads with rows streamed along the
/// depth, and where they fit with resident rows, which a streamed tile
/// reads again for every candidate tile. CDNA's 512-register lanes hold
/// 512.
#[test_case(sm86(), 64; "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64), 64; "gfx1201")]
#[test_case(amd(AmdArch::Gfx1151, 40), 64; "gfx1151")]
#[test_case(amd(AmdArch::Gfx942, 304), 512; "gfx942")]
fn deep_rows_stream(target: Target, held: usize) {
    let planner = planner(target.clone());
    for metric in [Metric::SquaredL2, Metric::NegDot] {
        for d in [64, 512, 768, 1024] {
            let plan = nearest_plan(&planner, BF16, &ext(&[1 << 16, d]), &ext(&[1 << 16, d]), metric, false, 1);
            let Plan::Kernel(list) = plan else { panic!("d{d} {metric:?}: {plan:?}") };
            assert_eq!(list[0].bk.is_some(), d > held, "d{d} {metric:?}: {:?}", list[0]);
        }
    }
}

/// A streamed tile costs more than the resident one where the rows fit: it
/// fills and reads its query rows again for every candidate tile and starts
/// its ring empty at each; past the lane's registers only it is admitted.
#[test_case(sm86(); "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
fn a_streamed_tile_pays_its_rows_again(target: Target) {
    use crate::ops::config::{Rejected, TargetRejected};
    let planner = planner(target);
    let (resident, streamed) = (NearestCfg::new(64, 64, 2), NearestCfg::streamed(64, 64, 32, 2));
    let p = |d| self_join(1 << 16, 1 << 16, d, Metric::SquaredL2, 1);
    let (r, s) = (p(64).admit(&planner, &resident).unwrap().0, p(64).admit(&planner, &streamed).unwrap().0);
    assert!(r < s, "resident {r} against streamed {s}");
    assert!(matches!(
        p(1024).admit(&planner, &resident),
        Err(Rejected::Target(TargetRejected::Registers { .. } | TargetRejected::Smem { .. }))
    ));
    assert!(p(1024).admit(&planner, &streamed).is_ok());
}

/// Rows bound to a variable plan as the rows at their bound (the kernels
/// take the bound rows at launch); bound candidates take the graph.
#[test]
fn bound_rows_plan_at_their_bound_bound_candidates_take_the_graph() {
    let planner = planner(sm86());
    let plan = |x: Extent, c: Extent| nearest_plan(&planner, BF16, &x, &c, Metric::SquaredL2, false, 1);
    let bound = ext_vars(&[100, 64], &[true, false]);
    assert_eq!(plan(bound.clone(), ext(&[300, 64])), plan(ext(&[100, 64]), ext(&[300, 64])));
    assert!(matches!(plan(bound.clone(), ext(&[300, 64])), Plan::Kernel(_)));
    assert_eq!(plan(ext(&[100, 64]), bound), Plan::Graph(Fallback::Symbolic));
    // A symbolic depth (non-leading dim) still takes the graph.
    let sym_depth = ext_vars(&[100, 64], &[false, true]);
    assert_eq!(plan(sym_depth, ext(&[300, 64])), Plan::Graph(Fallback::Symbolic));
}

/// A list's way follows its length's bound, a live list planned as the
/// list of its bound: registers up to [`config::REGISTER_K`], queued into the
/// outputs and through a score matrix from 33 on (at 1024 scores the score
/// matrix's tiles prune the queued lists, many times its cost), and nothing
/// past the candidates' f32 index.
#[test_case(16, true, false; "registers alone")]
#[test_case(33, true, true; "registers and the long ways")]
#[test_case(64, true, true; "the longest register list")]
#[test_case(65, false, true; "past the registers")]
#[test_case(1024, false, true; "the long ways alone")]
fn a_list_plans_by_its_bound(k: usize, registers: bool, long: bool) {
    let x = ext_vars(&[4096, 128], &[true, false]);
    let plan = nearest_plan(&planner(sm86()), BF16, &x, &ext(&[8192, 128]), Metric::NegDot, false, k);
    let Plan::Kernel(ranked) = plan else { panic!("k {k} plans no kernel: {plan:?}") };
    let has = |f: fn(&NearestCfg) -> bool| ranked.iter().any(f);
    assert_eq!(has(|c| c.list == crate::kernels::nearest::Way::Registers), registers, "k {k}: register lists");
    assert_eq!(has(|c| c.queue().is_some()), long && k < 1024, "k {k}: queued lists");
    assert_eq!(has(|c| c.select().is_some()), long, "k {k}: score matrices");
}

/// The cost charges every pair's epilogue beside the product: at a shallow
/// depth the eighth of the product a 16-deep pair needs still costs more
/// than an eighth of a 128-deep one, and every operation an option adds a
/// pair (the row norm, a floor, the groups' compare and select) costs more.
#[test_case(sm86(); "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64); "gfx1201")]
fn the_nearest_cost_charges_every_pair(target: Target) {
    let planner = planner(target.clone());
    let cfg = NearestCfg::new(64, 64, 2);
    let cost = |d, metric, floors, groups| {
        let p = config::NearestProblem { floors, groups, ..self_join(1 << 16, 1 << 16, d, metric, 1) };
        p.admit(&planner, &cfg).unwrap().0
    };
    let plain = |d| cost(d, Metric::ShiftedL2, Floors::default(), false);
    assert!(plain(16) > plain(128) / 8.0, "{} against {}", plain(16), plain(128));
    let both = Floors { row: true, col: true };
    let ladder = [
        plain(32),
        cost(32, Metric::SquaredL2, Floors::default(), false),
        cost(32, Metric::L2, both, false),
        cost(32, Metric::L2, both, true),
    ];
    assert!(ladder.is_sorted_by(|a, b| a < b), "{ladder:?}");
}

// ---- norms -------------------------------------------------------------------------

#[test_case(1024, Ok(vec![4, 8, 16]); "1024")]
#[test_case(256, Ok(vec![4, 8, 16]); "256")]
#[test_case(768, Ok(vec![4, 8, 16]); "768, three spans of 256")]
#[test_case(384, Err(Fallback::Shape); "not a multiple of 256")]
#[test_case(128, Err(Fallback::Shape); "narrower than a warp's loads")]
#[test_case(4096, Err(Fallback::Shape); "wider than the measured range")]
fn norm_plans(d: usize, want: Result<Vec<usize>, Fallback>) {
    let want = want.map_or_else(Plan::Graph, |rows| Plan::Kernel(rows.into_iter().map(|br| NormCfg { br }).collect()));
    assert_eq!(shape::norm(Some(&planner(sm86())), &[BF16; 2], Some(&ext(&[37, d]))), want);
}

// ---- extents -------------------------------------------------------------------------

/// Dims come back at capacity; bound variables on any axis are recorded, while
/// compound/unbounded symbolic expressions return `None`.
#[test]
fn extents_record_bound_variables_per_axis() {
    let var = Variable::new("b", 1, 6);
    let bound = var.bind(2).unwrap();
    let lvar = Variable::new("l", 16, 64);
    let lbound = lvar.bind(32).unwrap();
    let t = Tensor::empty(&[6, 64, 5], BF16).try_shrink([Some((SInt::Const(0), bound.as_sint())), None, None]).unwrap();
    let e = extent(&t.shape().unwrap()).expect("a bound batch");
    assert_eq!(e, ext_vars(&[6, 64, 5], &[true, false, false]));
    assert_eq!(shape::bound_var(&t.shape().unwrap()[0]), Some(crate::ir::Var { name: "b".into(), min: 1, max: 6 }));

    let e = extent(&Tensor::empty(&[6, 3], BF16).shape().unwrap()).unwrap();
    assert_eq!(e, ext(&[6, 3]));

    let swapped = t.try_permute(&[1, 0, 2]).unwrap();
    assert_eq!(extent(&swapped.shape().unwrap()), Some(ext_vars(&[64, 6, 5], &[false, true, false])));

    let both = Tensor::empty(&[6, 64, 5], BF16)
        .try_shrink([Some((SInt::Const(0), bound.as_sint())), Some((SInt::Const(0), lbound.as_sint())), None])
        .unwrap();
    assert_eq!(extent(&both.shape().unwrap()), Some(ext_vars(&[6, 64, 5], &[true, true, false])));

    // A compound symbolic expression is not a single bound variable.
    let compound = &[bound.as_sint() + SInt::Const(1), SInt::Const(64)];
    assert!(extent(compound).is_none());
}

/// A variable pinned to one value (a JIT's `with_<var>_fixed`) plans as the
/// constant it is, while the operand keeps its symbolic dim.
#[test]
fn a_pinned_variable_plans_static() {
    let pinned = Variable::new("b", 2, 2).bind(2).unwrap();
    let t = Tensor::empty(&[2, 3, 5], BF16).try_shrink([Some((SInt::Const(0), pinned.as_sint())), None, None]).unwrap();
    let e = extent(&t.shape().unwrap()).expect("a pinned batch");
    assert_eq!(e, ext(&[2, 3, 5]));
    assert!(shape::bound_var(&t.shape().unwrap()[0]).unwrap().pinned());
    assert!(shape::live_var(&t.shape().unwrap()[0]).is_none());
}

/// Sequence-length variables (alone or alongside a batch variable) admit fast
/// kernels for linear, norm, heads, and attention while conv2d and unsupported
/// axes stay on the graph.
#[test]
fn sequence_length_variables_plan_kernels() {
    let p = planner(sm86());
    let bf16_2 = [BF16, BF16];
    let bf16_3 = [BF16, BF16, BF16];

    // [B, L, D] with both B and L symbolic, and with static B > 1 + symbolic L:
    // the batches flatten into the rows, one GEMM of B·L rows under either.
    for x in [ext_vars(&[4, 64, 768], &[true, true, false]), ext_vars(&[4, 64, 768], &[false, true, false])] {
        assert!(matches!(shape::linear(Some(&p), &bf16_2, Some(&x), 2304, &Epilogue::DEFAULT), Plan::Kernel(_)));
        assert!(matches!(shape::norm(Some(&p), &bf16_2, Some(&x)), Plan::Kernel(_)));
        assert!(matches!(shape::heads(Some(&p), &[BF16], Some(&x), 64), Plan::Kernel(_)));
    }
    // Static B=4 + symbolic L plans the same 256-row GEMM as B and L both
    // symbolic: one batch of the flattened rows, as static B=4, L=64 does.
    let static_b_sym_l = ext_vars(&[4, 64, 768], &[false, true, false]);
    let same_grid = ext_vars(&[4, 64, 768], &[true, true, false]);
    let flat = shape::linear(Some(&p), &bf16_2, Some(&static_b_sym_l), 768, &Epilogue::DEFAULT);
    assert_eq!(flat, shape::linear(Some(&p), &bf16_2, Some(&same_grid), 768, &Epilogue::DEFAULT));
    assert_eq!(flat, Plan::Kernel(p.gemm_ranked(1, 256, 768, 768, &Epilogue::DEFAULT)));
    assert_eq!(flat, shape::linear(Some(&p), &bf16_2, Some(&ext(&[4, 64, 768])), 768, &Epilogue::DEFAULT));

    // Attention admits symbolic B, T, Tk, rejects symbolic H or D.
    let q = ext_vars(&[4, 64, 12, 64], &[true, true, false, false]);
    assert!(matches!(shape::attention(Some(&p), &bf16_3, Some(&q), Some(&q), false, false), Plan::Kernel(_)));
    let bad_h = ext_vars(&[4, 64, 12, 64], &[false, false, true, false]);
    assert_eq!(
        shape::attention(Some(&p), &bf16_3, Some(&bad_h), Some(&q), false, false),
        Plan::Graph(Fallback::Symbolic)
    );

    // Conv2d rejects non-leading symbolic dims.
    let g = conv_geom(20, 64, 64, 3, 1);
    let sym_h = ext_vars(&[2, 20, 20, 64], &[false, true, false, false]);
    assert_eq!(
        shape::conv2d(Some(&p), &bf16_2, BF16, None, Some(&sym_h), &g, 1, &Epilogue::DEFAULT),
        Plan::Graph(Fallback::Symbolic)
    );
}

#[test]
fn no_device_no_kernels() {
    assert!(!tk::supported(&DeviceSpec::metal(0)));
    assert!(!tk::supported(&DeviceSpec::cuda(99)));
}

// ---- errors ----------------------------------------------------------------------------

fn t(shape: &[usize], dtype: DType) -> Tensor {
    Tensor::empty(shape, dtype)
}

#[test]
fn semantic_mismatches_are_errors() {
    let x = t(&[4, 64], BF16);
    let err = |r: tk::Result<Tensor>| r.expect_err("an error");
    let err3 = |r: tk::Result<(Tensor, Tensor, Tensor)>| r.expect_err("an error");
    assert!(matches!(err(tk::linear(&x, &t(&[32, 48], BF16), Linear::default())), Error::Shape { operand: "w", .. }));
    assert!(matches!(
        err(tk::linear(&x, &t(&[32, 64], DType::Float16), Linear::default())),
        Error::Dtype { operand: "w", .. }
    ));
    let gated = Linear { gated: true, ..Linear::default() };
    assert!(matches!(err(tk::linear(&x, &t(&[33, 64], BF16), gated)), Error::Shape { operand: "w", .. }));
    let bias = t(&[32], BF16);
    let opts = Linear { bias: Some(&bias), gated: true, ..Linear::default() };
    assert!(matches!(err(tk::linear(&x, &t(&[64, 64], BF16), opts)), Error::Shape { operand: "bias", .. }));
    let residual = t(&[4, 64], BF16);
    let opts = Linear { residual: Some(&residual), ..Linear::default() };
    assert!(matches!(err(tk::linear(&x, &t(&[32, 64], BF16), opts)), Error::Shape { operand: "residual", .. }));

    let q = t(&[2, 10, 6, 64], BF16);
    let kv = t(&[2, 12, 4, 64], BF16);
    assert!(matches!(err(tk::attention(&q, &kv, &kv, Attn::default())), Error::Heads { heads: 6, kv_heads: 4, .. }));
    let kv2 = t(&[2, 12, 2, 64], BF16);
    let v = t(&[2, 11, 2, 64], BF16);
    assert!(matches!(err(tk::attention(&q, &kv2, &v, Attn::default())), Error::Shape { operand: "v", .. }));
    let short = t(&[2, 12, 2, 32], BF16);
    assert!(matches!(err(tk::attention(&q, &short, &short, Attn::default())), Error::Shape { operand: "k", .. }));
    let lens = t(&[2, 1], DType::Int32);
    let opts = Attn { keys: KeyMask::Lens(&lens), ..Attn::default() };
    assert!(matches!(err(tk::attention(&q, &kv2, &kv2, opts)), Error::Shape { operand: "key lens", .. }));
    let mask = t(&[2, 10], DType::Bool);
    let opts = Attn { keys: KeyMask::Bool(&mask), ..Attn::default() };
    assert!(matches!(err(tk::attention(&q, &kv2, &kv2, opts)), Error::Shape { operand: "key mask", .. }));
    let seg = t(&[2, 12], DType::Int32);
    let opts = Attn { seg_start: Some(&seg), ..Attn::default() };
    assert!(matches!(err(tk::attention(&q, &kv2, &kv2, opts)), Error::Shape { operand: "seg start", .. }));
    let cache = t(&[3, 12, 6, 64], BF16);
    let plain = Cache { head_start: 0, kv_heads: 2, row_map: None, appended: None, app_lens: None };
    let opts = Attn { cache: Some(plain), ..Attn::default() };
    assert!(
        matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "k", .. }),
        "rows need a map"
    );
    let map = t(&[2], DType::Int32);
    let opts = Attn { cache: Some(Cache { head_start: 5, row_map: Some(&map), ..plain }), ..Attn::default() };
    assert!(
        matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "k", .. }),
        "heads past the row"
    );
    let app = t(&[2, 1, 2, 64], BF16);
    let opts =
        Attn { cache: Some(Cache { row_map: Some(&map), appended: Some((&app, &app)), ..plain }), ..Attn::default() };
    assert!(
        matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "key lens", .. }),
        "appended needs lens"
    );
    let lens = t(&[2], DType::Int32);
    let wide = t(&[2, 1, 3, 64], BF16);
    let with_lens = Attn { keys: KeyMask::Lens(&lens), ..Attn::default() };
    let opts = Attn { cache: Some(Cache { row_map: Some(&map), appended: Some((&app, &wide)), ..plain }), ..with_lens };
    assert!(matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "appended v", .. }));
    let bias = t(&[2, 6, 10, 13], BF16);
    let opts = Attn { cache: Some(Cache { row_map: Some(&map), appended: Some((&app, &app)), ..plain }), ..with_lens };
    assert!(tk::attention(&q, &cache, &cache, Attn { bias: Some(&bias), ..opts }).is_ok(), "the appended column");
    for dims in [[2, 6, 10, 12], [3, 6, 10, 13], [2, 2, 10, 13], [2, 6, 12, 13]] {
        let bias = t(&dims, BF16);
        let opts = Attn { bias: Some(&bias), ..opts };
        let got = tk::attention(&q, &cache, &cache, opts);
        assert!(matches!(err(got), Error::Shape { operand: "bias", .. }), "{dims:?}");
    }
    let rows = t(&[2, 8, 2, 64], BF16);
    let eight = Cache { row_map: Some(&map), appended: Some((&rows, &rows)), ..plain };
    let wide = t(&[2, 6, 10, 20], BF16);
    let opts = Attn { cache: Some(eight), bias: Some(&wide), ..with_lens };
    assert!(tk::attention(&q, &cache, &cache, opts).is_ok(), "eight appended columns");
    let opts = Attn { cache: Some(Cache { app_lens: Some(&lens), ..eight }), ..with_lens };
    assert!(tk::attention(&q, &cache, &cache, opts).is_ok(), "counted appended rows");
    let opts = Attn { cache: Some(Cache { app_lens: Some(&map), row_map: Some(&map), ..plain }), ..with_lens };
    assert!(
        matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "appended lens", .. }),
        "a count needs appended rows"
    );
    let opts = Attn { cache: Some(Cache { app_lens: Some(&seg), ..eight }), ..with_lens };
    assert!(matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "appended lens", .. }));
    let none = t(&[2, 0, 2, 64], BF16);
    let opts = Attn { cache: Some(Cache { appended: Some((&none, &none)), ..eight }), ..with_lens };
    assert!(matches!(err(tk::attention(&q, &cache, &cache, opts)), Error::Shape { operand: "appended k", .. }));
    let bias = t(&[1, 6, 10, 12], BF16);
    assert!(tk::attention(&q, &kv2, &kv2, Attn { bias: Some(&bias), ..Attn::default() }).is_ok(), "shared");
    // Off the stream dtype is the graph's to handle, not an error.
    let bias = t(&[2, 6, 10, 12], DType::Float32);
    assert!(tk::attention(&q, &kv2, &kv2, Attn { bias: Some(&bias), ..Attn::default() }).is_ok(), "f32 bias");

    let qkv = t(&[2, 10, 8 * 64], BF16);
    let split = Qkv { heads: 4, kv_heads: 2, head_dim: 64, q_norm: None, k_norm: None, eps: 1e-6, rope: None };
    let bad = Qkv { kv_heads: 3, ..split };
    assert!(matches!(err3(tk::heads(&qkv, bad)), Error::Heads { heads: 4, kv_heads: 3, .. }));
    let bad = Qkv { heads: 8, ..split };
    assert!(matches!(err3(tk::heads(&qkv, bad)), Error::Shape { operand: "qkv", .. }));
    let w = t(&[32], BF16);
    let bad = Qkv { k_norm: Some(&w), ..split };
    assert!(matches!(err3(tk::heads(&qkv, bad)), Error::Shape { operand: "k norm", .. }));
    // Off the stream dtype is the graph's to handle, not an error.
    let w16 = t(&[64], DType::Float16);
    assert!(tk::heads(&qkv, Qkv { q_norm: Some(&w16), ..split }).is_ok());
    let cos = t(&[1, 10, 1, 64], BF16);
    let bad = Qkv { rope: Some((&cos, &cos)), ..split };
    assert!(matches!(err3(tk::heads(&qkv, bad)), Error::Shape { operand: "cos", .. }));
    let cos = t(&[1, 10, 1, 32], BF16);
    let sin = t(&[2, 10, 1, 32], BF16);
    let bad = Qkv { rope: Some((&cos, &sin)), ..split };
    assert!(matches!(err3(tk::heads(&qkv, bad)), Error::Shape { operand: "sin", .. }));

    let w = t(&[32], BF16);
    assert!(matches!(err(tk::layer_norm(&x, &w, None, 1e-5)), Error::Shape { operand: "w", .. }));
    let w = t(&[64], BF16);
    let r = t(&[4, 32], BF16);
    assert!(matches!(tk::add_rms_norm(&x, &r, &w, 1e-5).map(|_| ()), Err(Error::Shape { operand: "residual", .. })));
}

// ---- conv2d ------------------------------------------------------------------------

fn conv_geom(hw: usize, cin: usize, cout: usize, k: usize, s: usize) -> crate::kernels::conv::ConvGeom {
    crate::kernels::conv::ConvGeom {
        h: hw,
        w: hw,
        cin,
        cout,
        kernel: [k, k],
        stride: [s, s],
        pad: [k / 2, k / 2],
        dilation: [1, 1],
    }
}

/// The untuned pick's output width: never padding the channels by more than
/// an eighth (a body of 96 channels takes no 128-wide tile); a 48-channel
/// body, whose steps would be one depth, takes the graph on the cp.async path.
fn conv_plan(x: &[usize], g: crate::kernels::conv::ConvGeom, groups: usize) -> Result<usize, Fallback> {
    let plan =
        shape::conv2d(Some(&planner(sm86())), &[F16; 3], F16, None, Some(&ext(x)), &g, groups, &Epilogue::DEFAULT);
    first(plan).map(|c| c.gemm.tile[1])
}

const F16: DType = DType::Float16;

#[test_case(&[1, 80, 80, 384], conv_geom(80, 384, 96, 3, 1), 1, Ok(96); "head conv, 96 wide")]
#[test_case(&[1, 20, 20, 192], conv_geom(20, 192, 192, 3, 1), 1, Ok(192); "a starved shallow body")]
#[test_case(&[8, 80, 80, 384], conv_geom(80, 384, 384, 3, 2), 1, Ok(384); "a static batch folds into the rows")]
#[test_case(&[1, 40, 40, 192], conv_geom(40, 192, 192, 3, 1), 1, Ok(192); "a shallow body filling the device")]
#[test_case(&[1, 80, 80, 96], conv_geom(80, 96, 96, 3, 1), 1, Ok(96); "96 wide, shallow")]
#[test_case(&[1, 640, 640, 3], conv_geom(640, 3, 96, 3, 2), 1, Err(Fallback::Shape); "rgb stem")]
#[test_case(&[1, 160, 160, 48], conv_geom(160, 48, 48, 3, 1), 1, Err(Fallback::Config); "48 wide takes the graph")]
#[test_case(&[1, 20, 20, 64], conv_geom(20, 64, 60, 3, 1), 1, Err(Fallback::Shape); "cout off 8")]
#[test_case(&[1, 20, 20, 64], conv_geom(20, 64, 64, 3, 1), 64, Err(Fallback::Shape); "depthwise")]
#[test_case(&[0, 20, 20, 64], conv_geom(20, 64, 64, 3, 1), 1, Err(Fallback::Shape); "no images")]
#[test_case(&[1, 1, 1, 64], conv_geom(1, 64, 64, 5, 1).with_pad(0), 1, Err(Fallback::Shape); "empty output")]
fn conv_plans(x: &[usize], g: crate::kernels::conv::ConvGeom, groups: usize, want: Result<usize, Fallback>) {
    match (conv_plan(x, g, groups), want) {
        (Ok(bn), Ok(cout)) => {
            assert!(8 * (cout.div_ceil(bn) * bn - cout) <= cout.div_ceil(bn) * bn, "{bn} pads {cout}")
        }
        (got, want) => assert_eq!(got, want),
    }
}

#[test_case(&[F16, F16, F16], DType::Float32, Some(DType::Float32), true; "f32 out with an f32 residual")]
#[test_case(&[F16, F16, F16], DType::Float32, Some(F16), false; "residual off the output type")]
#[test_case(&[F16, F16, F16], DType::BFloat16, None, false; "another half output")]
#[test_case(&[DType::Float32; 3], DType::Float32, None, false; "f32 keeps the graph")]
#[test_case(&[F16, BF16, F16], F16, None, false; "mixed operands")]
fn conv_dtype_plans(dtypes: &[DType], out: DType, residual: Option<DType>, kernel: bool) {
    let g = conv_geom(80, 384, 96, 3, 1);
    let plan = shape::conv2d(
        Some(&planner(sm86())),
        dtypes,
        out,
        residual,
        Some(&ext(&[1, 80, 80, 384])),
        &g,
        1,
        &Epilogue::DEFAULT,
    );
    assert_eq!(matches!(plan, Plan::Kernel(_)), kernel, "{plan:?}");
    if !kernel {
        assert_eq!(plan, Plan::Graph(Fallback::Dtype));
    }
}

/// A bound batch walks grid z: candidates for one image's rows, the batch
/// counted toward the grid.
#[test]
fn a_bound_conv_batch_plans_per_image() {
    let g = conv_geom(80, 384, 384, 3, 2);
    let x = ext_vars(&[8, 80, 80, 384], &[true, false, false, false]);
    let plan = shape::conv2d(Some(&planner(sm86())), &[F16; 3], F16, None, Some(&x), &g, 1, &Epilogue::DEFAULT);
    assert_eq!(plan, Plan::Kernel(planner(sm86()).conv_ranked(8, 1600, &g, &Epilogue::DEFAULT)));
}

/// RDNA plans kernels from the lattice under its own facts: register-staged
/// rings of one slot (rolled: there is nothing to fold) or two (unrolled
/// over the slots), 16×16 WMMA-tileable warp grids, attention within 64 KB
/// of LDS with the scratch its probabilities may cross (RDNA3's accumulator
/// cannot feed the P·V product as it stands): the 16-bit tile per key
/// warp, charged as a bound.
#[test]
fn rdna_plans_register_staged_kernels() {
    let target = amd(AmdArch::Gfx1100, 48);
    let gemms = kernel_plan(linear_plan(target.clone(), &ext(&[4096, 4096]), 4096, false));
    assert_valid(&gemms, &target, 4096, false);
    assert!(first_eight(&gemms).iter().all(|c| c.unroll() == (c.stages() == 2) && c.fits(&target)), "{gemms:?}");
    for (d, t) in [(64, 1500), (64, 1)] {
        let q = ext(&[1, t, 8, d]);
        let fa =
            kernel_plan(shape::attention(Some(&planner(target.clone())), &[BF16; 3], Some(&q), Some(&q), false, false));
        let within = |c: &FaCfg| c.smem_bytes(d, false) <= 64 << 10;
        assert!(fa.iter().all(|c| c.stages() == 2 && within(c)), "{fa:?}");
        assert!(
            fa.iter().any(|c| c.smem_bytes(64, false) == 64 << 10),
            "a 64 KB-exact tile is admitted: its probabilities exchange, not cross"
        );
    }
    assert!(matches!(
        shape::norm(Some(&planner(target.clone())), &[BF16; 2], Some(&ext(&[37, 1024]))),
        Plan::Kernel(_)
    ));
}

/// Two atom rows per warp are a variant of a tile, never its representative:
/// the d64 biased attention's shortlist on gfx1151 (under its measured
/// costs; its 128×64 tile's rings and bias ring fill the 64 KB exactly, its
/// probabilities exchanged) and gfx1201 is the
/// one of a lattice without the variant, tile for tile, and every two-row
/// config follows its one-row twin, from blocks of 64 queries, so the
/// twins stage times it beside the contender tiles. On gfx942 the d128
/// pick's tile carries its two-row pipelines as twins.
#[test_case(gfx1151_planner(), &[(256, 32), (128, 64), (128, 32), (64, 32), (64, 16), (64, 64), (32, 16), (32, 32), (32, 64), (16, 16), (16, 32), (16, 64)]; "gfx1151")]
#[test_case(planner(amd(AmdArch::Gfx1201, 64)), &[(256, 32), (128, 64), (128, 32), (64, 32), (64, 64), (64, 16), (32, 32), (32, 16), (32, 64), (16, 32), (16, 16), (16, 64)]; "gfx1201")]
fn two_atom_rows_are_a_variant_not_a_tile(target: Planner, tiles: &[(usize, usize)]) {
    use crate::ops::config::{representatives, shortlist};
    let ranked = target.attention_ranked(32, 2048, 2048, 64, false, true);
    let reps = representatives(&ranked);
    assert!(reps.iter().all(|c| c.warp_rows == narrowest_warp_rows(c.core, WARP_ROWS, c.bq)), "{reps:?}");
    let clean = vec![Compiled::Clean; reps.len()];
    let mut compiles = Verdicts { verdicts: &clean, order: [0].iter().cycle(), room: 0, flight: vec![], asked: vec![] };
    let at = shortlist(&reps, &mut compiles).expect("a shortlist");
    assert_eq!(at.iter().map(|&i| (reps[i].bq, reps[i].bkv)).collect::<Vec<_>>(), tiles);
    for (i, wide) in ranked.iter().enumerate().filter(|(_, c)| !c.represents()) {
        let one = FaCfg { warp_rows: WARP_ROWS, ..*wide };
        assert!(wide.bq >= 64 && ranked[..i].contains(&one), "{wide:?} without its one-row twin before it");
        assert!(one.twins(&ranked).contains(wide), "{wide:?} is not its tile's twin");
    }
    let gfx942 = planner(amd(AmdArch::Gfx942, 304));
    let ranked = gfx942.attention_ranked(32, 2048, 2048, 128, false, false);
    let pick = FaCfg::new(128, 32, 2);
    assert!(pick.twins(&ranked).iter().any(|c| c.warp_rows == 2 * WARP_ROWS), "{ranked:?}");
}

/// A warp-level block past eight row warps holds them at the rows that keep it
/// to eight, as the tile it represents.
#[test]
fn a_wide_block_keeps_to_eight_row_warps() {
    let ranked = planner(amd(AmdArch::Gfx942, 304)).attention_ranked(32, 2048, 2048, 128, false, false);
    assert!(ranked.iter().filter(|c| c.core == Core::Warp).all(|c| c.row_warps() <= 8), "{ranked:?}");
    let wide = ranked.iter().find(|c| c.bq == 256).expect("a block of 256 queries ranked");
    assert_eq!(wide.warp_rows, 2 * WARP_ROWS);
    assert!(wide.represents(), "{wide:?}");
    variants_follow(&ranked);
}

/// On a target with the warpgroup core the attention lattice spans both
/// cores, the core part of a tile (a different kernel structure, never a
/// twin): a warpgroup config keeps one atom row per warp, takes no two-row
/// variant, and its twins are its own core's pipelines. A warp-level config
/// of one atom row prints as it did before either field existed.
#[test]
fn the_wide_core_is_a_tile_of_its_own() {
    let target = amd(AmdArch::Gfx942, 304);
    let ranked = planner(target).attention_ranked(32, 2048, 2048, 128, false, false);
    let wide: Vec<&FaCfg> = ranked.iter().filter(|c| c.core == Core::Wide).collect();
    assert!(!wide.is_empty(), "{ranked:?}");
    for c in wide {
        assert!(c.represents(), "{c:?}");
        assert!(c.warp_rows.is_multiple_of(32), "{c:?}");
        assert!(c.twins(&ranked).iter().all(|t| t.core == Core::Wide), "{c:?}");
        assert_eq!(FaCfg::of_code(&c.code()).as_ref(), Some(c), "{c:?}");
    }
}

#[test]
fn the_warpgroup_core_is_a_tile_of_its_own() {
    use crate::ops::config::representatives;
    let ranked = planner(super::targets::hopper()).attention_ranked(32, 2048, 2048, 128, false, false);
    let group: Vec<&FaCfg> = ranked.iter().filter(|c| c.core == Core::Group).collect();
    assert!(!group.is_empty(), "no warpgroup config ranked");
    assert!(group.iter().all(|c| c.warp_rows == WARP_ROWS), "{group:?}");
    assert!(ranked.iter().any(|c| c.core == Core::Warp && c.warp_rows == 2 * WARP_ROWS), "no two-row variant");
    // A ring's bulk-filled twins are timed beside it and stand for no tile:
    // the block-barrier ring and the one leaving its slots, both offered.
    let bulk = |c: &FaCfg| matches!(c.schedule, Schedule::Bulk { .. });
    let leaving = |c: &FaCfg| matches!(c.schedule, Schedule::Bulk { leave: true, .. });
    for c in &group {
        assert!(c.represents() != bulk(c) && c.tile() != FaCfg { core: Core::Warp, ..**c }.tile());
        assert!(c.twins(&ranked).iter().all(|t| t.core == Core::Group), "{c:?} twins a warp-level config");
        assert!(c.twins(&ranked).iter().any(bulk), "{c:?} has no bulk-filled twin");
        assert!(c.twins(&ranked).iter().any(|t| bulk(t) && !leaving(t)), "{c:?} has no block-barrier bulk twin");
        assert!(c.twins(&ranked).iter().any(leaving), "{c:?} has no leaving twin");
        assert_eq!(FaCfg::of_code(&c.code()).as_ref(), Some(*c), "{c:?}");
    }
    assert_eq!(
        representatives(&ranked).len(),
        ranked.iter().filter(|c| c.warp_rows == narrowest_warp_rows(c.core, WARP_ROWS, c.bq) && !bulk(c)).count()
    );
    variants_follow(&ranked);
}

/// A bulk-filled attention twin needs key blocks that tile the keys: a last
/// block past them would bring in the next sequence's values.
#[test_case(2048; "whole key blocks")]
#[test_case(2000; "a last key block past the keys")]
fn a_bulk_filled_attention_twin_tiles_the_keys(tk: usize) {
    let ranked = planner(super::targets::hopper()).attention_ranked(32, 2048, tk, 128, false, false);
    let bulk = |c: &&FaCfg| matches!(c.schedule, Schedule::Bulk { .. });
    let rings: Vec<&FaCfg> = ranked.iter().filter(|c| c.core == Core::Group && !bulk(c)).collect();
    assert!(!rings.is_empty(), "no warpgroup ring ranked");
    for c in rings {
        let twinned = c.twins(&ranked).iter().any(|t| matches!(t.schedule, Schedule::Bulk { .. }));
        assert_eq!(twinned, tk.is_multiple_of(c.bkv), "{c:?}");
    }
}

fn gfx1151_planner() -> Planner {
    planned(Device { target: amd(AmdArch::Gfx1151, 40), costs: super::gfx1151_costs() })
}

/// The 8-bit search is priced at its own step: where a card's 8-bit core
/// runs a step at a quarter (sm_86) or half (gfx1201) of the 16-bit cost,
/// its best ranked self-join at 16384 rows by depth 768 costs less than the
/// f16 one's (the model: 0.30 and 0.57 of it, its fill and fragment bytes
/// halved too).
#[test_case(sm86(), crate::test::unit::sm86_costs(), 0.2, 0.4; "sm_86")]
#[test_case(amd(AmdArch::Gfx1201, 64), crate::test::unit::gfx1201_costs(), 0.45, 0.7; "gfx1201")]
fn an_8_bit_search_is_priced_at_its_step(target: Target, costs: Costs, low: f64, high: f64) {
    use svod_dtype::ScalarDType;
    let planner = planned(Device { target, costs });
    let best = |dtype| {
        let p = config::NearestProblem { dtype, ..self_join(16384, 16384, 768, Metric::NegDot, 1) };
        let ranked = planner.nearest_ranked(p);
        p.admit(&planner, &ranked[0]).expect("ranked").0
    };
    let ratio = best(ScalarDType::Int8) / best(ScalarDType::Float16);
    assert!((low..high).contains(&ratio), "8-bit over f16: {ratio:.3}");
}

/// A stream of `unique` distinct bytes, `shared` of it among the blocks in
/// flight, its re-reads through the whole of it.
fn stream(unique: f64, shared: f64) -> config::Stream {
    config::Stream { unique, shared, ..config::Stream::default() }
}

/// A config is admitted for the spec it runs, not for another: the lead of
/// a 4096³ GEMM is refused for 40×40 over a K its step does not divide
/// (built from the 4096³ admission, that kernel dropped the K tail), and
/// some lead that holds an ungated weight is refused for the gated one,
/// whose second ring of B tiles it has no room for.
#[test]
fn a_config_is_admitted_for_its_own_spec_alone() {
    let planner = planner(sm86());
    let spec = |m, n, k, gated| GemmSpec { epilogue: Epilogue { gated, ..Epilogue::DEFAULT }, ..gemm_spec(m, n, k) };
    let ranked = planner.gemm_ranked(1, 4096, 4096, 4096, &Epilogue::DEFAULT);
    let lead = ranked[0];
    assert!(spec(4096, 4096, 4096, false).admitted(&planner, lead).is_ok());
    let small = spec(40, 40, lead.tile[2] + 8, false).admitted(&planner, lead);
    assert_eq!(small.err(), Some(config::Rejected::Shape(config::ShapeRejected::Divides)));
    let overflows = |c: &GemmCfg| {
        let why = spec(4096, 4096, 4096, true).admitted(&planner, *c).err();
        matches!(why, Some(config::Rejected::Target(config::TargetRejected::Smem { .. })))
    };
    assert!(ranked.iter().any(overflows), "every lead holds a gated weight: {ranked:?}");
}

/// `short_live_spec` returns `None` without live rows or when `m <= 64`, and
/// scales a per-batch count's `short_m = (m / 4).clamp(64, 128).min(m)` for
/// larger capacities under both static and variable batches.
#[test_case(128, 64; "m 128 -> 64")]
#[test_case(256, 64; "m 256 -> 64")]
#[test_case(512, 128; "m 512 -> 128")]
fn short_live_spec_calibrates_m_and_batch(m: usize, want_m: usize) {
    use crate::ir::Var;
    use crate::kernels::Batch;
    use crate::kernels::gemm::Rope;
    use crate::ops::linear::short_live_spec;

    let live = Var { name: "t".into(), min: 1, max: m as i64 };
    let static_spec = GemmSpec {
        batch: Batch::Static(2),
        live: Some(LiveRows::PerBatch(live.clone().into())),
        ..gemm_spec(m, 1024, 1024)
    };
    let short = short_live_spec(&static_spec).expect("short spec for m > 64");
    assert_eq!(short.m, want_m);
    assert_eq!(short.batch, Batch::Static(2));
    assert!(short.live.is_none());

    let var_b = Var { name: "b".into(), min: 1, max: 8 };
    let rope = Rope { heads: 8, head_dim: 64, seq: m, per_batch: false, norm: None };
    let var_spec = GemmSpec {
        batch: Batch::Var(var_b),
        live: Some(LiveRows::PerBatch(live.into())),
        epilogue: Epilogue { rope: Some(rope), ..Epilogue::DEFAULT },
        ..gemm_spec(m, 1024, 1024)
    };
    let short_var = short_live_spec(&var_spec).expect("short var spec for m > 64");
    assert_eq!(short_var.m, want_m);
    assert_eq!(short_var.batch, Batch::Static(4));
    assert!(short_var.live.is_none());
    assert_eq!(short_var.epilogue.rope.unwrap().seq, want_m);

    let no_live = GemmSpec { live: None, ..static_spec };
    assert!(short_live_spec(&no_live).is_none());
}

#[test_case(32; "m 32")]
#[test_case(64; "m 64")]
fn short_live_spec_is_none_for_small_m(m: usize) {
    use crate::ir::Var;
    use crate::ops::linear::short_live_spec;

    let live = Var { name: "t".into(), min: 1, max: m as i64 };
    let spec = GemmSpec { live: Some(LiveRows::PerBatch(live.into())), ..gemm_spec(m, 1024, 1024) };
    assert!(short_live_spec(&spec).is_none());
}

/// `live_ranked` filters candidates to the intersection admitted by both full
/// and short specs (never pairing 1-program and 2-program candidates), and
/// falls back to `None` only when that intersection is empty.
#[test]
fn live_ranked_intersects_full_and_short_admission() {
    use crate::ir::Var;
    use crate::kernels::Admits;
    use crate::kernels::gemm::Rope;
    use crate::ops::linear::{live_ranked, short_live_spec};

    let planner = planner(sm86());
    let live = Var { name: "t".into(), min: 1, max: 512 };
    let rope = Rope { heads: 8, head_dim: 64, seq: 512, per_batch: false, norm: None };
    let spec = GemmSpec {
        live: Some(LiveRows::PerBatch(live.into())),
        epilogue: Epilogue { rope: Some(rope), ..Epilogue::DEFAULT },
        ..gemm_spec(512, 1024, 1024)
    };
    let short = short_live_spec(&spec).expect("short spec");
    let ranked = planner.gemm_ranked(1, 512, 1024, 1024, &spec.epilogue);
    let full_problem = spec.problem();
    let short_problem = short.problem();

    let (paired, filtered) = live_ranked(&planner, &spec, &ranked);
    if paired.is_some() {
        assert!(!filtered.is_empty());
        assert!(
            filtered
                .iter()
                .all(|c| full_problem.admit(&planner, c).is_ok() && short_problem.admit(&planner, c).is_ok())
        );
    } else {
        assert_eq!(filtered.as_slice(), &*ranked);
    }

    let rejected_only: Vec<GemmCfg> =
        ranked.iter().copied().filter(|c| short_problem.admit(&planner, c).is_err()).collect();
    if !rejected_only.is_empty() {
        let (paired_none, fallback) = live_ranked(&planner, &spec, &rejected_only);
        assert!(paired_none.is_none());
        assert_eq!(fallback, rejected_only);
    }
}

/// `merge_live_cfgs` keeps the leading `config::FIRST` distinct full-capacity
/// tiles ahead of short-capacity tiles so `SVOD_TK_TUNE=0` (`first_clean`)
/// walks full-capacity order, while keeping distinct short tiles inside
/// `SHORTLIST`.
#[test]
fn merge_live_cfgs_preserves_full_order_for_first_clean() {
    use crate::ops::linear::merge_live_cfgs;

    let planner = planner(sm86());
    let full = planner.gemm_ranked(1, 512, 1024, 1024, &Epilogue::DEFAULT);
    let short = planner.gemm_ranked(1, 128, 1024, 1024, &Epilogue::DEFAULT);
    let merged = merge_live_cfgs(&full, &short);
    let full_distinct: Vec<GemmCfg> = config::distinct(&config::representatives(&full)).collect();
    let merged_distinct: Vec<GemmCfg> = config::distinct(&config::representatives(&merged)).collect();
    let lead = config::FIRST.min(full_distinct.len());
    assert_eq!(&merged_distinct[..lead], &full_distinct[..lead]);
    let short_distinct: Vec<GemmCfg> = config::distinct(&config::representatives(&short))
        .filter(|c| !merged_distinct[..lead].iter().any(|h| h.tile() == c.tile()))
        .take(config::FIRST)
        .collect();
    for s in short_distinct {
        let pos = merged_distinct.iter().position(|c| c.tile() == s.tile()).expect("short tile in merged");
        assert!(pos >= lead && pos < SHORTLIST, "short tile at {pos} outside [{lead}, {SHORTLIST})");
    }
}

/// Static `linear` tuning salt and `Rope::Debug` stay unchanged when no
/// live rows are present.
#[test]
fn static_gemm_salt_and_rope_debug_are_unchanged() {
    use crate::kernels::Batch;
    use crate::kernels::gemm::Rope;

    let rope = Rope { heads: 8, head_dim: 64, seq: 512, per_batch: false, norm: None };
    let spec = GemmSpec { epilogue: Epilogue { rope: Some(rope), ..Epilogue::DEFAULT }, ..gemm_spec(512, 1024, 1024) };
    assert!(spec.live.is_none());
    assert_eq!(spec.batch, Batch::Static(1));
    assert_eq!(
        format!("{:?}", (spec.batch.clone(), spec.epilogue)),
        format!("{:?}", (Batch::Static(1), Epilogue { rope: Some(rope), ..Epilogue::DEFAULT }))
    );
    let rope_dbg = format!("{rope:?}");
    assert!(rope_dbg.contains("heads: 8"));
    assert!(rope_dbg.contains("head_dim: 64"));
    assert!(rope_dbg.contains("seq: 512"));
}

#[test]
fn bound_live_dim_and_extent_extract_scaled_symbolic_dims() {
    use std::num::NonZeroUsize;

    use svod_ir::UOp;

    use crate::ir::Var;
    use crate::kernels::LiveDim;

    let t_q = SInt::from(UOp::define_var("t_q".to_string(), 1, 200));
    let d2 = 2usize * &t_q;
    let d4 = 4usize * &t_q;
    let d8_nested = 2usize * &d4;

    let want_var = Var { name: "t_q".into(), min: 1, max: 200 };
    assert_eq!(shape::bound_live_dim(&d2), Some(LiveDim::scaled(want_var.clone(), NonZeroUsize::new(2).unwrap())));
    assert_eq!(shape::bound_live_dim(&d4), Some(LiveDim::scaled(want_var.clone(), NonZeroUsize::new(4).unwrap())));
    assert_eq!(
        shape::bound_live_dim(&d8_nested),
        Some(LiveDim::scaled(want_var.clone(), NonZeroUsize::new(8).unwrap()))
    );

    let ext = extent(&[SInt::Const(2), d4, SInt::Const(31), SInt::Const(16)]).expect("scaled 4-D extent");
    assert_eq!(ext.dims, vec![2, 800, 31, 16]);
    assert_eq!(ext.vars, vec![false, true, false, false]);

    // Unit-scale Debug delegates directly to Var::Debug for tune-store key stability.
    assert_eq!(format!("{:?}", LiveDim::unit(want_var.clone())), format!("{want_var:?}"));
    assert_eq!(
        format!("{:?}", LiveDim::scaled(want_var.clone(), NonZeroUsize::new(4).unwrap())),
        format!("{want_var:?}*4")
    );
}

#[test]
fn row_partition_supports_4d_scaled_seq_and_rejects_invalid_layouts() {
    use crate::ops::shape::Fallback;

    let ext_static_b = shape::Extent { dims: vec![2, 800, 31, 16], vars: vec![false, true, false, false] };
    assert_eq!(shape::row_partition(&ext_static_b), Ok((2, 800 * 31, 16, Some((1, 31)))));

    let ext_sym_b = shape::Extent { dims: vec![4, 800, 31, 16], vars: vec![true, true, false, false] };
    assert_eq!(shape::row_partition(&ext_sym_b), Ok((4, 800 * 31, 16, Some((1, 31)))));

    let ext_sym_b_gap = shape::Extent { dims: vec![4, 2, 200, 16], vars: vec![true, false, true, false] };
    assert_eq!(shape::row_partition(&ext_sym_b_gap), Err(Fallback::Symbolic));

    let ext_two_non_lead = shape::Extent { dims: vec![2, 200, 64, 16], vars: vec![false, true, true, false] };
    assert_eq!(shape::row_partition(&ext_two_non_lead), Err(Fallback::Symbolic));
}

/// The flattened partition of `linear`: no bound lead dim is one batch of
/// every row; a bound dim 0 the batches, a bound sequence axis (dim 0 of a
/// rank-2 operand, or one axis after it) the rows within them, both at
/// capacity in `rows_total` and a batch's rows in `cap_per_batch`. More is
/// refused as the per-batch partition refuses it.
#[test]
fn flat_partition_flattens_the_batches_into_the_rows() {
    use crate::ops::shape::FlatAxis;

    let axis = |batch_var: bool, batch_capacity: usize, seq_axis: Option<usize>, inner: usize, cap_per_batch: usize| {
        FlatAxis { batch_var, batch_capacity, seq_axis, inner, cap_per_batch }
    };
    // Static: no partition, the lead dims the rows.
    assert_eq!(shape::flat_partition(&ext(&[4, 64, 768])), Ok((256, 768, None)));
    assert_eq!(shape::flat_partition(&ext(&[768])), Ok((1, 768, None)));
    assert_eq!(shape::flat_partition(&ext(&[2, 4, 8, 16])), Ok((64, 16, None)));
    // Rank-2 `[l, K]`: dim 0 the sequence axis under a single static batch.
    assert_eq!(
        shape::flat_partition(&ext_vars(&[64, 768], &[true, false])),
        Ok((64, 768, Some(axis(false, 1, Some(0), 1, 64))))
    );
    // `[b, L, K]`: the batches of a static L rows each.
    assert_eq!(
        shape::flat_partition(&ext_vars(&[4, 64, 768], &[true, false, false])),
        Ok((256, 768, Some(axis(true, 4, None, 1, 64))))
    );
    assert_eq!(
        shape::flat_partition(&ext_vars(&[4, 4, 16, 768], &[true, false, false, false])),
        Ok((256, 768, Some(axis(true, 4, None, 1, 64))))
    );
    // `[b, l, K]` and `[B, l, K]`: a sequence axis's rows under bound or static batches.
    assert_eq!(
        shape::flat_partition(&ext_vars(&[4, 64, 768], &[true, true, false])),
        Ok((256, 768, Some(axis(true, 4, Some(1), 1, 64))))
    );
    assert_eq!(
        shape::flat_partition(&ext_vars(&[4, 64, 768], &[false, true, false])),
        Ok((256, 768, Some(axis(false, 4, Some(1), 1, 64))))
    );
    // 4-D `[b, t, F, C]`: a sequence row spans F rows.
    let (rows, c, flat) = shape::flat_partition(&ext_vars(&[4, 800, 31, 16], &[true, true, false, false])).unwrap();
    assert_eq!((rows, c), (4 * 800 * 31, 16));
    assert_eq!(flat, Some(axis(true, 4, Some(1), 31, 800 * 31)));
    let (rows, _, flat) = shape::flat_partition(&ext_vars(&[2, 800, 31, 16], &[false, true, false, false])).unwrap();
    assert_eq!(rows, 2 * 800 * 31);
    assert_eq!(flat, Some(axis(false, 2, Some(1), 31, 800 * 31)));
    // A sequence axis past a static second dim folds that dim into the batches.
    let (rows, _, flat) = shape::flat_partition(&ext_vars(&[2, 4, 200, 16], &[false, false, true, false])).unwrap();
    assert_eq!(rows, 2 * 4 * 200);
    assert_eq!(flat, Some(axis(false, 8, Some(2), 1, 200)));

    // Refused as the per-batch partition is: a symbolic last axis, a bound
    // batch with a gap before its sequence axis, two bound sequence axes,
    // no dims, and a capacity past usize.
    assert_eq!(shape::flat_partition(&ext_vars(&[4, 64, 768], &[true, false, true])), Err(Fallback::Symbolic));
    assert_eq!(
        shape::flat_partition(&ext_vars(&[4, 2, 200, 16], &[true, false, true, false])),
        Err(Fallback::Symbolic)
    );
    assert_eq!(
        shape::flat_partition(&ext_vars(&[2, 200, 64, 16], &[false, true, true, false])),
        Err(Fallback::Symbolic)
    );
    assert_eq!(shape::flat_partition(&ext(&[])), Err(Fallback::Shape));
    let huge = shape::Extent { dims: vec![usize::MAX, usize::MAX, 16], vars: vec![false, false, false] };
    assert_eq!(shape::flat_partition(&huge), Err(Fallback::Shape));
    let huge = shape::Extent { dims: vec![1, usize::MAX, usize::MAX, 16], vars: vec![true, false, false, false] };
    assert_eq!(shape::flat_partition(&huge), Err(Fallback::Shape));

    // A row count of zero keeps the graph, as a batch count of zero did.
    assert_eq!(
        shape::linear(
            Some(&planner(sm86())),
            &[BF16, BF16],
            Some(&ext_vars(&[4, 0, 768], &[true, false, false])),
            64,
            &Epilogue::DEFAULT
        ),
        Plan::Graph(Fallback::Shape)
    );
}

/// A flattened GEMM's paired short spec is a quarter of its rows (every
/// batch's), never clamped to 128, a single static batch with neither live
/// dimension; its tune key names the partition, apart from a static shape's.
#[test]
fn a_flattened_gemm_pairs_a_quarter_of_its_rows_and_keys_its_partition() {
    use crate::ir::Var;
    use crate::kernels::gemm::Rope;
    use crate::kernels::{Batch, FlatRows, LiveRows, PerBatch};
    use crate::ops::linear::short_live_spec;

    let l = Var { name: "l".into(), min: 1, max: 96 };
    let flat = FlatRows { batch: PerBatch::Static(4), per_batch: PerBatch::Dim(l.into()), cap_per_batch: 96 };
    let rope = Rope { heads: 8, head_dim: 64, seq: 96, per_batch: true, norm: None };
    let spec = GemmSpec {
        batch: Batch::Static(1),
        live: Some(LiveRows::Flat(flat.clone())),
        epilogue: Epilogue { rope: Some(rope), ..Epilogue::DEFAULT },
        ..gemm_spec(4 * 96, 1024, 1024)
    };
    let short = short_live_spec(&spec).expect("a flattened spec pairs");
    assert_eq!((short.m, short.batch.clone()), (96, Batch::Static(1)));
    assert!(short.live.is_none());
    assert_eq!(short.epilogue.rope.unwrap().seq, 96);

    // A scaled bound batch is one static batch in the spec, so the short
    // spec's batch is a single one too; a quarter below 64 floors at 64, and
    // a capacity of 64 or less pairs nothing.
    let b = Var { name: "b".into(), min: 1, max: 4 };
    let scaled = FlatRows {
        batch: PerBatch::Dim(crate::kernels::LiveDim::scaled(b, std::num::NonZeroUsize::new(2).unwrap())),
        ..flat.clone()
    };
    let var = GemmSpec { live: Some(LiveRows::Flat(scaled)), m: 8 * 96, ..spec.clone() };
    assert_eq!(short_live_spec(&var).unwrap().batch, Batch::Static(1));
    let small = GemmSpec {
        live: Some(LiveRows::Flat(FlatRows {
            batch: PerBatch::Static(2),
            per_batch: PerBatch::Static(100),
            cap_per_batch: 100,
        })),
        m: 200,
        ..spec.clone()
    };
    assert_eq!(short_live_spec(&small).unwrap().m, 64);
    let tiny = GemmSpec {
        live: Some(LiveRows::Flat(FlatRows {
            batch: PerBatch::Static(4),
            per_batch: PerBatch::Static(16),
            cap_per_batch: 16,
        })),
        m: 64,
        ..spec.clone()
    };
    assert!(short_live_spec(&tiny).is_none());
    assert!(short_live_spec(&GemmSpec { live: None, ..spec }).is_none());

    let text = format!("{flat:?}");
    assert!(text.contains("batch: 4") && text.contains("l") && text.contains("96"), "{text}");
    let keyed =
        format!("{:?}", ("flat_v1", &Batch::Static(1), Epilogue { rope: Some(rope), ..Epilogue::DEFAULT }, &spec.live));
    assert_ne!(keyed, format!("{:?}", (&Batch::Static(1), Epilogue { rope: Some(rope), ..Epilogue::DEFAULT })));
}

/// Admission refuses live rows that do not hold together, before the
/// planner's claim: a per-batch count's capacity off `m`; a flattened
/// partition's rows other than every batch's at capacity (or past `usize`),
/// a static per-batch count off the capacity or a bound one over it, a batch
/// beside it, and a bulk fill, a bulk store or a tail split; the consistent
/// specs with the same config are admitted.
#[test]
fn a_flattened_gemm_is_admitted_only_whole() {
    use crate::ir::Var;
    use crate::kernels::gemm::{Store, TailSplit};
    use crate::kernels::{Batch, FlatRows, LiveDim, LiveRows, PerBatch};
    use crate::ops::config::{Rejected, ShapeRejected};

    let l = Var { name: "l".into(), min: 1, max: 96 };
    let flat = FlatRows { batch: PerBatch::Static(4), per_batch: PerBatch::Dim(l.clone().into()), cap_per_batch: 96 };
    let spec = GemmSpec { live: Some(LiveRows::Flat(flat.clone())), ..gemm_spec(4 * 96, 1024, 1024) };
    let p = planner(sm86());
    let ranked = p.gemm_ranked(1, 4 * 96, 1024, 1024, &Epilogue::DEFAULT);
    let cfg = ranked[0];
    assert!(spec.clone().admitted(&p, cfg).is_ok(), "the consistent spec");
    let with = |flat: FlatRows, m: usize| GemmSpec { live: Some(LiveRows::Flat(flat)), m, ..spec.clone() };
    let over = FlatRows { per_batch: PerBatch::Dim(Var { name: "l".into(), min: 1, max: 128 }.into()), ..flat.clone() };
    let refused = [
        ("rows off the capacity", with(flat.clone(), 4 * 96 + 1)),
        ("a static count off the capacity", with(FlatRows { per_batch: PerBatch::Static(64), ..flat.clone() }, 4 * 96)),
        ("a bound count over the capacity", with(over, 4 * 96)),
        (
            "a capacity past usize",
            with(FlatRows { batch: PerBatch::Static(2), cap_per_batch: usize::MAX, ..flat.clone() }, usize::MAX),
        ),
    ];
    for (what, spec) in refused {
        let got = spec.admitted(&p, cfg).map(|_| ()).unwrap_err();
        assert_eq!(got, Rejected::Shape(ShapeRejected::Live), "{what}");
    }
    let beside = [
        ("a batch", GemmSpec { batch: Batch::Static(2), ..spec.clone() }),
        (
            "a per-batch count off m",
            GemmSpec { live: Some(LiveRows::PerBatch(LiveDim::unit(l.clone()))), ..spec.clone() },
        ),
    ];
    for (what, spec) in beside {
        let got = spec.admitted(&p, cfg).map(|_| ()).unwrap_err();
        assert_eq!(got, Rejected::Shape(ShapeRejected::Live), "{what}");
    }
    // A per-batch count of `m` rows is admitted as before.
    let per_batch = GemmSpec {
        live: Some(LiveRows::PerBatch(LiveDim::unit(Var { name: "l".into(), min: 1, max: 4 * 96 }))),
        ..spec.clone()
    };
    assert!(per_batch.admitted(&p, cfg).is_ok());
    let cfgs = [
        ("a bulk fill", (crate::ir::Schedule::bulk(cfg.stages(), cfg.unroll()), cfg.store, cfg.tail)),
        ("a bulk store", (cfg.schedule, Store::Bulk, cfg.tail)),
        ("a tail split", (cfg.schedule, cfg.store, TailSplit::new(2))),
    ];
    for (what, parts) in cfgs {
        let (schedule, store, tail) = parts;
        let cfg = GemmCfg { schedule, store, tail, ..cfg };
        let got = spec.clone().admitted(&p, cfg).map(|_| ()).unwrap_err();
        assert_eq!(got, Rejected::Shape(ShapeRejected::Live), "{what}");
    }
    // A plain view's static per-batch count stays admitted.
    assert!(with(FlatRows { per_batch: PerBatch::Static(96), ..flat }, 4 * 96).admitted(&p, cfg).is_ok());
}

/// The tune key's salt ([`salt`]): a static GEMM's its batch and epilogue
/// alone, a per-batch count's tagged `live_m_q4` with the count, a flattened
/// partition's `flat_v1` with the partition, as the keys read before the
/// live rows were one field.
#[test]
fn a_gemms_tune_salt_names_its_live_rows() {
    use crate::ir::Var;
    use crate::kernels::{FlatRows, LiveDim, LiveRows, PerBatch};
    use crate::ops::linear::salt;

    let l = Var { name: "l".into(), min: 1, max: 96 };
    let epi = Epilogue { bias: true, ..Epilogue::DEFAULT };
    let text = |live: Option<LiveRows>| {
        let spec = GemmSpec { live, epilogue: epi, ..gemm_spec(96, 64, 64) };
        format!("{:?}", ("linear", salt(&spec)))
    };
    let plain = GemmSpec { epilogue: epi, ..gemm_spec(96, 64, 64) };
    assert_eq!(text(None), format!("{:?}", ("linear", (&plain.batch, &plain.epilogue))));
    let per_batch = text(Some(LiveRows::PerBatch(LiveDim::unit(l))));
    assert_eq!(
        per_batch,
        format!(
            "{:?}",
            ("linear", ("live_m_q4", &plain.batch, &epi, &LiveDim::unit(Var { name: "l".into(), min: 1, max: 96 })))
        )
    );
    let flat = FlatRows { batch: PerBatch::Static(4), per_batch: PerBatch::Static(96), cap_per_batch: 96 };
    assert_eq!(
        text(Some(LiveRows::Flat(flat.clone()))),
        format!("{:?}", ("linear", ("flat_v1", &plain.batch, &epi, &flat)))
    );
}

/// The op layer parses the leading axis as it parses a sequence axis
/// ([`shape::live_dim`], the extent's own rule): a scaled bound batch
/// (`2·b`) is the batches' count at twice the variable's capacity.
#[test]
fn a_scaled_bound_batch_is_the_batches_of_a_flattened_linear() {
    use std::num::NonZeroUsize;

    use crate::ir::Var;
    use crate::kernels::{LiveDim, PerBatch};
    use crate::ops::linear::flat_rows;
    use crate::ops::shape::{FlatAxis, extent};

    let b = Variable::new("b", 1, 4);
    let dim = 2usize * &b.as_sint();
    let ext = extent(&[dim.clone(), SInt::Const(64), SInt::Const(768)]).expect("a scaled bound batch");
    assert_eq!(ext.dims[0], 8);
    let axis = FlatAxis { batch_var: true, batch_capacity: 8, seq_axis: None, inner: 1, cap_per_batch: 64 };
    let flat = flat_rows(&[dim.clone(), SInt::Const(64), SInt::Const(768)], axis);
    assert_eq!(
        flat.batch,
        PerBatch::Dim(LiveDim::scaled(Var { name: "b".into(), min: 1, max: 4 }, NonZeroUsize::new(2).unwrap()))
    );
    assert_eq!((flat.batch.capacity(), flat.cap_per_batch), (8, 64));
    assert!(flat.unbroken(), "static rows a batch: a plain view's");
}

#[test]
fn gemm_norm_attn_lower_with_scaled_live_dims() {
    use std::num::NonZeroUsize;

    use crate::build::BF16;
    use crate::ir::{Schedule, Var};
    use crate::kernels::attention::{AttnMask, AttnSpec, attention};
    use crate::kernels::gemm::{Store, gemm};
    use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm};
    use crate::kernels::{Batch, LiveDim, LiveRows};
    use crate::lower::{Lowering, standalone};

    let planner = planner(sm86());
    let lowering = Lowering::new(&planner.device);
    let t_q = Var { name: "t_q".into(), min: 1, max: 32 };
    let live2 = LiveDim::scaled(t_q.clone(), NonZeroUsize::new(2).unwrap());
    let live4 = LiveDim::scaled(t_q, NonZeroUsize::new(4).unwrap());

    // GEMM with scale = 2 (m = 64)
    let g_spec =
        GemmSpec { batch: Batch::Static(2), live: Some(LiveRows::PerBatch(live2.clone())), ..gemm_spec(64, 128, 128) };
    let g_cfg = planner
        .gemm_ranked(2, 64, 128, 128, &g_spec.epilogue)
        .iter()
        .copied()
        .find(|c| !matches!(c.schedule, Schedule::Bulk { .. }) && c.store != Store::Bulk)
        .expect("non-bulk gemm cfg");
    let g_adm = g_spec.admitted(&planner, g_cfg).expect("admit scaled gemm");
    let g_prog = gemm::<BF16>(&g_adm);
    assert!(standalone(g_prog, &lowering).is_ok());

    // Norm with scale = 4 (rows = 128)
    let n_spec = NormSpec {
        norm: Norm::Rms,
        rows: 128,
        d: 256,
        batch: Batch::Static(2),
        live_rows: Some(live4),
        eps: 1e-5,
        residual: false,
        bias: false,
        cfg: NormCfg { br: 4 },
    };
    let n_prog = norm::<BF16>(&n_spec);
    assert!(standalone(n_prog, &lowering).is_ok());

    // Attention with scale = 2 (t = 64, tk = 64)
    let a_spec = AttnSpec {
        batch: Batch::Static(2),
        t: 64,
        tk: 64,
        live_t: Some(live2.clone()),
        live_tk: Some(live2),
        heads: 4,
        kv_heads: 4,
        d: 64,
        mask: AttnMask::default(),
        cache: None,
        packed: false,
        scale: 0.125,
    };
    let a_cfg = planner
        .attention_ranked(8, 64, 64, 64, false, false)
        .iter()
        .copied()
        .find(|c| !matches!(c.schedule, Schedule::Bulk { .. }))
        .expect("non-bulk attn cfg");
    let a_adm = a_spec.admitted(&planner, a_cfg).expect("admit scaled attn");
    let a_prog = attention::<BF16>(&a_adm);
    assert!(standalone(a_prog, &lowering).is_ok());

    // Tuning programs over `[tk, tk / 2]` when `live_t` and `live_tk` share a
    // scaled variable (e.g. GigaAM self-attention under `KeyMask::Lens`) must
    // keep matching variable bounds for both Q and K so lowering never panics.
    let timed = crate::ops::attention::programs(&a_adm, &[64, 32], &DType::BFloat16, &planner);
    assert_eq!(timed.len(), 2);
    for step in timed {
        let crate::tune::CandidateStep::Tk(prog, low) = step else { unreachable!("tk") };
        assert!(standalone(prog, &low).is_ok());
    }
}
