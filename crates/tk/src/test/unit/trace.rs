use proptest::prelude::*;
use svod_dtype::AmdArch;

use super::targets::{amd, each, hopper, inputs, lowered, on_device};
use crate::atoms::{Fill, sm86};
use crate::interp;
use crate::lower::Error;
use crate::sweep::{families, group_families};
use crate::trace::{BARE, COUNT, EVERY, Report, rows, tally, traced};

/// `words` of one launch, tallied.
fn tallied(words: &[i64]) -> Vec<(f64, f64)> {
    let mut sums = vec![(0.0, 0.0); words.len()];
    tally(&mut sums, words);
    sums
}

/// The words of a trace of `cycles[line][warp]` (the tail first, the bare
/// stamps last) at `hits` stamps a word, over `blocks` blocks of `ns` each.
fn words(cycles: &[Vec<i64>], hits: i64, blocks: i64, ns: i64) -> Vec<i64> {
    let (bare, body) = cycles.split_last().unwrap();
    let word = |c: &i64, hits: i64| c * blocks + COUNT * hits * blocks;
    let row = |row: &Vec<i64>, hits: i64| row.iter().map(|c| word(c, hits)).collect::<Vec<_>>();
    let head = row(&body[0], 1);
    let timed = vec![ns * blocks + COUNT * blocks; bare.len()];
    [head, body[1..].iter().flat_map(|r| row(r, hits)).collect(), timed, row(bare, BARE as i64)].concat()
}

/// A block of two warps: its nanoseconds split as its cycles are, a stamp's
/// cost taken from the bare stamps and off every row.
#[test]
fn a_report_splits_the_block_as_the_cycles_and_nets_the_stamps() {
    // 1000 cycles a warp over 500 ns: half a nanosecond a cycle.
    let cycles = [vec![40, 40], vec![300, 100], vec![500, 700], vec![160, 160]];
    let report = Report::decode("load\n  … mma [steady]\n", 2, &tallied(&words(&cycles, 4, 3, 500))).unwrap();
    assert_eq!((report.blocks, report.block_ns, report.tail_ns, report.stamp_ns), (3, 500.0, 20.0, 20.0));
    let [load, mma] = &report.rows[..] else { panic!("two rows: {report:?}") };
    assert_eq!((load.ns, load.least, load.most, load.hits), (100.0, 50.0, 150.0, 4.0));
    assert_eq!(
        (mma.ns, mma.text.as_str(), report.net(mma), report.net(load)),
        (300.0, "  … mma [steady]", 220.0, 20.0)
    );
    assert_eq!(
        Report::decode("load\n  … mma [steady]\n", 2, &tallied(&vec![0; rows(2) * 2])),
        None,
        "no block sampled"
    );
}

/// Launches tallied apart hold what no one word could: past 2^23 stamps and
/// 2^40 cycles a statement and warp.
#[test]
fn launches_tally_past_a_words_reach() {
    let cycles = [vec![40, 40], vec![300, 100], vec![COUNT - 1, COUNT - 1], vec![160, 160]];
    let launch = words(&cycles, 1 << 22, 1, 500);
    let mut sums = vec![(0.0, 0.0); launch.len()];
    for _ in 0..4 {
        tally(&mut sums, &launch);
    }
    let mma = &sums[2 * 2..][..2];
    assert!(mma.iter().all(|&(c, h)| c == 4.0 * (COUNT - 1) as f64 && h == (1u64 << 24) as f64), "{mma:?}");
    let report = Report::decode("load\n  … mma [steady]\n", 2, &sums).unwrap();
    assert_eq!((report.blocks, report.rows[1].hits), (4, (1u64 << 22) as f64));
}

/// A word past 2^63 in one launch is refused, never read as a negative time.
#[test]
#[should_panic(expected = "a trace word past 2^63")]
fn a_word_past_its_reach_in_one_launch_is_refused() {
    tally(&mut [(0.0, 0.0)], &[i64::MIN + 1]);
}

/// Stamps with no cycles between them: a counter that never moved, refused
/// where the block's nanoseconds alone would scale the rows.
#[test]
#[should_panic(expected = "sampled blocks and no cycles")]
fn stamps_without_cycles_are_refused() {
    // Three stamps a block in the tail, the bare row and the nanoseconds; no counter but the timer moved.
    let mut sums = vec![(0.0, 0.0); rows(2) * 2];
    for (row, time) in [(0, 0.0), (3, 500.0), (4, 0.0)] {
        sums[row * 2] = (time, 3.0);
    }
    Report::decode("load\n  … mma [steady]\n", 2, &sums);
}

proptest! {
    /// A printed report reads back to the digits it prints, and against
    /// itself every statement stands still, the `n`th of a text beside the
    /// `n`th.
    #[test]
    fn a_printed_report_reads_back(
        cycles in prop::collection::vec(prop::collection::vec(1i64..1_000_000, 3), 3..9),
        (hits, blocks) in (1i64..64, 1i64..500),
    ) {
        let lines = cycles.len() - 2;
        let listing: String = (0..lines).map(|i| format!("{}copy {} [steady]\n", "  ".repeat(i % 3), i % 2)).collect();
        let report = Report::decode(&listing, 3, &tallied(&words(&cycles, hits, blocks, 1 << 20))).unwrap();
        let read = Report::parse(&report.to_string()).unwrap();
        prop_assert_eq!((read.blocks, read.rows.len()), (report.blocks, report.rows.len()));
        prop_assert!((read.block_ns - report.block_ns).abs() <= 0.5 && (read.stamp_ns - report.stamp_ns).abs() <= 0.05);
        for (read, row) in read.rows.iter().zip(&report.rows) {
            let near = |a: f64, b: f64, by: f64| (a - b).abs() <= by;
            prop_assert_eq!(&read.text, &row.text);
            prop_assert!(near(read.ns, row.ns, 0.5) && near(read.least, row.least, 0.5) && near(read.most, row.most, 0.5));
            prop_assert!(near(read.hits, row.hits, 0.05));
        }
        let same = report.compare(&report);
        prop_assert_eq!(same.lines().count(), lines + 1);
        prop_assert!(same.lines().skip(1).all(|l| l.split('|').nth(3).unwrap().trim() == "+0"), "{}", same);
    }
}

/// Every NVIDIA family lowers traced, a stamp to each copy, sync and waiting
/// product and none without the flag; AMD has its thread trace.
#[test]
fn every_nvidia_family_lowers_traced() {
    let group = group_families(&hopper());
    each(families(&sm86()).into_iter().chain(families(&hopper())).chain(group).collect(), |name, prog, lowering| {
        let bare = lowered(prog.clone(), &lowering).unwrap();
        let ir = |l: &crate::lower::Lowered| l.text(&lowering.device.target).unwrap();
        let bare_ir = ir(&bare);
        assert!(!bare_ir.contains("clock64"), "{name}");
        let t = traced(prog, &lowering).unwrap();
        assert_eq!(t.listing.lines().count(), bare.tile.walk().count(), "{name}");
        let stamped = ir(&lowered(t.prog, &t.lowering).unwrap());
        // The gate is `(ctaid.x + ctaid.y + ctaid.z) % EVERY == 0` and lane 0, hoisted once.
        let extra = |needle: &str| stamped.matches(needle).count() as i64 - bare_ir.matches(needle).count() as i64;
        assert_eq!(extra("srem i32 "), 1, "{name}: the sample's remainder");
        // The lane compare is one the kernel may already list (`Sync::SlotLeave` elects lane 0).
        assert!((1..=2).contains(&extra("icmp eq i32 ")), "{name}: remainder == 0, and lane == 0 unless shared");
        assert_eq!(extra("and i1 "), 1, "{name}: lane 0 and sampled");
        assert!(
            stamped.lines().any(|l| l.contains("= srem i32 ") && l.trim_end().ends_with(&format!(", {EVERY}"))),
            "{name}: sampled every {EVERY}th block"
        );
        let own = t.listing.lines().filter(|l| !l.trim_start().starts_with('…')).count();
        // Open, close and the bare stamps beside the statements'.
        let reads = stamped.matches("call i64 @llvm.nvvm.read.ptx.sreg.clock64()").count();
        assert!(reads >= own.min(1) + 2 + BARE, "{name}: {reads} stamps over {own} statements");
    });
    let target = amd(AmdArch::Gfx1201, 64);
    let (_, prog, lowering) = families(&target).swap_remove(0);
    let mut t = traced(prog, &lowering).unwrap();
    t.lowering.device.target.fill = Fill::Staged;
    assert!(matches!(lowered(t.prog, &t.lowering), Err(Error::Unsupported { .. })));
}

/// On the device a traced family computes what the interpreter does, and
/// its trace accounts for the block: every sampled warp counted the same
/// blocks, the rows less their stamps within the block's time.
#[test]
fn traced_families_match_the_interpreter_and_account_for_their_blocks() {
    let Some(target) = super::device_target() else { return };
    if !matches!(target.arch, crate::atoms::TargetArch::Gpu(svod_dtype::GpuArch::Cuda(_))) {
        return eprintln!("skipped: the cycle trace is NVIDIA's");
    }
    let group = if target.group_mma.is_empty() { vec![] } else { group_families(&target) };
    for (name, prog, lowering) in families(&target).into_iter().chain(group) {
        let t = traced(prog.clone(), &lowering).unwrap();
        let mut params = inputs(&name, &prog);
        params.push(vec![0.0; t.prog.params.last().unwrap().elems]);
        let vars: Vec<(&str, i64)> = prog.vars.iter().map(|v| (v.name.as_str(), v.max)).collect();
        let want = interp::run(&prog, params[..params.len() - 1].to_vec(), &vars).unwrap();
        let mut got = on_device(t.prog.clone(), &t.lowering, &params);
        let words: Vec<i64> = got.pop().flatten().expect("the trace").iter().map(|&w| w as i64).collect();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let Some(g) = g else { continue };
            let close =
                |(g, w): (&f64, &f64)| g == w || g.is_nan() && w.is_nan() || (g - w).abs() <= 2e-2 * w.abs().max(1.0);
            assert!(g.iter().zip(w).all(close), "{name}: output {i} differs traced");
        }
        let warps = t.prog.warps as usize;
        assert!(words[..warps].iter().all(|w| w / COUNT == words[0] / COUNT), "{name}: warps sampled apart");
        // Block (0, 0, 0) is sampled in every grid: no stamp after a launch is a tracer that never ran.
        let report = Report::decode(&t.listing, warps, &tallied(&words))
            .unwrap_or_else(|| panic!("{name}: a launched trace holds no stamp"));
        let net: f64 = report.rows.iter().map(|r| report.net(r)).sum();
        assert!(net > 0.0 && net <= report.block_ns, "{name}: rows {net} ns of a {} ns block", report.block_ns);
    }
}
