//! Conformer FFN forward benchmark — measures synchronized execution time of
//! the hot matmul pair that dominates the GigaAM encoder. Inputs are realized
//! and plans prepared outside timing; every replay waits for output completion.
//!
//! Mirrors the slow kernels we observed in `model/examples/gigaam_infer.rs`:
//!   - FFN expansion:   `[B*T, D] @ [D, FF]    → [B*T, FF]`     (768→3072)
//!   - silu activation
//!   - FFN contraction: `[B*T, FF] @ [FF, D]   → [B*T, D]`     (3072→768)
//!
//! Default shapes match GigaAM-V3 fp32 inference (B=5, T=550, D=768, FF=3072).
//! Override via env vars: `BT=2750 D=768 FF=3072`.
//! `FFN_CONFIGS=heuristic` selects only that configuration; the default is
//! `heuristic,beam_w4`. `FFN_MATERIALIZE_SILU=1` retains explicit graph boundaries
//! as a reference for the default composite physical sequence.
//!
//! Run with:
//!   `cargo bench -p svod-tensor --bench conformer_ffn`

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use svod_dtype::DType;
use svod_runtime::ExecutionPlan;
use svod_schedule::{HeuristicsConfig, OptStrategy, OptimizerConfig, TcOptLevel};
use svod_tensor::{PrepareConfig, Tensor};

const STRESS_REPLAYS: usize = 20;

/// Shape envelope for the FFN forward pass.
#[derive(Clone, Copy, Debug)]
struct FfnShape {
    bt: usize,
    d: usize,
    ff: usize,
}

impl FfnShape {
    /// FLOPs for two matmuls (mul+add per element). The activation is
    /// negligible vs the matmuls.
    fn flops(&self) -> u64 {
        2 * (self.bt as u64) * (self.d as u64) * (self.ff as u64) * 2
    }
}

type InputData = [Vec<f32>; 3];

fn values(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| 0.25 + 0.25 * (i as f32 * step).sin()).collect()
}

fn input_data(shape: FfnShape, first_step: f32) -> InputData {
    [
        values(shape.bt * shape.d, first_step),
        values(shape.d * shape.ff, first_step + 0.003),
        values(shape.ff * shape.d, first_step + 0.007),
    ]
}

/// Build the FFN forward graph over inputs realized before preparation.
fn build_ffn(shape: FfnShape, data: &InputData, materialize_silu: bool) -> (Tensor, Vec<Tensor>) {
    let x = Tensor::from_slice(&data[0]).try_reshape([shape.bt as isize, shape.d as isize]).expect("reshape x");
    let w1 = Tensor::from_slice(&data[1]).try_reshape([shape.d as isize, shape.ff as isize]).expect("reshape w1");
    let w2 = Tensor::from_slice(&data[2]).try_reshape([shape.ff as isize, shape.d as isize]).expect("reshape w2");
    for input in [&x, &w1, &w2] {
        input.realize().expect("realize input");
    }
    let inputs = vec![x.clone(), w1.clone(), w2.clone()];
    let h = x.matmul(&w1).expect("matmul w1");
    let h = if materialize_silu { h.contiguous() } else { h };
    let h = h.silu().expect("silu");
    let h = if materialize_silu { h.contiguous() } else { h };
    (h.matmul(&w2).expect("matmul w2"), inputs)
}

fn par_rows_f64(rows: usize, cols: usize, values: &mut [f64], body: impl Fn(usize, &mut [f64]) + Sync) {
    if rows == 0 {
        return;
    }
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(16).min(rows);
    let rows_per_worker = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        let body = &body;
        for (chunk, values) in values.chunks_mut(rows_per_worker * cols).enumerate() {
            let first_row = chunk * rows_per_worker;
            scope.spawn(move || {
                for (offset, row) in values.chunks_exact_mut(cols).enumerate() {
                    body(first_row + offset, row);
                }
            });
        }
    });
}

fn reference(shape: FfnShape, data: &InputData) -> Vec<f64> {
    let mut hidden = vec![0.0f64; shape.bt * shape.ff];
    par_rows_f64(shape.bt, shape.ff, &mut hidden, |row, hidden| {
        for reduction in 0..shape.d {
            let a = data[0][row * shape.d + reduction] as f64;
            for (col, value) in hidden.iter_mut().enumerate() {
                *value += a * data[1][reduction * shape.ff + col] as f64;
            }
        }
        for value in hidden {
            *value = *value / (1.0 + (-*value / std::f64::consts::LN_2).exp2());
        }
    });
    let mut output = vec![0.0f64; shape.bt * shape.d];
    par_rows_f64(shape.bt, shape.d, &mut output, |row, output| {
        for reduction in 0..shape.ff {
            let hidden = hidden[row * shape.ff + reduction];
            for (col, value) in output.iter_mut().enumerate() {
                *value += hidden * data[2][reduction * shape.d + col] as f64;
            }
        }
    });
    output
}

fn as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding and the returned slice borrows `values`.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

fn as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` has no padding and the returned slice borrows `values`.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

fn execute_synced(plan: &ExecutionPlan) {
    plan.execute().expect("execute should succeed");
    plan.output_buffer().expect("output buffer").synchronize().expect("synchronize");
}

fn input_indices(plan: &ExecutionPlan, inputs: &[Tensor]) -> Vec<usize> {
    inputs
        .iter()
        .map(|input| {
            let buffer_id = input.buffer().expect("realized input").id();
            plan.ast_to_buffer_map()
                .get(&input.uop().id)
                .copied()
                .or_else(|| plan.buffers().iter().position(|buffer| buffer.id() == buffer_id))
                .expect("input bound in plan")
        })
        .collect()
}

fn upload(plan: &mut ExecutionPlan, indices: &[usize], data: &InputData) {
    for (&index, values) in indices.iter().zip(data) {
        plan.buffer_at_mut(index).expect("input buffer").copyin_at(0, as_bytes(values)).expect("upload");
    }
}

fn fill_sentinel(plan: &mut ExecutionPlan, outputs: usize) {
    let bytes = vec![0xcdu8; outputs * size_of::<f32>()];
    let index = plan.output_buffer_idx().expect("output index");
    plan.buffer_at_mut(index).expect("output buffer").copyin_at(0, &bytes).expect("sentinel output");
}

fn check(plan: &ExecutionPlan, expected: &[f64], label: &str) -> Vec<f32> {
    let mut got = vec![0.0f32; expected.len()];
    plan.output_buffer().expect("output buffer").copyout_prefix(as_bytes_mut(&mut got)).expect("readback");
    assert_eq!(got.iter().filter(|value| value.to_bits() == 0xcdcd_cdcd).count(), 0, "{label}: unwritten output");
    for (index, (got, want)) in got.iter().zip(expected).enumerate() {
        let tolerance = 1e-3 * want.abs().max(1.0) + 1e-6;
        assert!((*got as f64 - *want).abs() <= tolerance, "{label}: got {got}, want {want} at {index}");
    }
    got
}

fn parse_env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn make_configs() -> Vec<(&'static str, PrepareConfig)> {
    let mut out: Vec<(&'static str, PrepareConfig)> = Vec::new();

    let heuristic: PrepareConfig = OptimizerConfig::builder()
        .strategy(OptStrategy::Heuristic)
        // TC_OPT is pinned: the heuristic default (Strict, tinygrad `helpers.py:238`)
        // is what these numbers measure, not the BEAM action space's TC_OPT=2.
        .heuristics(HeuristicsConfig::builder().tc_opt(TcOptLevel::Strict).build())
        .build()
        .into();
    out.push(("heuristic", heuristic));

    let beam: PrepareConfig = OptimizerConfig::builder().strategy(OptStrategy::Beam { width: 4 }).build().into();
    out.push(("beam_w4", beam));
    if let Ok(selected) = std::env::var("FFN_CONFIGS") {
        let selected: Vec<_> = selected.split(',').map(str::trim).collect();
        out.retain(|(label, _)| selected.contains(label));
        assert!(!out.is_empty(), "FFN_CONFIGS must select heuristic or beam_w4");
    }
    out
}

fn bench_ffn(c: &mut Criterion) {
    let shape = FfnShape { bt: parse_env("BT", 2750), d: parse_env("D", 768), ff: parse_env("FF", 3072) };
    eprintln!("\n=== Conformer FFN bench  shape: B*T={} D={} FF={} dtype=f32 ===", shape.bt, shape.d, shape.ff);
    eprintln!("Per-iter FLOPs: {:.2} G", shape.flops() as f64 / 1e9);
    let original = input_data(shape, 0.01);
    let changed = input_data(shape, 0.02);
    let original_expected = reference(shape, &original);
    let changed_expected = reference(shape, &changed);

    let mut group = c.benchmark_group("conformer_ffn");
    // Reduce sample size for beam configs that have multi-second prepare time.
    group.sample_size(20).measurement_time(Duration::from_secs(8)).warm_up_time(Duration::from_secs(2));
    group.throughput(Throughput::Elements(shape.flops()));

    for (label, config) in make_configs() {
        // Build + prepare OUTSIDE timing. Beam search compilation cost is
        // not what we want to measure (and it's non-trivial: 200s+ per kernel
        // shape with width=4 in some cases).
        let materialize_silu = std::env::var("FFN_MATERIALIZE_SILU").is_ok_and(|value| value == "1");
        let (result, inputs) = build_ffn(shape, &original, materialize_silu);
        let prepare_start = std::time::Instant::now();
        let mut plan = result.prepare_with(&config).expect("prepare should succeed");
        let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
        let indices = input_indices(&plan, &inputs);

        fill_sentinel(&mut plan, shape.bt * shape.d);
        execute_synced(&plan);
        let original_bits = check(&plan, &original_expected, "original inputs");
        upload(&mut plan, &indices, &changed);
        fill_sentinel(&mut plan, shape.bt * shape.d);
        execute_synced(&plan);
        let changed_bits = check(&plan, &changed_expected, "changed inputs");
        for iteration in 0..STRESS_REPLAYS {
            let (data, expected) =
                if iteration % 2 == 0 { (&original, &original_expected) } else { (&changed, &changed_expected) };
            upload(&mut plan, &indices, data);
            fill_sentinel(&mut plan, shape.bt * shape.d);
            execute_synced(&plan);
            let got = check(&plan, expected, "stress replay");
            let stable = if iteration % 2 == 0 { &original_bits } else { &changed_bits };
            assert!(
                got.iter().zip(stable).all(|(got, stable)| got.to_bits() == stable.to_bits()),
                "non-bit-exact stress replay"
            );
        }
        upload(&mut plan, &indices, &original);

        let physical = plan
            .prepared_kernels()
            .into_iter()
            .map(|kernel| kernel.kernel.sequence.as_ref().map_or(1, |sequence| sequence.steps.len()))
            .sum::<usize>();
        eprintln!(
            "\n--- {label} ---  prepare={prepare_ms:.1}ms  logical_kernels={} physical_children={}  validation=changed+{STRESS_REPLAYS} bit-exact stress",
            plan.kernels().count(),
            physical
        );
        for (i, prepared) in plan.prepared_kernels().into_iter().enumerate() {
            let code = &prepared.kernel.code;
            let path = if prepared.kernel.sequence.is_some() {
                "cube+vector-sequence"
            } else if code.contains("svod-ascend-plan: vector-") {
                "vector"
            } else if code.contains("svod-ascend-plan: cube-") {
                "cube"
            } else {
                "generic-scalar"
            };
            eprintln!("  k{i}: {} path={path}", prepared.kernel.entry_point);
            for line in code.lines().filter(|line| line.contains("svod-ascend-plan:")) {
                eprintln!("     {}", line.trim());
            }
        }

        group.bench_with_input(BenchmarkId::new(label, shape.bt), &shape.bt, |bencher, _| {
            bencher.iter(|| execute_synced(&plan));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_ffn);
criterion_main!(benches);

// Silence unused-import warning when `DType` isn't referenced (kept for
// downstream variants that may want fp16).
#[allow(dead_code)]
fn _dtype_marker() -> DType {
    DType::Float32
}
