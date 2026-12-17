//! Ascend 910B prepared-plan benchmarks for f32 elementwise regions and matmul.
//!
//! `SVOD_ASCEND_VECTOR=0` selects the scalar addition baseline.
//! `SVOD_ASCEND_CUBE=1` opts eligible static f32 GEMMs into the AIC Cube
//! planner; the default is the generic matmul baseline. Production validation
//! also requires the matching `SVOD_ASCEND_DRIVER_VERSION` snapshot. Each case's
//! header prints the plan identity embedded in the generated source.
//!
//! Measure the two modes in identical fresh processes (same shapes, filter
//! and object-cache state) and read absolute values: Criterion's change lines
//! compare only whatever previous run shares the benchmark id, so a vector run
//! after a scalar run reports the vector/scalar delta and vice versa.
//!
//! Groups `ascend_{add,sum,matmul}`, one benchmark per shape, all ended by a
//! stream sync so they time device completion:
//! - `execute`: prepared-plan replay with unchanged inputs.
//! - `replay_changed_inputs`: uploads new values into every input buffer
//!   (`Buffer::copyin_at`, staged H2D), then executes.
//! - `end_to_end_readback`: executes and reads the output back
//!   (`Buffer::copyout_prefix` synchronizes before reading).
//! - `h2d_upload` / `d2h_readback`: the copies alone, to subtract from the
//!   composites above.
//!
//! Group `ascend_{op}_dispatch`, benchmark `enqueue_only`: `plan.execute()`
//! with no sync. It measures host submission, not completed work, so it
//! reports time only (no throughput); it converges to device time once the
//! stream queue is full and is a lower bound on dispatch overhead.
//!
//! Groups `ascend_{op}_prepare`, benchmark `cached`: building a plan from the
//! schedule and kernel caches, including buffer allocation and release.
//!
//! One-time work is printed per case, not sampled: the first prepare (a kernel
//! compile unless the on-disk object cache is warm; `SVOD_OBJECT_CACHE=0`
//! forces it; the first case's also opens the device) and the first execute
//! (lazy context mint). Every case is checked once against a host f64
//! reference, again after the changed-input replay.
//!
//! Throughput counts completed work per iteration, in decimal units: `execute`
//! and `end_to_end_readback` report GM bytes moved by the computation (three
//! f32 tensors for add, one for sum; the readback bytes are `d2h_readback`'s),
//! `h2d_upload` the input bytes, `d2h_readback` the output bytes, and matmul
//! FLOP/s as `Gelem/s` (GFLOP/s) for 2*M*N*K.
//!
//! Run with `SVOD_DEVICE=ASCEND:0 cargo bench -p svod-tensor --bench ascend`.
//! On any other device the bench is skipped without failing. Element counts and
//! matmul sizes come from `ASCEND_BENCH_ADD`, `ASCEND_BENCH_SUM` and
//! `ASCEND_BENCH_MATMUL`; `ASCEND_BENCH_CHAIN` and `ASCEND_BENCH_SILU` select
//! element counts, and `ASCEND_BENCH_MATMUL_EPILOGUE` selects the bias/SiLU
//! shapes. Lists are comma-separated (`N` or `MxNxK`); `NAME=` drops an
//! operation, since every case is prepared and validated regardless of filter.
//! Chain and matmul-epilogue pairs run in one process. `contiguous()` creates
//! the explicit kernel boundary without realizing an intermediate on the hot
//! path. Read their absolute results rather than Criterion change lines.
//! The single-block scalar kernels make the large shapes slow, so filter
//! (`-- 'ascend_add/execute'`) as needed; every timed variant runs at least
//! `SAMPLES` iterations.

use std::sync::Arc;
use std::time::{Duration, Instant};

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use svod_dtype::DeviceSpec;
use svod_runtime::ExecutionPlan;
use svod_tensor::{PrepareConfig, Tensor, error::Result};

const SAMPLES: usize = 10;
const F32_BYTES: u64 = size_of::<f32>() as u64;

type Reference = Arc<dyn Fn(&[Vec<f32>]) -> Vec<f64> + Send + Sync>;
type ErrorScale = Arc<dyn Fn(&[Vec<f32>]) -> f64 + Send + Sync>;

/// One benchmark case: realized device inputs, how to build the lazy output,
/// and what a single iteration moves.
struct Case {
    op: &'static str,
    label: String,
    data: Vec<Vec<f32>>,
    inputs: Vec<Tensor>,
    output_numel: usize,
    gm_bytes: u64,
    flops: u64,
    build: fn(&[Tensor]) -> Result<Tensor>,
    expected: Reference,
    /// Magnitude the f32 accumulation error of one output scales with.
    scale: ErrorScale,
    cube_eligible: bool,
}

impl Case {
    /// Realize the inputs so neither their compile nor their upload is part of
    /// prepare; the plan binds their storage, as it does for JIT inputs.
    fn realized(self) -> Self {
        for input in &self.inputs {
            input.realize().expect("realize input");
        }
        self
    }

    /// A fresh lazy output over the realized inputs.
    fn output(&self) -> Tensor {
        (self.build)(&self.inputs).expect("build output")
    }

    /// Buffer index of every input inside `plan`, resolved the way JIT wrappers do.
    fn input_indices(&self, plan: &ExecutionPlan) -> Vec<usize> {
        self.inputs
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

    /// Read the plan's output back and compare it with the reference for `data`.
    fn check(&self, plan: &ExecutionPlan, data: &[Vec<f32>]) {
        let mut got = vec![0.0f32; self.output_numel];
        plan.output_buffer().expect("output buffer").copyout_prefix(as_bytes_mut(&mut got)).expect("readback");
        let sentinels = got.iter().filter(|value| value.to_bits() == 0xcdcd_cdcd).count();
        assert_eq!(sentinels, 0, "ascend {} {}: output contains unwritten sentinel elements", self.op, self.label);
        let expected = (self.expected)(data);
        let tolerance = 1e-3 * (self.scale)(data) + 1e-6;
        for (index, (got, want)) in got.iter().zip(&expected).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "ascend {} {}: got {got}, want NaN at {index}", self.op, self.label);
            } else if want.is_infinite() {
                assert!(*got as f64 == *want, "ascend {} {}: got {got}, want {want} at {index}", self.op, self.label);
            } else if *want == 0.0 {
                assert_eq!(
                    got.to_bits(),
                    (*want as f32).to_bits(),
                    "ascend {} {}: signed zero mismatch at {index}",
                    self.op,
                    self.label
                );
            } else {
                assert!(
                    (*got as f64 - want).abs() <= tolerance,
                    "ascend {} {}: got {got}, want {want} at {index}",
                    self.op,
                    self.label
                );
            }
        }
        assert_eq!(got.len(), expected.len(), "ascend {} {}: output element count", self.op, self.label);
    }
}

/// Positive values in `[0, 0.5]`: a wrong or partial computation then lands
/// far outside the tolerance instead of cancelling.
fn values(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| 0.25 + 0.25 * (i as f32 * step).sin()).collect()
}

fn unit(_: &[Vec<f32>]) -> f64 {
    1.0
}

fn abs_sum(data: &[Vec<f32>]) -> f64 {
    data[0].iter().map(|x| x.abs() as f64).sum()
}

fn element_label(n: usize) -> String {
    if n.is_power_of_two() && n >= 1 << 10 {
        let k = (n.trailing_zeros() / 10) as usize;
        return format!("{}{}", n >> (10 * k), ["Ki", "Mi", "Gi"][k - 1]);
    }
    n.to_string()
}

fn as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding and the returned slice borrows `values`.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * F32_BYTES as usize) }
}

fn as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` has no padding and the returned slice borrows `values`.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * F32_BYTES as usize) }
}

/// Parse `NAME=v1,v2,...` (`NAME=` for none), falling back to `default`.
fn sizes(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(list) => {
            list.split(',').filter(|n| !n.trim().is_empty()).map(|n| n.trim().parse().expect("a size")).collect()
        }
        Err(_) => default.to_vec(),
    }
}

fn matmul_sizes(name: &str, default: &[[usize; 3]]) -> Vec<[usize; 3]> {
    let Ok(list) = std::env::var(name) else { return default.to_vec() };
    list.split(',')
        .filter(|shape| !shape.trim().is_empty())
        .map(|shape| {
            let shape = shape.trim();
            let dims = shape
                .split(['x', 'X', '*'])
                .map(|dim| dim.parse::<usize>().expect("matmul dimension"))
                .collect::<Vec<_>>();
            match dims.as_slice() {
                [n] => [*n, *n, *n],
                [m, n, k] => [*m, *n, *k],
                _ => panic!("matmul shape must be N or MxNxK, got {shape}"),
            }
        })
        .collect()
}

fn add_case(n: usize) -> Case {
    let data = vec![values(n, 0.01), values(n, 0.013)];
    let inputs: Vec<Tensor> = data.iter().map(Tensor::from_slice).collect();
    Case {
        op: "add",
        label: element_label(n),
        data,
        inputs,
        output_numel: n,
        gm_bytes: 3 * n as u64 * F32_BYTES,
        flops: 0,
        build: |inputs| &inputs[0] + &inputs[1],
        expected: Arc::new(|data| data[0].iter().zip(&data[1]).map(|(a, b)| *a as f64 + *b as f64).collect()),
        scale: Arc::new(unit),
        cube_eligible: false,
    }
    .realized()
}

fn sum_case(n: usize) -> Case {
    let data = vec![values(n, 0.01)];
    let inputs: Vec<Tensor> = data.iter().map(Tensor::from_slice).collect();
    Case {
        op: "sum",
        label: element_label(n),
        data,
        inputs,
        output_numel: 1,
        gm_bytes: n as u64 * F32_BYTES,
        flops: 0,
        build: |inputs| inputs[0].sum(()),
        expected: Arc::new(|data| vec![data[0].iter().map(|x| *x as f64).sum()]),
        scale: Arc::new(abs_sum),
        cube_eligible: false,
    }
    .realized()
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

fn matmul_reference(data: &[Vec<f32>], m: usize, n: usize, k: usize) -> Vec<f64> {
    let (a, b) = (&data[0], &data[1]);
    let mut output = vec![0.0f64; m * n];
    par_rows_f64(m, n, &mut output, |row, output| {
        for reduction in 0..k {
            let a = a[row * k + reduction] as f64;
            for (col, value) in output.iter_mut().enumerate() {
                *value += a * b[reduction * n + col] as f64;
            }
        }
    });
    output
}

fn matmul_case([m, n, k]: [usize; 3]) -> Case {
    let data = vec![values(m * k, 0.01), values(k * n, 0.013)];
    let inputs: Vec<Tensor> = data
        .iter()
        .zip([(m, k), (k, n)])
        .map(|(values, (rows, cols))| {
            Tensor::from_slice(values).try_reshape([rows as isize, cols as isize]).expect("reshape")
        })
        .collect();
    let reference = move |data: &[Vec<f32>]| matmul_reference(data, m, n, k);
    Case {
        op: "matmul",
        label: format!("{m}x{n}x{k}"),
        data,
        inputs,
        output_numel: m * n,
        gm_bytes: (m * k + k * n + m * n) as u64 * F32_BYTES,
        flops: 2 * m as u64 * n as u64 * k as u64,
        build: |inputs| inputs[0].matmul(&inputs[1]),
        expected: Arc::new(reference),
        scale: Arc::new(move |_| k as f64 * 0.25),
        cube_eligible: cube_shape_eligible(m, n, k),
    }
    .realized()
}

fn chain_fused(inputs: &[Tensor]) -> Result<Tensor> {
    (&inputs[0] + &inputs[1])?.try_mul(&inputs[2])
}

fn chain_unfused(inputs: &[Tensor]) -> Result<Tensor> {
    (&inputs[0] + &inputs[1])?.contiguous().try_mul(&inputs[2])
}

fn chain_case(n: usize, unfused: bool) -> Case {
    let data = vec![values(n, 0.01), values(n, 0.013), values(n, 0.017)];
    let inputs: Vec<Tensor> = data.iter().map(Tensor::from_slice).collect();
    Case {
        op: "chain",
        label: format!("{}/{}", if unfused { "unfused" } else { "fused" }, element_label(n)),
        data,
        inputs,
        output_numel: n,
        gm_bytes: if unfused { 6 } else { 4 } * n as u64 * F32_BYTES,
        flops: 0,
        build: if unfused { chain_unfused } else { chain_fused },
        expected: Arc::new(|data| {
            data[0].iter().zip(&data[1]).zip(&data[2]).map(|((a, b), c)| (*a as f64 + *b as f64) * *c as f64).collect()
        }),
        scale: Arc::new(unit),
        cube_eligible: false,
    }
    .realized()
}

fn silu_value(x: f64) -> f64 {
    x / (1.0 + (-x / std::f64::consts::LN_2).exp2())
}

fn signed_values(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| 0.5 * (i as f32 * step).sin()).collect()
}

fn silu_values(n: usize, step: f32) -> Vec<f32> {
    const SPECIAL: [f32; 25] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        10.0,
        -10.0,
        80.0,
        -80.0,
        88.0,
        -88.0,
        100.0,
        -100.0,
        1000.0,
        -1000.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-40,
        -1e-40,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    (0..n)
        .map(|i| {
            if i < SPECIAL.len() {
                SPECIAL[i]
            } else {
                let magnitude = 10f32.powf((i % 9) as f32 - 4.0);
                (i as f32 * step).sin() * magnitude
            }
        })
        .collect()
}

fn silu_case(n: usize) -> Case {
    let data = vec![silu_values(n, 0.01)];
    let inputs: Vec<Tensor> = data.iter().map(Tensor::from_slice).collect();
    Case {
        op: "silu",
        label: element_label(n),
        data,
        inputs,
        output_numel: n,
        gm_bytes: 2 * n as u64 * F32_BYTES,
        flops: 0,
        build: |inputs| inputs[0].silu(),
        expected: Arc::new(|data| data[0].iter().map(|x| silu_value(*x as f64)).collect()),
        scale: Arc::new(unit),
        cube_eligible: false,
    }
    .realized()
}

fn matmul_bias_fused(inputs: &[Tensor]) -> Result<Tensor> {
    inputs[0].matmul(&inputs[1])? + &inputs[2]
}

fn matmul_bias_sequence(inputs: &[Tensor]) -> Result<Tensor> {
    inputs[0].matmul(&inputs[1])?.contiguous() + &inputs[2]
}

fn matmul_silu_fused(inputs: &[Tensor]) -> Result<Tensor> {
    inputs[0].matmul(&inputs[1])?.silu()
}

fn matmul_silu_sequence(inputs: &[Tensor]) -> Result<Tensor> {
    inputs[0].matmul(&inputs[1])?.contiguous().silu()
}

fn matmul_epilogue_case([m, n, k]: [usize; 3], silu: bool, sequence: bool) -> Case {
    let make_values = if silu { signed_values } else { values };
    let mut data = vec![make_values(m * k, 0.01), make_values(k * n, 0.013)];
    if !silu {
        data.push(values(m * n, 0.017));
    }
    let inputs: Vec<Tensor> = data
        .iter()
        .zip([(m, k), (k, n), (m, n)])
        .map(|(values, (rows, cols))| {
            Tensor::from_slice(values).try_reshape([rows as isize, cols as isize]).expect("reshape")
        })
        .collect();
    let reference = move |data: &[Vec<f32>]| {
        let mut output = matmul_reference(data, m, n, k);
        if silu {
            output.iter_mut().for_each(|value| *value = silu_value(*value));
        } else {
            output.iter_mut().zip(&data[2]).for_each(|(value, bias)| *value += *bias as f64);
        }
        output
    };
    let build = match (silu, sequence) {
        (false, false) => matmul_bias_fused,
        (false, true) => matmul_bias_sequence,
        (true, false) => matmul_silu_fused,
        (true, true) => matmul_silu_sequence,
    };
    let epilogue_elements = match (silu, sequence) {
        (false, false) => 2,
        (false, true) => 4,
        (true, false) => 1,
        (true, true) => 3,
    };
    Case {
        op: if silu { "matmul_silu" } else { "matmul_bias" },
        label: format!("{}/{}x{}x{}", if sequence { "sequence" } else { "fused" }, m, n, k),
        data,
        inputs,
        output_numel: m * n,
        gm_bytes: (m * k + k * n + epilogue_elements * m * n) as u64 * F32_BYTES,
        flops: 2 * m as u64 * n as u64 * k as u64,
        build,
        expected: Arc::new(reference),
        scale: Arc::new(move |_| k as f64 * 0.25 + 1.0),
        cube_eligible: (sequence || silu) && cube_shape_eligible(m, n, k),
    }
    .realized()
}

fn upload(plan: &mut ExecutionPlan, indices: &[usize], data: &[Vec<f32>]) {
    for (&index, values) in indices.iter().zip(data) {
        plan.buffer_at_mut(index).expect("input buffer").copyin_at(0, as_bytes(values)).expect("upload");
    }
}

fn execute_synced(plan: &ExecutionPlan) {
    plan.execute().expect("execute");
    plan.output_buffer().expect("output buffer").synchronize().expect("synchronize");
}

fn readback(plan: &ExecutionPlan, dst: &mut [f32]) {
    plan.output_buffer().expect("output buffer").copyout_prefix(as_bytes_mut(dst)).expect("readback");
}

/// A case whose plan is prepared and validated, ready to be timed. All cases
/// of an operation are prepared up front so the timed groups can run one after
/// another; each plan keeps its device buffers alive until the operation ends.
struct Prepared<'a> {
    case: &'a Case,
    plan: ExecutionPlan,
    indices: Vec<usize>,
    changed: Vec<Vec<f32>>,
    readback_dst: Vec<f32>,
    kernel_throughput: Throughput,
    input_bytes: u64,
    output_bytes: u64,
}

/// The effective f32 addition kernel: `SVOD_ASCEND_VECTOR=0` (or `false`)
/// keeps the one-block scalar kernel, anything else takes the vector path.
fn vector_mode() -> String {
    let setting = std::env::var("SVOD_ASCEND_VECTOR").unwrap_or_default();
    let disabled = {
        let value = setting.trim();
        !value.is_empty() && (value == "0" || value.eq_ignore_ascii_case("false"))
    };
    let path = if disabled { "scalar one-block baseline" } else { "vector physical-plan path" };
    format!("SVOD_ASCEND_VECTOR={setting:?} -> {path}")
}

fn fill_sentinel(plan: &mut ExecutionPlan, output_numel: usize) {
    let index = plan.output_buffer_idx().expect("output index");
    let bytes = vec![0xcdu8; output_numel * F32_BYTES as usize];
    plan.buffer_at_mut(index).expect("output buffer").copyin_at(0, &bytes).expect("sentinel output");
}

fn cube_enabled() -> bool {
    std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("true")
    })
}

fn cube_tile() -> Option<svod_codegen::ascend::cube::CubeTile> {
    std::env::var("SVOD_ASCEND_CUBE_TILE")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| value.trim().parse().expect("valid SVOD_ASCEND_CUBE_TILE"))
}

fn cube_shape_eligible(m: usize, n: usize, k: usize) -> bool {
    let Some(tile) = cube_tile() else {
        return m > 0 && n > 0 && k > 0;
    };
    m > 0
        && n > 0
        && k > 0
        && (tile.k <= 8 || n % tile.n as usize == 0 && k > 1 && k % tile.k as usize == 0)
        && !(tile.k > 8 && m % tile.m as usize == 1)
}

/// Prepare the plan, validate both replays, and print the one-time costs.
fn prepare<'a>(case: &'a Case, config: &PrepareConfig) -> Prepared<'a> {
    let started = Instant::now();
    let mut plan = case.output().prepare_with(config).expect("prepare");
    let first_prepare = started.elapsed();
    let indices = case.input_indices(&plan);

    fill_sentinel(&mut plan, case.output_numel);
    let started = Instant::now();
    execute_synced(&plan);
    let first_execute = started.elapsed();
    case.check(&plan, &case.data);
    let mut original_bits = vec![0.0f32; case.output_numel];
    readback(&plan, &mut original_bits);

    let changed: Vec<Vec<f32>> =
        case.data.iter().enumerate().map(|(i, data)| values(data.len(), 0.02 + i as f32 * 0.001)).collect();
    upload(&mut plan, &indices, &changed);
    fill_sentinel(&mut plan, case.output_numel);
    execute_synced(&plan);
    case.check(&plan, &changed);
    let mut changed_bits = vec![0.0f32; case.output_numel];
    readback(&plan, &mut changed_bits);

    if case.cube_eligible {
        let used_cube = plan.kernels().any(|kernel| kernel.code.contains("__cube__"));
        assert_eq!(used_cube, cube_enabled(), "ascend matmul {}: unexpected physical path", case.label);
    }
    let physical = plan.kernels().any(|kernel| kernel.code.contains("svod-ascend-plan:"));
    if physical {
        for iteration in 0..20 {
            let data = if iteration % 2 == 0 { &case.data } else { &changed };
            upload(&mut plan, &indices, data);
            fill_sentinel(&mut plan, case.output_numel);
            execute_synced(&plan);
            case.check(&plan, data);
            let mut got = vec![0.0f32; case.output_numel];
            readback(&plan, &mut got);
            let stable = if iteration % 2 == 0 { &original_bits } else { &changed_bits };
            assert!(
                got.iter().zip(stable).all(|(got, stable)| got.to_bits() == stable.to_bits()),
                "non-bit-exact stress replay"
            );
        }
    }
    upload(&mut plan, &indices, &case.data);

    let physical_children =
        plan.kernels().map(|kernel| kernel.sequence.as_ref().map_or(1, |sequence| sequence.steps.len())).sum::<usize>();
    if case.op == "matmul_silu" && case.label.starts_with("fused/") && case.cube_eligible {
        assert_eq!(plan.kernels().count(), 1, "fused matmul->SiLU must remain one logical kernel");
        assert_eq!(physical_children, 2, "fused matmul->SiLU must contain Cube and Vector children");
        for sequence in plan.kernels().filter_map(|kernel| kernel.sequence.as_ref()) {
            assert_eq!(sequence.temporaries.len(), 1);
            assert_eq!(sequence.temporaries[0].elements, case.output_numel, "composite temporary must be exactly M*N");
        }
    }
    let temporary_traffic = plan
        .kernels()
        .filter_map(|kernel| kernel.sequence.as_ref())
        .flat_map(|sequence| {
            sequence.steps.iter().flat_map(|step| step.buffers.iter()).map(|binding| match binding {
                svod_ir::PhysicalBufferBinding::Temporary { index, .. } => {
                    sequence.temporaries[*index].elements * sequence.temporaries[*index].dtype.bytes()
                }
                svod_ir::PhysicalBufferBinding::External(_) => 0,
            })
        })
        .sum::<usize>() as u64;
    let gm_bytes = case.gm_bytes + temporary_traffic;
    eprintln!(
        "\n--- ascend_{}/{}: logical_kernels={}, physical_children={}, {} bytes/iter, {} FLOP/iter, first_prepare={:.1}ms, first_execute={:.3}ms",
        case.op,
        case.label,
        plan.kernels().count(),
        physical_children,
        gm_bytes,
        case.flops,
        first_prepare.as_secs_f64() * 1e3,
        first_execute.as_secs_f64() * 1e3
    );
    for (i, kernel) in plan.kernels().enumerate() {
        let path = if kernel.sequence.is_some() {
            "cube+vector-sequence"
        } else if kernel.code.contains("svod-ascend-plan: vector-") {
            "vector"
        } else if kernel.code.contains("svod-ascend-plan: cube-") {
            "cube"
        } else {
            "generic-scalar"
        };
        eprintln!("  k{i}: {} path={path}", kernel.entry_point);
        for line in kernel.code.lines().filter(|line| line.contains("svod-ascend-plan:")) {
            eprintln!("     {}", line.trim());
        }
    }

    Prepared {
        case,
        plan,
        indices,
        changed,
        readback_dst: vec![0.0f32; case.output_numel],
        kernel_throughput: if case.flops > 0 {
            Throughput::Elements(case.flops)
        } else {
            Throughput::BytesDecimal(gm_bytes)
        },
        input_bytes: case.data.iter().map(|values| values.len() as u64 * F32_BYTES).sum(),
        output_bytes: case.output_numel as u64 * F32_BYTES,
    }
}

fn bench_case(group: &mut BenchmarkGroup<'_, WallTime>, prepared: &mut Prepared<'_>) {
    let Prepared { case, plan, indices, changed, readback_dst, kernel_throughput, input_bytes, output_bytes } =
        prepared;
    let label = case.label.as_str();

    group.throughput(kernel_throughput.clone());
    group.bench_with_input(BenchmarkId::new("execute", label), &*plan, |bencher, plan| {
        bencher.iter(|| execute_synced(plan));
    });
    group.bench_with_input(
        BenchmarkId::new("replay_changed_inputs", label),
        &(indices.as_slice(), changed.as_slice()),
        |bencher, (indices, changed)| {
            bencher.iter(|| {
                upload(plan, indices, changed);
                execute_synced(plan);
            });
        },
    );
    group.bench_function(BenchmarkId::new("end_to_end_readback", label), |bencher| {
        bencher.iter(|| {
            plan.execute().expect("execute");
            readback(plan, readback_dst);
        });
    });
    group.throughput(Throughput::BytesDecimal(*input_bytes));
    group.bench_with_input(
        BenchmarkId::new("h2d_upload", label),
        &(indices.as_slice(), case.data.as_slice()),
        |bencher, (indices, data)| {
            bencher.iter(|| upload(plan, indices, data));
        },
    );
    group.throughput(Throughput::BytesDecimal(*output_bytes));
    group.bench_function(BenchmarkId::new("d2h_readback", label), |bencher| {
        bencher.iter(|| readback(plan, readback_dst));
    });
}

/// `plan.execute()` with no sync: host submission, not completed work, hence
/// no throughput. It converges to device time once the stream queue is full,
/// so it is a lower bound on dispatch overhead.
fn bench_dispatch(group: &mut BenchmarkGroup<'_, WallTime>, prepared: &Prepared<'_>) {
    group.bench_with_input(
        BenchmarkId::new("enqueue_only", prepared.case.label.as_str()),
        &prepared.plan,
        |bencher, plan| {
            bencher.iter(|| plan.execute().expect("execute"));
        },
    );
}

fn configure(group: &mut BenchmarkGroup<'_, WallTime>) {
    // The single-block scalar kernels make the large cases slow; the small
    // sample count and short windows keep a full run bounded.
    group.sample_size(SAMPLES).warm_up_time(Duration::from_secs(1)).measurement_time(Duration::from_secs(2));
}

fn bench_cases(c: &mut Criterion, op: &'static str, cases: Vec<Case>, config: &PrepareConfig) {
    let mut prepared: Vec<Prepared<'_>> = cases.iter().map(|case| prepare(case, config)).collect();

    let mut group = c.benchmark_group(format!("ascend_{op}"));
    configure(&mut group);
    for prepared in &mut prepared {
        bench_case(&mut group, prepared);
    }
    group.finish();

    let mut group = c.benchmark_group(format!("ascend_{op}_dispatch"));
    configure(&mut group);
    for prepared in &prepared {
        bench_dispatch(&mut group, prepared);
    }
    group.finish();

    let mut group = c.benchmark_group(format!("ascend_{op}_prepare"));
    configure(&mut group);
    for case in &cases {
        group.bench_with_input(BenchmarkId::new("cached", case.label.as_str()), case, |bencher, case| {
            bencher.iter(|| {
                case.output().prepare_with(config).expect("prepare");
            });
        });
    }
    group.finish();
}

fn bench_op<T: Copy>(c: &mut Criterion, op: &'static str, sizes: Vec<T>, make: fn(T) -> Case, config: &PrepareConfig) {
    bench_cases(c, op, sizes.into_iter().map(make).collect(), config);
}

fn bench_ascend(c: &mut Criterion) {
    if !matches!(svod_dtype::default_device::default_device(), DeviceSpec::Ascend { .. }) {
        eprintln!("ascend bench: skipped, SVOD_DEVICE does not select ASCEND");
        return;
    }
    let tile = cube_tile().map_or_else(|| "automatic-v4".into(), |tile| format!("{}x{}x{}", tile.m, tile.n, tile.k));
    eprintln!("ascend bench: {}; SVOD_ASCEND_CUBE enabled={}, tile={tile}", vector_mode(), cube_enabled());
    let config = PrepareConfig::from_env();
    // 1Ki elements (4 KiB) is dispatch-bound; 1Mi (4 MiB) is one Ascend staging
    // chunk per copy; 4Mi (16 MiB per tensor) is the large end a vector kernel
    // should make bandwidth-bound.
    let element_sizes = [1 << 10, 1 << 16, 1 << 20, 1 << 22];
    bench_op(c, "add", sizes("ASCEND_BENCH_ADD", &element_sizes), add_case, &config);
    bench_op(c, "sum", sizes("ASCEND_BENCH_SUM", &element_sizes), sum_case, &config);
    bench_op(
        c,
        "matmul",
        matmul_sizes(
            "ASCEND_BENCH_MATMUL",
            &[[64, 64, 64], [128, 128, 128], [256, 256, 256], [32, 48, 16], [16, 16, 1]],
        ),
        matmul_case,
        &config,
    );
    let chain_sizes = sizes("ASCEND_BENCH_CHAIN", &[1 << 10, 1 << 16]);
    bench_cases(
        c,
        "chain",
        chain_sizes.into_iter().flat_map(|n| [chain_case(n, false), chain_case(n, true)]).collect(),
        &config,
    );
    bench_op(c, "silu", sizes("ASCEND_BENCH_SILU", &[1 << 10, 1 << 16]), silu_case, &config);
    let epilogue_shapes = matmul_sizes("ASCEND_BENCH_MATMUL_EPILOGUE", &[[64, 64, 64]]);
    bench_cases(
        c,
        "matmul_bias",
        epilogue_shapes
            .iter()
            .flat_map(|shape| [matmul_epilogue_case(*shape, false, false), matmul_epilogue_case(*shape, false, true)])
            .collect(),
        &config,
    );
    bench_cases(
        c,
        "matmul_silu",
        epilogue_shapes
            .iter()
            .flat_map(|shape| [matmul_epilogue_case(*shape, true, false), matmul_epilogue_case(*shape, true, true)])
            .collect(),
        &config,
    );
}

criterion_group!(benches, bench_ascend);
criterion_main!(benches);
