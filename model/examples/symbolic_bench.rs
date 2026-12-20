//! Symbolic-versus-static GEMM benchmark: issue #259's minimal reproduction
//! on the current API, for one live `(b, l)` after another.
//!
//! A symbolic JIT plan is prepared once at a capacity `(B, L)` and rebound to
//! every live `(b, l)`; a static plan is prepared at exactly that `(b, l)`.
//! Both are profiled (`gpu_or_wall` summed over the dispatches, the median
//! over the profiled executions), and the symbolic time is reported as a
//! ratio of the static one. A full-capacity benchmark (`l = L`) sees the
//! symbolic plan at its best: tiles filled to the capacity they were tuned
//! for. This one catches the short-live-length regressions it misses, where
//! a tile sized for `L` pads every batch's `l` rows up to its height and
//! re-reads the weights per batch: the 4–5× GEMM slowdown of a `64×512`
//! ModernBERT plan run at `64×32` that #259 fixed by flattening the batches
//! into the rows. Run it after any change to the op layer's row planning,
//! to the GEMM's live-row addressing, or to its tuning: the ratio at every
//! `l` should stay near 1, and never rise as `l` shrinks.
//!
//! Two workloads, both bf16 on zero weights (no checkpoint, no network):
//!
//! 1. An isolated gated linear (`K = 768`, `2N = 2304`, GeGLU), static, with
//!    only `b` bound, and with `(b, l)` bound at capacity `(B, L)`. Its
//!    symbolic plan shrinks the input to `(b, l)` first, which the graph
//!    materializes by one copy beside the GEMM (printed in brackets, the
//!    `E_…` dispatch): read the GEMM's own time for the kernel's ratio.
//! 2. The ModernBERT-base backbone (22 layers, `D = 768`, `I = 1152`,
//!    `H = 12`) through `ModernBertJit`: static (`with_b_fixed` /
//!    `with_l_fixed`) against symbolic (`with_b_bound` / `with_l_bound`),
//!    with a `gemm` / `flash_attention_packed` / `layer_norm` breakdown.
//!
//! ```text
//! cargo run -p svod-model --release --example symbolic_bench -- \
//!     --device cuda --batch 64 --capacity 512 --seqs 1,8,32,64,128,256,512 \
//!     --iters 15 --warmup 3 --json /tmp/symbolic_bench.json
//! ```
//!
//! Each plan is tuned as the op layer tunes it (`SVOD_TK_TUNE` unset): the
//! symbolic plans at their capacity, every static one at its own shape, so a
//! full sweep spends minutes in the tuner at large shapes. `SVOD_TK_TUNE=0`
//! takes the untuned pick instead, and the per-shape prepare time is printed.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use svod_dtype::{DType, DeviceSpec};
use svod_macros::jit_wrapper;
use svod_model::modernbert::{ModernBert, ModernBertConfig, ModernBertJit};
use svod_runtime::KernelProfile;
use svod_tensor::jit::{self, InputSpec};
use svod_tensor::{PrepareConfig, Tensor, set_default_device};
use svod_tk::ops::{self, Act, Linear};

/// The isolated linear's reduction dim and its gate rows' count (`2N` rows).
const LINEAR_K: usize = 768;
const LINEAR_N: usize = 1152;

#[derive(Parser, Debug)]
struct Args {
    /// Device to run on: `cpu`, `cuda`, `cuda:N`, `amd`, `amd:N`. Exported as
    /// SVOD_DEVICE before runtime init.
    #[arg(long, default_value = "cuda")]
    device: String,
    /// Batch `B` of the capacity `(B, L)`, and the live `b` of every run.
    #[arg(long, default_value_t = 64)]
    batch: usize,
    /// Sequence capacity `L`: the symbolic plans' bound on `l`.
    #[arg(long, default_value_t = 512)]
    capacity: usize,
    /// Live sequence lengths, each at most the capacity (others are skipped).
    #[arg(long, value_delimiter = ',', default_value = "1,8,32,64,128,256,512")]
    seqs: Vec<usize>,
    /// Profiled executions per plan and live shape, the median taken.
    #[arg(long, default_value_t = 15)]
    iters: usize,
    /// Untimed executions before the profiled ones.
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    /// Write every measurement as JSON.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

fn parse_device(spec: &str) -> Result<DeviceSpec, Box<dyn std::error::Error>> {
    let lower = spec.trim().to_ascii_lowercase();
    let (name, index) = match lower.split_once(':') {
        Some((name, index)) => (name, Some(index.parse::<usize>()?)),
        None => (lower.as_str(), None),
    };
    match name {
        "cpu" => Ok(DeviceSpec::Cpu),
        "cuda" | "gpu" => Ok(DeviceSpec::Cuda { device_id: index.unwrap_or(0) }),
        "amd" => Ok(DeviceSpec::Amd { device_id: index.unwrap_or(0) }),
        _ => Err(format!("unsupported --device {spec:?}; expected cpu, cuda, cuda:N, amd or amd:N").into()),
    }
}

/// One workload's dispatches of a single execution: the summed kernel time
/// and, by entry point, the time of the GEMM, the packed attention and the
/// layer norm, with the dispatch counts.
#[derive(Clone, Debug, Default)]
struct Breakdown {
    total_ms: f64,
    by_kernel: BTreeMap<String, (usize, f64)>,
}

impl Breakdown {
    fn of(kernels: &[KernelProfile]) -> Self {
        let mut by_kernel: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        for k in kernels {
            let e = by_kernel.entry(k.kernel.entry_point.clone()).or_default();
            e.0 += 1;
            e.1 += k.gpu_or_wall().as_secs_f64() * 1e3;
        }
        Self { total_ms: by_kernel.values().map(|e| e.1).sum(), by_kernel }
    }

    fn ms(&self, kernel: &str) -> f64 {
        self.by_kernel.get(kernel).map_or(0.0, |e| e.1)
    }

    fn dispatches(&self) -> usize {
        self.by_kernel.values().map(|e| e.0).sum()
    }

    /// `name ms` per entry point, the slowest first.
    fn kernels(&self) -> String {
        let mut parts: Vec<(f64, &str, usize)> =
            self.by_kernel.iter().map(|(name, (n, ms))| (*ms, name.as_str(), *n)).collect();
        parts.sort_by(|a, b| b.0.total_cmp(&a.0));
        parts
            .iter()
            .map(|(ms, name, n)| format!("{name} {ms:.3}{}", if *n > 1 { format!(" ({n})") } else { String::new() }))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// The median execution of `iters` profiled runs of `run`, as its breakdown.
fn median_profiled(
    iters: usize,
    mut run: impl FnMut() -> Result<Vec<KernelProfile>, Box<dyn std::error::Error>>,
) -> Result<Breakdown, Box<dyn std::error::Error>> {
    let mut runs: Vec<Breakdown> =
        (0..iters).map(|_| Ok::<_, Box<dyn std::error::Error>>(Breakdown::of(&run()?))).collect::<Result<_, _>>()?;
    runs.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    Ok(runs.remove(runs.len() / 2))
}

fn ratio(ms: f64, static_ms: f64) -> f64 {
    if static_ms > 0.0 { ms / static_ms } else { f64::NAN }
}

/// The issue's gated feed-forward weight: `[2N, K]` zeros, GeGLU by `ops::linear`.
#[derive(Clone)]
struct GatedLinear {
    weight: Tensor,
}

impl GatedLinear {
    fn new() -> Self {
        let weight = Tensor::zeros(&[2 * LINEAR_N, LINEAR_K], DType::BFloat16);
        weight.realize().expect("realize the weight");
        Self { weight }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, ops::Error> {
        ops::linear(x, &self.weight, Linear { act: Act::Gelu, gated: true, ..Default::default() })
    }
}

jit_wrapper! {
    LinearStaticJit(GatedLinear) {
        x: Tensor,
        outputs { y }
        build(x) { model.forward(x) }
    }
}

jit_wrapper! {
    LinearBatchVarJit(GatedLinear) {
        x: Tensor,
        batch_var b: (1, 1),
        outputs { y }
        build(x) { model.forward(x) }
    }
}

jit_wrapper! {
    LinearSymJit(GatedLinear) {
        x: Tensor,
        batch_var b: (1, 1),
        vars { l: (1, 1) }
        outputs { y }
        build(x, l) {
            let x = jit::shrink_axis(x, 1, &l).expect("shrink the sequence axis");
            model.forward(&x)
        }
    }
}

/// The isolated gated linear at one live `(b, l)`: the static plan's time, the
/// `b`-only plan's, and the `(b, l)` plan's at capacity `(B, L)`.
#[derive(Clone, Debug)]
struct LinearRow {
    live: (usize, usize),
    static_ms: f64,
    b_only_ms: f64,
    symbolic_ms: f64,
    symbolic_kernels: String,
}

fn bench_linear(
    args: &Args,
    cfg: &PrepareConfig,
    seqs: &[usize],
) -> Result<Vec<LinearRow>, Box<dyn std::error::Error>> {
    let (b, cap) = (args.batch, args.capacity);
    let nz = |v: usize| NonZeroUsize::new(v).ok_or("batch, capacity and every sequence must be >= 1");
    let dtype = DType::BFloat16;
    let layer = GatedLinear::new();
    let t = Instant::now();
    let mut sym = LinearSymJit::builder(layer.clone())
        .with_b_bound(nz(b)?)
        .with_l_bound(nz(cap)?)
        .prepare_with_config(InputSpec::new(&[b, cap, LINEAR_K], dtype.clone()), cfg)?;
    println!("symbolic (b, l) plan at {b}x{cap}: prepare {:.1} s", t.elapsed().as_secs_f64());
    let mut rows = Vec::with_capacity(seqs.len());
    for &l in seqs {
        let shape = [b, l, LINEAR_K];
        let mut statik =
            LinearStaticJit::builder(layer.clone()).prepare_with_config(InputSpec::new(&shape, dtype.clone()), cfg)?;
        let mut b_only = LinearBatchVarJit::builder(layer.clone())
            .with_b_bound(nz(b)?)
            .prepare_with_config(InputSpec::new(&shape, dtype.clone()), cfg)?;
        for _ in 0..args.warmup {
            statik.execute()?;
            b_only.execute_bound(b as i64)?;
            sym.execute_bound(b as i64, l as i64)?;
        }
        let t = Instant::now();
        let static_run = median_profiled(args.iters, || Ok(statik.execute_profiled()?))?;
        let b_only_run = median_profiled(args.iters, || Ok(b_only.execute_with_vars_profiled(&[("b", b as i64)])?))?;
        let symbolic =
            median_profiled(args.iters, || Ok(sym.execute_with_vars_profiled(&[("b", b as i64), ("l", l as i64)])?))?;
        // The symbolic plan's dispatches, when the shrink of the input to
        // `(b, l)` costs one beside the GEMM.
        let extra = if symbolic.dispatches() > 1 { format!("  [{}]", symbolic.kernels()) } else { String::new() };
        println!(
            "{b:>4}x{l:<4}  static {:8.3} ms  b-only {:8.3} ms ({:5.2}x)  symbolic {:8.3} ms ({:5.2}x){extra}  [{:.1} s]",
            static_run.total_ms,
            b_only_run.total_ms,
            ratio(b_only_run.total_ms, static_run.total_ms),
            symbolic.total_ms,
            ratio(symbolic.total_ms, static_run.total_ms),
            t.elapsed().as_secs_f64(),
        );
        rows.push(LinearRow {
            live: (b, l),
            static_ms: static_run.total_ms,
            b_only_ms: b_only_run.total_ms,
            symbolic_ms: symbolic.total_ms,
            symbolic_kernels: symbolic.kernels(),
        });
    }
    Ok(rows)
}

/// ModernBERT-base at one live `(b, l)`: the static plan's breakdown and the
/// symbolic `(b, l)` plan's at capacity `(B, L)`.
#[derive(Clone, Debug)]
struct BertRow {
    live: (usize, usize),
    static_run: Breakdown,
    symbolic: Breakdown,
}

fn bench_modernbert(
    args: &Args,
    cfg: &PrepareConfig,
    seqs: &[usize],
) -> Result<Vec<BertRow>, Box<dyn std::error::Error>> {
    let (b, cap) = (args.batch, args.capacity);
    let nz = |v: usize| NonZeroUsize::new(v).ok_or("batch, capacity and every sequence must be >= 1");
    let config = ModernBertConfig {
        vocab_size: 50_368,
        hidden_size: 768,
        num_hidden_layers: 22,
        num_attention_heads: 12,
        intermediate_size: 1152,
        max_position_embeddings: cap,
        layer_norm_eps: 1e-5,
        global_rope_theta: 160_000.0,
        local_rope_theta: 10_000.0,
        local_attention: 128,
        global_attn_every_n_layers: 3,
        pad_token_id: 0,
        dtype: DType::BFloat16,
        max_batch_size: b,
        ..ModernBertConfig::default()
    };
    let model = ModernBert::empty(config);
    let t = Instant::now();
    let mut sym = ModernBertJit::builder(model.clone())
        .with_b_bound(nz(b)?)
        .with_l_bound(nz(cap)?)
        .prepare_with_config(InputSpec::i64(&[b, cap]).device_local(), InputSpec::i64(&[b, cap]).device_local(), cfg)?;
    fill_inputs(&mut sym, b, cap);
    println!("symbolic (b, l) plan at {b}x{cap}: prepare {:.1} s", t.elapsed().as_secs_f64());
    let mut rows = Vec::with_capacity(seqs.len());
    for &l in seqs {
        let t = Instant::now();
        let mut statik = ModernBertJit::builder(model.clone())
            .with_b_fixed(nz(b)?)
            .with_l_fixed(nz(l)?)
            .prepare_with_config(InputSpec::i64(&[b, l]).device_local(), InputSpec::i64(&[b, l]).device_local(), cfg)?;
        fill_inputs(&mut statik, b, l);
        for _ in 0..args.warmup {
            statik.execute()?;
            sym.execute_bound(b as i64, l as i64)?;
        }
        let static_run = median_profiled(args.iters, || Ok(statik.execute_profiled()?))?;
        let symbolic =
            median_profiled(args.iters, || Ok(sym.execute_with_vars_profiled(&[("b", b as i64), ("l", l as i64)])?))?;
        let part = |run: &Breakdown, kernel: &str| format!("{:6.2}", run.ms(kernel));
        println!(
            "{b:>4}x{l:<4}  static total {:6.2} gemm {} fa {} ln {} ({:>3} disp) | symbolic total {:6.2} gemm {} fa {} ln {} ({:>3} disp) | {:5.2}x total {:5.2}x gemm  [{:.1} s]",
            static_run.total_ms,
            part(&static_run, "gemm"),
            part(&static_run, "flash_attention_packed"),
            part(&static_run, "layer_norm"),
            static_run.dispatches(),
            symbolic.total_ms,
            part(&symbolic, "gemm"),
            part(&symbolic, "flash_attention_packed"),
            part(&symbolic, "layer_norm"),
            symbolic.dispatches(),
            ratio(symbolic.total_ms, static_run.total_ms),
            ratio(symbolic.ms("gemm"), static_run.ms("gemm")),
            t.elapsed().as_secs_f64(),
        );
        rows.push(BertRow { live: (b, l), static_run, symbolic });
    }
    Ok(rows)
}

/// Deterministic in-vocab ids (an LCG) and an all-ones mask over a `[b, l]` plan.
fn fill_inputs(jit: &mut ModernBertJit, b: usize, l: usize) {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut ids = vec![0i64; b * l];
    for id in &mut ids {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *id = 1000 + ((state >> 33) % 48_000) as i64;
    }
    jit.input_ids_mut().copyin(bytemuck::cast_slice(&ids)).expect("copy the ids");
    jit.attention_mask_mut().copyin(bytemuck::cast_slice(&vec![1i64; b * l])).expect("copy the mask");
}

fn json(args: &Args, linear: &[LinearRow], bert: &[BertRow]) -> serde_json::Value {
    let breakdown = |run: &Breakdown| {
        serde_json::json!({
            "total_ms": run.total_ms,
            "gemm_ms": run.ms("gemm"),
            "flash_attention_ms": run.ms("flash_attention_packed"),
            "layer_norm_ms": run.ms("layer_norm"),
            "dispatches": run.dispatches(),
        })
    };
    serde_json::json!({
        "device": args.device,
        "batch": args.batch,
        "capacity": args.capacity,
        "iters": args.iters,
        "warmup": args.warmup,
        "linear": linear.iter().map(|r| serde_json::json!({
            "live": r.live,
            "mode": "symbolic (b, l) at capacity vs static and b-only",
            "static_ms": r.static_ms,
            "b_only_ms": r.b_only_ms,
            "b_only_ratio": ratio(r.b_only_ms, r.static_ms),
            "symbolic_ms": r.symbolic_ms,
            "ratio": ratio(r.symbolic_ms, r.static_ms),
            "symbolic_kernels": r.symbolic_kernels,
        })).collect::<Vec<_>>(),
        "modernbert": bert.iter().map(|r| serde_json::json!({
            "live": r.live,
            "mode": "symbolic (b, l) at capacity vs static",
            "static": breakdown(&r.static_run),
            "symbolic": breakdown(&r.symbolic),
            "ratio": ratio(r.symbolic.total_ms, r.static_run.total_ms),
            "gemm_ratio": ratio(r.symbolic.ms("gemm"), r.static_run.ms("gemm")),
        })).collect::<Vec<_>>(),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.iters == 0 {
        return Err("--iters must be non-zero".into());
    }
    let device = parse_device(&args.device)?;
    // Safety: single-threaded prologue, before any runtime threads spawn.
    unsafe {
        std::env::set_var("SVOD_DEVICE", &args.device);
    }
    set_default_device(device);
    let seqs: Vec<usize> = args.seqs.iter().copied().filter(|l| (1..=args.capacity).contains(l)).collect();
    if seqs.is_empty() {
        return Err(format!("--seqs holds no length in 1..={}", args.capacity).into());
    }
    let cfg = PrepareConfig::device_local();
    let (b, cap) = (args.batch, args.capacity);
    println!(
        "=== symbolic vs static GEMM: {} B={b} L={cap}, {} iters after {} warmups, bf16 ===",
        args.device, args.iters, args.warmup
    );
    println!("--- 1. isolated gated linear: K={LINEAR_K}, 2N={}, GeGLU, one dispatch ---", 2 * LINEAR_N);
    let linear = bench_linear(&args, &cfg, &seqs)?;
    println!("--- 2. ModernBERT-base backbone: 22L, D=768, I=1152, H=12 ---");
    let bert = bench_modernbert(&args, &cfg, &seqs)?;
    if let Some(path) = &args.json {
        std::fs::write(path, serde_json::to_string_pretty(&json(&args, &linear, &bert))?)?;
        println!("JSON: {}", path.display());
    }
    Ok(())
}
