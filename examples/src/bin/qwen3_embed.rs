//! Qwen3 embedding throughput benchmark: tokenize a text set with the
//! reference tokenizer, then for each batch size compile the symbolic plan and
//! time whole passes over it. Ends with a per-batch-size table in kilotokens
//! per second (real tokens only, padding excluded).
//!
//!   cargo run -p svod-examples --release --bin qwen3_embed -- --texts texts.txt
//!   qwen3_embed --repo <model dir> --texts texts.txt --device amd --dtype f16 --batches 1,8,32
//!
//! `--texts` is one text per line, or a JSON `{"texts": [...]}`; a JSON with an
//! `"ids"` array (the HF tokenizer's ids per text) also checks the tokenizer
//! against it. `--reference` is a safetensors file of `[N, D]` f32 rows in the
//! same order (keys `embeddings_*`), scored at every batch size.
//!
//! BEAM starts copies of this program as its workers, wherever it runs; one
//! that cannot start itself — the library loaded into another runtime —
//! compiles its candidates in process, without a worker's hard timeout.
//!
//! The tokenizer is loaded via `svod_arch::pipelines::text::HfTokenizer` from
//! the published `tokenizer.json`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use serde_json::Value;

use svod_arch::pipelines::text::{HfTokenizer, Tokenizer as TextTokenizer};

use svod_device::registry::DeviceSpecExt;
use svod_dtype::default_device::{default_device, set_default_device};
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_model::qwen3::{Qwen3Config, Qwen3Embedder, Qwen3Embedding, qwen3_embedding_0_6b};

type Error = Box<dyn std::error::Error>;

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// A progress line, stamped with the seconds since start.
macro_rules! say {
    ($($arg:tt)*) => {
        println!("[{:>7.1}s] {}", START.elapsed().as_secs_f64(), format_args!($($arg)*))
    };
}

/// How often a long step reports that it is still running.
const HEARTBEAT: Duration = Duration::from_secs(30);

#[derive(Parser, Debug)]
#[command(about = "Qwen3 embedding throughput benchmark", long_about = None)]
struct Args {
    /// HF Hub repo id, or a local directory with config.json, tokenizer.json
    /// and the safetensors.
    #[arg(long, default_value = "Qwen/Qwen3-Embedding-0.6B")]
    repo: String,

    /// Texts to embed: one per line, or JSON `{"texts": [...]}`.
    #[arg(long)]
    texts: PathBuf,

    /// Device: cpu, cuda, cuda:N, amd, amd:N (default: SVOD_DEVICE, else the
    /// platform's).
    #[arg(long)]
    device: Option<String>,

    /// Batch sizes to sweep: plan rows per execution.
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8,16,32")]
    batches: Vec<usize>,

    /// Truncation length in tokens (rounded up to the length bucket).
    #[arg(long, default_value_t = 512)]
    max_len: usize,

    /// Timed passes over the text set per batch size.
    #[arg(long, default_value_t = 3)]
    runs: usize,

    /// Print the per-plan-run kernel profile of one pass per batch size.
    #[arg(long)]
    profile: bool,

    /// Reference embeddings to score against (cosine per row).
    #[arg(long)]
    reference: Option<PathBuf>,

    /// Compute dtype (default: the device's, bf16 on a tensor-core GPU).
    #[arg(long, value_enum)]
    dtype: Option<Dtype>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Dtype {
    F32,
    F16,
    Bf16,
}

/// The tokenized text set.
struct Corpus {
    rows: Vec<Vec<u32>>,
    tokens: usize,
}

/// One batch size's measurements.
struct Outcome {
    batch: usize,
    plans: usize,
    runs: usize,
    fill: f64,
    compile: Duration,
    passes: Vec<Duration>,
}

fn main() -> Result<(), Error> {
    svod_examples::init();
    let args = Args::parse();
    if args.runs == 0 || args.batches.contains(&0) {
        return Err("--runs and every --batches entry must be positive".into());
    }
    let device = select_device(args.device.as_deref())?;
    tracing_subscriber::fmt::init();
    LazyLock::force(&START);

    let mut config = qwen3_embedding_0_6b();
    if let Some(dtype) = args.dtype {
        config.dtype = match dtype {
            Dtype::F32 => DType::Float32,
            Dtype::F16 => DType::Float16,
            Dtype::Bf16 => DType::BFloat16,
        };
    }
    say!("svod {} Qwen3 embedding benchmark", env!("CARGO_PKG_VERSION"));
    say!("device {}", describe(&device)?);
    say!(
        "dtype {}, BEAM {}, batches {:?}, {} timed passes each",
        dtype_name(&config.dtype),
        std::env::var("BEAM").unwrap_or_else(|_| "off".into()),
        args.batches,
        args.runs
    );

    say!("loading {} ...", args.repo);
    let started = Instant::now();
    let dir = Path::new(&args.repo);
    let (model, mut tokenizer) = if dir.is_dir() {
        config.merge_structural_from(&Qwen3Config::from_json(&dir.join("config.json"))?);
        (Qwen3Embedding::from_safetensors_dir(dir, config)?, HfTokenizer::from_path(dir.join("tokenizer.json"))?)
    } else {
        let model = Qwen3Embedding::from_hub_with_revision(&args.repo, "main", &mut config)?;
        let (owner, name) = hf_hub::split_id(&args.repo);
        let path = hf_hub::HFClientSync::new()?.model(owner, name).download_file().filename("tokenizer.json").send()?;
        (model, HfTokenizer::from_path(&path)?)
    };
    say!("loaded in {:.1} s", started.elapsed().as_secs_f64());

    let max_len = Qwen3Embedder::round_max_len(args.max_len);
    say!("tokenizing {} (max_len {max_len}) ...", args.texts.display());
    let corpus = tokenize(&mut tokenizer, &args.texts, max_len)?;

    let mut outcomes = Vec::new();
    for &batch in &args.batches {
        match bench_batch(&model, &corpus, batch, &args) {
            Ok(outcome) => outcomes.push(outcome),
            Err(e) => {
                say!("batch {batch} failed: {e}");
                summary(&outcomes, &corpus);
                return Err(e);
            }
        }
    }
    summary(&outcomes, &corpus);
    Ok(())
}

/// Pin `--device` before anything opens a runtime: exported for the worker
/// threads and the BEAM workers, and set on this thread.
fn select_device(spec: Option<&str>) -> Result<DeviceSpec, Error> {
    svod_examples::init();
    let Some(spec) = spec else { return Ok(default_device()) };
    let device = DeviceSpec::parse(spec)?;
    // Safety: single-threaded prologue, before any runtime threads spawn.
    unsafe { std::env::set_var("SVOD_DEVICE", device.canonicalize()) };
    set_default_device(device);
    Ok(device)
}

fn dtype_name(dtype: &DType) -> String {
    match dtype.base() {
        ScalarDType::Float32 => "f32".into(),
        ScalarDType::Float16 => "f16".into(),
        ScalarDType::BFloat16 => "bf16".into(),
        other => format!("{other:?}"),
    }
}

/// The device spec with the GPU's name and architecture; opening it here
/// fails early on a device that is not there.
fn describe(device: &DeviceSpec) -> Result<String, Error> {
    let spec = device.canonicalize();
    #[cfg(feature = "cuda")]
    if let ("CUDA", Some(device_id)) = (device.base_type(), device.device_id()) {
        svod_cuda::register();
        return Ok(format!(
            "{spec} ({}, {})",
            svod_cuda::resolve_cuda_name(device_id)?,
            svod_cuda::resolve_cuda_arch(device_id)?
        ));
    }
    #[cfg(feature = "amd")]
    if let ("AMD", Some(device_id)) = (device.base_type(), device.device_id()) {
        svod_amd::register();
        return Ok(format!("{spec} ({:?})", svod_amd::resolve_amd_arch_from_topology(device_id)?));
    }
    Ok(spec)
}

fn tokenize(tokenizer: &mut HfTokenizer, path: &Path, max_len: usize) -> Result<Corpus, Error> {
    let started = Instant::now();
    let TextSet { texts, ids } = load_texts(path)?;
    let mut rows = Vec::with_capacity(texts.len());
    let mut truncated_count = 0usize;
    for text in &texts {
        let enc = tokenizer.encode(text)?;
        let mut token_ids = enc.input_ids;
        if token_ids.len() > max_len {
            truncated_count += 1;
            let trailing_special = enc.special_tokens_mask.last() == Some(&1);
            if trailing_special {
                let eos = token_ids.pop();
                token_ids.truncate(max_len.saturating_sub(1));
                if let Some(eos) = eos {
                    token_ids.push(eos);
                }
            } else {
                token_ids.truncate(max_len);
            }
        }
        rows.push(token_ids);
    }
    if let Some(golden) = ids {
        let mismatches = rows.iter().zip(&golden).filter(|(got, want)| got != want).count();
        say!("tokenizer vs reference ids: {mismatches} of {} texts differ", texts.len());
    }
    let mut lens: Vec<usize> = rows.iter().map(Vec::len).collect();
    lens.sort_unstable();
    let tokens = lens.iter().sum();
    let (Some(&min), Some(&max)) = (lens.first(), lens.last()) else { return Err("no texts to embed".into()) };
    say!(
        "{} texts, {tokens} tokens in {:.1} s: per text min {min}, median {}, max {max}; {truncated_count} truncated",
        texts.len(),
        started.elapsed().as_secs_f64(),
        lens[lens.len() / 2],
    );
    Ok(Corpus { rows, tokens })
}

/// Compile the single symbolic plan at `batch` rows, run one untimed pass,
/// then the timed ones.
fn bench_batch(model: &Qwen3Embedding, corpus: &Corpus, batch: usize, args: &Args) -> Result<Outcome, Error> {
    let started = Instant::now();
    let max_len = Qwen3Embedder::round_max_len(args.max_len);
    let what = format!("compiling plan up to {batch}×{max_len}");
    say!("{what} ...");
    let mut embedder = with_heartbeat(&what, || Qwen3Embedder::new(model.clone(), batch, args.max_len))?;
    let compile = started.elapsed();
    say!("plan ready in {:.1} s", compile.as_secs_f64());

    let buckets = embedder.buckets(&corpus.rows);
    let mut runs_per_bucket = BTreeMap::new();
    for &bucket in &buckets {
        *runs_per_bucket.entry(bucket).or_insert(0usize) += 1;
    }
    let fill = corpus.tokens as f64 / buckets.iter().map(|b| b * batch).sum::<usize>() as f64;
    let split: Vec<String> = runs_per_bucket.iter().rev().map(|(b, n)| format!("{n}×{b}")).collect();
    say!(
        "batch {batch}: {} plan runs a pass ({} buckets), {:.1}% of bucket tokens are text",
        buckets.len(),
        split.join(" + "),
        fill * 100.0
    );

    let warm_len = runs_per_bucket.keys().next_back().copied().unwrap_or(1);
    embedder.warm_up(warm_len)?;

    say!("batch {batch}: untimed pass ...");
    let t = Instant::now();
    let embeddings = embedder.embed(&corpus.rows)?;
    say!("batch {batch} untimed pass: {:.3} s", t.elapsed().as_secs_f64());
    if let Some(reference) = &args.reference {
        score(&embeddings, reference)?;
    }
    let mut passes = Vec::with_capacity(args.runs);
    for run in 1..=args.runs {
        let t = Instant::now();
        embedder.embed(&corpus.rows)?;
        let wall = t.elapsed();
        say!(
            "batch {batch} pass {run}/{}: {:.3} s, {:.2} ktok/s",
            args.runs,
            wall.as_secs_f64(),
            ktok_per_s(corpus.tokens, wall)
        );
        passes.push(wall);
    }
    if args.profile {
        let (_, profile) = embedder.embed_profiled(&corpus.rows)?;
        println!("\n--- Profile, batch {batch} ---\n{}", profile.render_table());
    }
    Ok(Outcome { batch, plans: 1, runs: buckets.len(), fill, compile, passes })
}

/// Run `work`, saying every [`HEARTBEAT`] that `what` is still going.
fn with_heartbeat<T>(what: &str, work: impl FnOnce() -> T) -> T {
    let (done, wait) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let started = Instant::now();
            while let Err(RecvTimeoutError::Timeout) = wait.recv_timeout(HEARTBEAT) {
                say!("  … still {what}, {:.0} s so far", started.elapsed().as_secs_f64());
            }
        });
        let out = work();
        drop(done);
        out
    })
}

fn ktok_per_s(tokens: usize, wall: Duration) -> f64 {
    tokens as f64 / wall.as_secs_f64() / 1e3
}

fn summary(outcomes: &[Outcome], corpus: &Corpus) {
    if outcomes.is_empty() {
        return;
    }
    println!("\n{} texts, {} tokens a pass; ktok/s counts text tokens only", corpus.rows.len(), corpus.tokens);
    println!(
        "{:>5} {:>5} {:>9} {:>6} {:>10} {:>9} {:>9} {:>10} {:>11} {:>9}",
        "batch", "plans", "runs/pass", "fill", "compile s", "best s", "median s", "ktok/s", "ktok/s med", "texts/s"
    );
    for o in outcomes {
        let mut sorted = o.passes.clone();
        sorted.sort_unstable();
        let (best, median) = (sorted[0], sorted[sorted.len() / 2]);
        println!(
            "{:>5} {:>5} {:>9} {:>5.1}% {:>10.1} {:>9.3} {:>9.3} {:>10.2} {:>11.2} {:>9.1}",
            o.batch,
            o.plans,
            o.runs,
            o.fill * 100.0,
            o.compile.as_secs_f64(),
            best.as_secs_f64(),
            median.as_secs_f64(),
            ktok_per_s(corpus.tokens, best),
            ktok_per_s(corpus.tokens, median),
            corpus.rows.len() as f64 / best.as_secs_f64()
        );
    }
}

/// The text set, with the reference tokenizer's ids when the file carries them.
struct TextSet {
    texts: Vec<String>,
    ids: Option<Vec<Vec<u32>>>,
}

fn load_texts(path: &Path) -> Result<TextSet, Error> {
    let data = std::fs::read_to_string(path)?;
    if path.extension().is_some_and(|e| e == "json") {
        let json: Value = serde_json::from_str(&data)?;
        let texts = json["texts"].as_array().ok_or("JSON needs a \"texts\" array")?;
        let texts = texts.iter().filter_map(|t| t.as_str().map(str::to_owned)).collect();
        let ids = json["ids"].as_array().map(|rows| {
            rows.iter()
                .map(|row| row.as_array().into_iter().flatten().filter_map(|v| v.as_u64().map(|v| v as u32)).collect())
                .collect()
        });
        return Ok(TextSet { texts, ids });
    }
    Ok(TextSet { texts: data.lines().filter(|l| !l.trim().is_empty()).map(str::to_owned).collect(), ids: None })
}

/// Cosine of each row against every `embeddings_*` key of the reference.
fn score(embeddings: &[Vec<f32>], reference: &Path) -> Result<(), Error> {
    let sd = svod_model::state::load_safetensors(reference)?;
    let mut keys: Vec<&String> = sd.keys().filter(|k| k.starts_with("embeddings")).collect();
    keys.sort();
    for key in keys {
        let want = sd[key].clone();
        want.realize()?;
        let want = want.as_vec::<f32>()?;
        let dim = embeddings.first().map_or(0, Vec::len);
        if want.len() != embeddings.len() * dim {
            return Err(format!("{key}: {} values for {} rows of {dim}", want.len(), embeddings.len()).into());
        }
        let cosines: Vec<f32> = embeddings
            .iter()
            .enumerate()
            .map(|(i, row)| row.iter().zip(&want[i * dim..]).map(|(a, b)| a * b).sum())
            .collect();
        // A NaN row must surface as the minimum; `f32::min` would skip it.
        let min = cosines.iter().copied().fold(f32::INFINITY, |m, c| if c.is_nan() || c < m { c } else { m });
        let mean = cosines.iter().sum::<f32>() / cosines.len() as f32;
        say!("vs {key}: cosine min {min:.5} mean {mean:.5}");
    }
    Ok(())
}
