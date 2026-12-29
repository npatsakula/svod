//! Prepare-time [`GraphCompiler`] and runtime [`CompiledGraph`] backed by
//! Apple's Espresso `e5rt` ANE compiler (`compute_device_types_mask = 0x4`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use svod_device::{
    Buffer, BufferId, CompiledGraph, Error, GraphBatchItem, GraphCompileRequest, GraphCompileSession, GraphCompiler,
    GraphReplayState, GraphStreamExecutor, Result,
};
use svod_dtype::{DType, ScalarDType};

use crate::ffi::{
    E5BufferObject, E5ComputeOp, E5ExecutionStream, E5IoPort, E5PortLayout, E5ProgramFunction, IoSurfaceHandle,
    compile_mil_ane_only, load_precompiled_e5_bundle,
};
use crate::mil::{
    MilPortSpec, convert_f16_bytes_to_f32_bytes, convert_f32_bytes_to_f16_bytes, emit_mil, f16_bits_to_f32,
    f32_to_f16_bits,
};
use crate::storage::{AneMetrics, AneSurfaceStorage};

/// Configuration for [`AneGraphCompiler`].
#[derive(Debug, Clone, Default)]
pub struct AneCompilerConfig {
    /// Directory storing content-addressed `.mlmodelc` artifacts and `H16C.bundle`
    /// caches. Defaults to `$SVOD_ANE_CACHE_DIR` or `~/.cache/svod/ane`.
    pub cache_dir: Option<PathBuf>,
    /// Force `e5rt` to recompile even when a cached `H16C.bundle` exists.
    pub force_recompile: bool,
}

fn resolve_cache_root(configured: Option<&Path>) -> PathBuf {
    if let Some(dir) = configured {
        return dir.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("SVOD_ANE_CACHE_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".cache").join("svod").join("ane");
    }
    std::env::temp_dir().join("svod_ane_cache")
}

/// Content-addressed compiled ANE binary cached in memory across compiles.
///
/// Port buffer dtypes (`Float16` vs `Float32` vs `Bool`) live on
/// [`AneCompiledGraph`] rather than here so two graphs with identical MIL +
/// weights but different host buffer dtypes safely share the compiled binary
/// without confusing staging/zero-copy port bindings.
struct CachedProgram {
    func: Arc<E5ProgramFunction>,
    est_flops: u64,
}

/// Prepare-time `GraphCompiler` compiling MIL subgraphs via Espresso `e5rt` (ANE-only).
pub struct AneGraphCompiler {
    config: AneCompilerConfig,
    cache: Arc<Mutex<HashMap<String, Arc<CachedProgram>>>>,
    /// Per-digest single-flight locks serializing concurrent compiles of the same
    /// MIL+weights digest so only one thread writes artifacts and invokes `e5rt`.
    in_flight: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    metrics: Arc<AneMetrics>,
}

impl AneGraphCompiler {
    pub fn new(config: AneCompilerConfig, metrics: Arc<AneMetrics>) -> Self {
        Self {
            config,
            cache: Arc::new(Mutex::new(HashMap::new())),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            metrics,
        }
    }
}

impl GraphCompiler for AneGraphCompiler {
    fn begin_session(&self) -> Result<Box<dyn GraphCompileSession>> {
        self.metrics.sessions_started.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(AneCompileSession {
            config: self.config.clone(),
            cache: Arc::clone(&self.cache),
            in_flight: Arc::clone(&self.in_flight),
            metrics: Arc::clone(&self.metrics),
            finished: Arc::new(AtomicBool::new(false)),
        }))
    }

    fn new_stream_executor(&self) -> Result<Option<Box<dyn GraphStreamExecutor>>> {
        Ok(Some(Box::new(AneStreamExecutor { cached_streams: HashMap::new(), metrics: Arc::clone(&self.metrics) })))
    }
}

struct AneCompileSession {
    config: AneCompilerConfig,
    cache: Arc<Mutex<HashMap<String, Arc<CachedProgram>>>>,
    in_flight: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    metrics: Arc<AneMetrics>,
    finished: Arc<AtomicBool>,
}

/// RAII cleanup that prunes an `in_flight` digest lock entry once no other
/// waiters hold a reference to it.
struct InFlightCleanup<'a> {
    map: &'a Mutex<HashMap<String, Arc<Mutex<()>>>>,
    digest: String,
    lock: Arc<Mutex<()>>,
}

impl Drop for InFlightCleanup<'_> {
    fn drop(&mut self) {
        let mut map = self.map.lock();
        if let Some(existing) = map.get(&self.digest)
            && Arc::ptr_eq(existing, &self.lock)
            && Arc::strong_count(&self.lock) == 2
        {
            map.remove(&self.digest);
        }
    }
}

impl GraphCompileSession for AneCompileSession {
    fn compile(&mut self, request: &GraphCompileRequest<'_>) -> Result<Arc<dyn CompiledGraph>> {
        let emitted = emit_mil(request)?;

        // Content-address the exact MIL program + packed fp16 weights.bin.
        let mut hasher = Sha256::new();
        hasher.update(emitted.mil_text.as_bytes());
        hasher.update(b"\0WEIGHTS\0");
        hasher.update(&emitted.weights_blob);
        let hash_bytes = hasher.finalize();
        let mut digest = String::with_capacity(hash_bytes.len() * 2);
        for b in hash_bytes {
            use std::fmt::Write as _;
            let _ = write!(digest, "{b:02x}");
        }
        let short_hash = digest[..16].to_string();

        let cached_fast = if !self.config.force_recompile { self.cache.lock().get(&digest).cloned() } else { None };
        let program = if let Some(hit) = cached_fast {
            self.metrics.compile_cache_hits.fetch_add(1, Ordering::Relaxed);
            hit
        } else {
            let flight_lock = {
                let mut map = self.in_flight.lock();
                Arc::clone(map.entry(digest.clone()).or_insert_with(|| Arc::new(Mutex::new(()))))
            };
            let cleanup = InFlightCleanup { map: &self.in_flight, digest: digest.clone(), lock: flight_lock };
            let _flight_guard = cleanup.lock.lock();

            if !self.config.force_recompile
                && let Some(hit) = self.cache.lock().get(&digest).cloned()
            {
                self.metrics.compile_cache_hits.fetch_add(1, Ordering::Relaxed);
                hit
            } else {
                let cache_root = resolve_cache_root(self.config.cache_dir.as_deref());
                let artifact_dir = cache_root.join(&digest);
                let model_dir = artifact_dir.join("model.mlmodelc");
                let weights_dir = model_dir.join("weights");
                let bundle_cache_dir = artifact_dir.join("e5_cache");
                fs::create_dir_all(&artifact_dir).map_err(|e| Error::GraphOffload {
                    reason: format!("failed to create ANE artifact dir {}: {e}", artifact_dir.display()),
                })?;
                let lock_path = artifact_dir.join(".compile.lock");
                let lock_file = fs::OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .truncate(false)
                    .open(&lock_path)
                    .map_err(|e| Error::GraphOffload {
                        reason: format!("failed to open ANE compile lock {}: {e}", lock_path.display()),
                    })?;
                lock_file.lock().map_err(|e| Error::GraphOffload {
                    reason: format!("failed to acquire ANE compile lock {}: {e}", lock_path.display()),
                })?;
                fs::create_dir_all(&weights_dir).map_err(|e| Error::GraphOffload {
                    reason: format!("failed to create ANE artifact dir {}: {e}", weights_dir.display()),
                })?;
                fs::create_dir_all(&bundle_cache_dir).map_err(|e| Error::GraphOffload {
                    reason: format!("failed to create ANE cache dir {}: {e}", bundle_cache_dir.display()),
                })?;

                let mil_path = model_dir.join("model.mil");
                if self.config.force_recompile || !mil_path.exists() {
                    write_file_atomic(&mil_path, emitted.mil_text.as_bytes())?;
                }
                if !emitted.weights_blob.is_empty() {
                    let weights_path = weights_dir.join("weight.bin");
                    if self.config.force_recompile || !weights_path.exists() {
                        write_file_atomic(&weights_path, &emitted.weights_blob)?;
                    }
                }

                let bundle_path_file = artifact_dir.join("bundle_path.txt");
                let mut warm_load_failed = false;
                let loaded_warm = if !self.config.force_recompile {
                    fs::read_to_string(&bundle_path_file).ok().and_then(|saved| {
                        let trimmed = saved.trim();
                        let path = Path::new(trimmed);
                        if !trimmed.is_empty() && path.exists() {
                            match load_precompiled_e5_bundle(path) {
                                Ok(func) => Some(func),
                                Err(_) => {
                                    warm_load_failed = true;
                                    let _ = fs::remove_file(&bundle_path_file);
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                let func = if let Some(warm_fn) = loaded_warm {
                    Arc::new(warm_fn)
                } else {
                    let compiled_fn = compile_mil_ane_only(
                        &mil_path,
                        &bundle_cache_dir,
                        self.config.force_recompile || warm_load_failed,
                    )?;
                    if let Some(bundle_path) = compiled_fn.bundle_path() {
                        let _ = write_file_atomic(&bundle_path_file, bundle_path.to_string_lossy().as_bytes());
                    }
                    Arc::new(compiled_fn)
                };
                drop(lock_file);
                self.metrics.compiles.fetch_add(1, Ordering::Relaxed);

                let compiled = Arc::new(CachedProgram { func, est_flops: emitted.est_flops });
                self.cache.lock().insert(digest, Arc::clone(&compiled));
                compiled
            }
        };

        let label = String::from_utf8_lossy(request.metadata);
        let name = if label.is_empty() { format!("ane_{short_hash}") } else { format!("{label}_{short_hash}") };

        Ok(Arc::new(AneCompiledGraph {
            name,
            program,
            inputs: emitted.inputs,
            output: emitted.output,
            session_finished: Arc::clone(&self.finished),
            metrics: Arc::clone(&self.metrics),
        }))
    }

    fn finish(self: Box<Self>) -> Result<()> {
        self.finished.store(true, Ordering::Release);
        self.metrics.sessions_finished.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static NEXT_TMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, bytes)
        .map_err(|e| Error::GraphOffload { reason: format!("failed to write {}: {e}", tmp.display()) })?;
    fs::rename(&tmp, path).map_err(|e| Error::GraphOffload {
        reason: format!("failed to rename {} -> {}: {e}", tmp.display(), path.display()),
    })?;
    Ok(())
}

/// Per-port runtime binding held inside [`AneReplayState`].
struct BoundPort {
    spec: MilPortSpec,
    // Drop order: `port` releases the `e5rt_io_port` before any bound
    // `E5BufferObject` or backing `IoSurfaceHandle`.
    port: E5IoPort,
    layout: E5PortLayout,
    /// When `Some`, the port uses a dedicated staging `IOSurface` (for `Float32`
    /// conversion or 64-byte row stride padding); when `None`, the user's
    /// `AneSurfaceStorage` `IOSurfaceRef` binds zero-copy directly.
    staging: Option<StagingBinding>,
    /// Last bound `(Buffer::storage_id, IOSurface ID)` + retained `E5BufferObject`
    /// for zero-copy ports so repeated replays reuse the pre-encoded stream.
    zero_copy_bound: Option<(BufferId, u32, E5BufferObject)>,
    /// When `Some`, this input port is zero-copy forwarded to an upstream
    /// producer's staging `IOSurface` (`surface_id`, retained `E5BufferObject`,
    /// retained `Arc<IoSurfaceHandle>`) inside a batched stream, avoiding CPU
    /// `f16 <-> f32` round-trips. Tuple fields drop left-to-right so
    /// `E5BufferObject` is released before `Arc<IoSurfaceHandle>`.
    forwarded_from: Option<(u32, E5BufferObject, Arc<IoSurfaceHandle>)>,
}

struct StagingBinding {
    // Drop order: `e5_buf` must be released before its backing `surface`.
    e5_buf: E5BufferObject,
    surface: Arc<IoSurfaceHandle>,
}

/// Shared ownership wrapper around an [`E5ExecutionStream`] tracking whether
/// ops are currently encoded into it.
///
/// Apple's `e5rt` requires every [`E5ComputeOp`] to be encoded in at most one
/// stream at a time, and requires that stream to be reset before the op is
/// re-encoded elsewhere or released.
struct SharedE5Stream {
    stream: E5ExecutionStream,
    encoded: bool,
}

impl SharedE5Stream {
    fn new() -> Result<Arc<Mutex<Self>>> {
        Ok(Arc::new(Mutex::new(Self { stream: E5ExecutionStream::new()?, encoded: false })))
    }

    fn reset_if_encoded(&mut self) -> Result<()> {
        if self.encoded {
            self.stream.reset()?;
            self.encoded = false;
        }
        Ok(())
    }
}

struct AneReplayInner {
    // Drop order:
    // 1. `inputs`/`output` release `E5IoPort` and bound buffers before `op`.
    // 2. `op` releases `e5rt_execution_stream_operation` before `_func`.
    // 3. `_func` keeps the compiled `E5ProgramFunction` alive while `op` exists.
    inputs: Vec<BoundPort>,
    output: BoundPort,
    op: E5ComputeOp,
    _func: Arc<E5ProgramFunction>,
    /// Single-op stream used for isolated ops and per-op `execute_timed`.
    single_stream: Arc<Mutex<SharedE5Stream>>,
    /// Stream currently holding `self.op` encoded (either `single_stream` or a
    /// batch stream owned by [`AneStreamExecutor`]).
    encoded_in: Option<Arc<Mutex<SharedE5Stream>>>,
    session_finished: Arc<AtomicBool>,
}

impl AneReplayInner {
    /// Detach `self.op` from whichever stream currently holds it encoded so it
    /// returns to `Unprepared` / `ReadyForEncode` before re-binding ports or
    /// re-encoding elsewhere.
    fn detach_from_stream(&mut self) -> Result<()> {
        detach_stream(&mut self.encoded_in)
    }
}

/// Per-plan replay state for [`AneCompiledGraph`], re-minted in
/// `ExecutionPlan::replicate()` so concurrent replicas own independent
/// `e5rt_execution_stream` and `e5rt_execution_stream_operation` instances.
///
/// Wrapped in a `Mutex` so `AneReplayState` satisfies `GraphReplayState: Sync`
/// while `!Sync` FFI handles (`E5ComputeOp`, `E5IoPort`) remain strictly
/// single-owner; hot paths access the inner state via `Mutex::get_mut` with
/// zero runtime locking overhead.
pub struct AneReplayState {
    inner: Mutex<AneReplayInner>,
}

fn detach_stream(encoded_in: &mut Option<Arc<Mutex<SharedE5Stream>>>) -> Result<()> {
    if let Some(prev) = encoded_in.take() {
        prev.lock().reset_if_encoded()?;
    }
    Ok(())
}

impl Drop for AneReplayState {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        let _ = inner.detach_from_stream();
    }
}

impl std::fmt::Debug for AneReplayState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock();
        f.debug_struct("AneReplayState")
            .field("inputs", &inner.inputs.len())
            .field("output", &inner.output.spec.name)
            .field("encoded", &inner.encoded_in.is_some())
            .finish()
    }
}

impl GraphReplayState for AneReplayState {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl BoundPort {
    fn new(spec: MilPortSpec, mut port: E5IoPort) -> Result<Self> {
        let layout = port.layout()?;
        let compact_fp16_bytes = spec.shape.iter().product::<usize>() * 2;
        let can_zero_copy = spec.buffer_dtype == DType::Float16 && layout.is_compact(compact_fp16_bytes);

        let staging = if can_zero_copy {
            None
        } else {
            let surface = Arc::new(IoSurfaceHandle::allocate(layout.size_bytes)?);
            let e5_buf = E5BufferObject::from_iosurface(&surface)?;
            port.bind(&e5_buf)?;
            Some(StagingBinding { e5_buf, surface })
        };

        Ok(Self { spec, port, layout, staging, zero_copy_bound: None, forwarded_from: None })
    }

    /// True if `producer` and `self` share an identical byte layout on an `e5rt`
    /// `IOSurface` (either both compact with equal byte size, or identical
    /// `size_bytes` and `strides_bytes`), allowing direct on-chip forwarding.
    fn can_forward_from(&self, producer: &E5PortLayout, producer_compact_bytes: usize) -> bool {
        if self.layout.size_bytes != producer.size_bytes {
            return false;
        }
        let self_compact_bytes = self.spec.shape.iter().product::<usize>() * 2;
        if self.layout.is_compact(self_compact_bytes) && producer.is_compact(producer_compact_bytes) {
            return true;
        }
        self.layout.shape == producer.shape && self.layout.strides_bytes == producer.strides_bytes
    }

    /// Zero-copy bind this input port directly to an upstream producer's
    /// staging `IOSurface`. Returns `true` if a re-bind occurred.
    fn bind_forwarded_surface(
        &mut self,
        surface: &Arc<IoSurfaceHandle>,
        encoded_in: &mut Option<Arc<Mutex<SharedE5Stream>>>,
    ) -> Result<bool> {
        let sid = surface.surface_id();
        if self.forwarded_from.as_ref().is_some_and(|(old_sid, _, _)| *old_sid == sid) {
            return Ok(false);
        }
        detach_stream(encoded_in)?;
        let e5_buf = E5BufferObject::from_iosurface(surface)?;
        self.port.bind(&e5_buf)?;
        self.forwarded_from = Some((sid, e5_buf, Arc::clone(surface)));
        self.zero_copy_bound = None;
        Ok(true)
    }

    /// Clear any active batch forwarding on this input port, restoring its own
    /// staging binding (if staged) or letting `ensure_zero_copy_bound` rebind.
    fn clear_forwarding(&mut self, encoded_in: &mut Option<Arc<Mutex<SharedE5Stream>>>) -> Result<bool> {
        if self.forwarded_from.is_none() {
            return Ok(false);
        }
        detach_stream(encoded_in)?;
        if let Some(staging) = &self.staging {
            self.port.bind(&staging.e5_buf)?;
        }
        self.forwarded_from = None;
        Ok(true)
    }

    /// Ensure the port is bound to `buf`'s surface (for zero-copy ports) and
    /// return `true` if a re-bind occurred (requiring stream re-encode).
    fn ensure_zero_copy_bound(
        &mut self,
        buf: &Buffer,
        encoded_in: &mut Option<Arc<Mutex<SharedE5Stream>>>,
    ) -> Result<bool> {
        if self.staging.is_some() {
            return Ok(false);
        }
        let storage_id = buf.storage_id();
        let (surface_id, needs_rebind) = buf.with_storage(|storage| {
            let surf = storage.as_any().downcast_ref::<AneSurfaceStorage>().ok_or_else(|| Error::GraphOffload {
                reason: format!("ANE port '{}' expected AneSurfaceStorage", self.spec.name),
            })?;
            let sid = surf.surface_id();
            let hit =
                self.zero_copy_bound.as_ref().is_some_and(|(id, old_sid, _)| *id == storage_id && *old_sid == sid);
            Ok::<_, Error>((sid, !hit))
        })??;

        if !needs_rebind {
            return Ok(false);
        }

        detach_stream(encoded_in)?;
        let e5_buf = buf.with_storage(|storage| {
            let surf = storage.as_any().downcast_ref::<AneSurfaceStorage>().expect("checked above");
            E5BufferObject::from_iosurface(surf.surface())
        })??;
        self.port.bind(&e5_buf)?;
        self.zero_copy_bound = Some((storage_id, surface_id, e5_buf));
        Ok(true)
    }

    /// Pack input buffer data into the staging `IOSurface` (no-op for zero-copy ports).
    fn upload_if_staged(&self, buf: &Buffer) -> Result<()> {
        let Some(staging) = &self.staging else {
            return Ok(());
        };
        buf.with_storage(|storage| {
            let surf = storage.as_any().downcast_ref::<AneSurfaceStorage>().ok_or_else(|| Error::GraphOffload {
                reason: format!("ANE input port '{}' expected AneSurfaceStorage", self.spec.name),
            })?;
            surf.surface().with_read_lock(|src_bytes| {
                staging.surface.with_write_lock(|dst_bytes| {
                    pack_to_e5_fp16(src_bytes, &self.spec.buffer_dtype, &self.spec.shape, dst_bytes, &self.layout)
                })
            })?
        })??
    }

    /// Unpack output staging `IOSurface` back into the user buffer (no-op for zero-copy ports).
    fn download_if_staged(&self, buf: &Buffer) -> Result<()> {
        let Some(staging) = &self.staging else {
            return Ok(());
        };
        buf.with_storage(|storage| {
            let surf = storage.as_any().downcast_ref::<AneSurfaceStorage>().ok_or_else(|| Error::GraphOffload {
                reason: format!("ANE output port '{}' expected AneSurfaceStorage", self.spec.name),
            })?;
            staging.surface.with_read_lock(|src_bytes| {
                surf.surface().with_write_lock(|dst_bytes| {
                    unpack_from_e5_fp16(src_bytes, &self.layout, &self.spec.shape, dst_bytes, &self.spec.buffer_dtype)
                })
            })?
        })??
    }
}

/// Pack compact host/IOSurface bytes (`Float16`, `Float32`, or `Bool`) into an
/// `e5rt` fp16 surface honoring `layout.strides_bytes`.
fn pack_to_e5_fp16(
    src: &[u8],
    src_dtype: &DType,
    shape: &[usize],
    dst: &mut [u8],
    layout: &E5PortLayout,
) -> Result<()> {
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::GraphOffload { reason: format!("ANE input shape overflow: {shape:?}") })?;
    let compact_fp16 = numel.checked_mul(2).ok_or_else(|| Error::GraphOffload {
        reason: format!("ANE input fp16 byte size overflow for {numel} elements"),
    })?;
    let src_elem_bytes = match *src_dtype {
        DType::Scalar(ScalarDType::Float16) => 2usize,
        DType::Scalar(ScalarDType::Float32) => 4usize,
        DType::Scalar(ScalarDType::Bool) => 1usize,
        ref other => return Err(Error::GraphOffload { reason: format!("unsupported ANE input dtype {other:?}") }),
    };
    let src_required = numel
        .checked_mul(src_elem_bytes)
        .ok_or_else(|| Error::GraphOffload { reason: format!("ANE input byte size overflow for {numel} elements") })?;
    if src.len() < src_required {
        return Err(Error::SizeMismatch { expected: src_required, actual: src.len() });
    }
    if numel == 0 {
        return Ok(());
    }

    if layout.is_compact(compact_fp16) {
        if dst.len() < compact_fp16 {
            return Err(Error::SizeMismatch { expected: compact_fp16, actual: dst.len() });
        }
        match *src_dtype {
            DType::Scalar(ScalarDType::Float16) => {
                dst[..compact_fp16].copy_from_slice(&src[..compact_fp16]);
                return Ok(());
            }
            DType::Scalar(ScalarDType::Float32) => {
                convert_f32_bytes_to_f16_bytes(&src[..src_required], &mut dst[..compact_fp16]);
                return Ok(());
            }
            DType::Scalar(ScalarDType::Bool) => {
                let zero = f32_to_f16_bits(0.0).to_le_bytes();
                let one = f32_to_f16_bits(1.0).to_le_bytes();
                for (i, &b) in src[..numel].iter().enumerate() {
                    let h = if b != 0 { one } else { zero };
                    dst[i * 2] = h[0];
                    dst[i * 2 + 1] = h[1];
                }
                return Ok(());
            }
            _ => unreachable!("checked above"),
        }
    }

    // Strided layout path (e.g. 64-byte row stride alignment).
    let rank = shape.len();
    if layout.strides_bytes.len() != rank {
        return Err(Error::GraphOffload {
            reason: format!("e5rt port stride rank {} != tensor rank {rank}", layout.strides_bytes.len()),
        });
    }
    let strides: Vec<usize> = layout
        .strides_bytes
        .iter()
        .map(|&s| {
            usize::try_from(s).map_err(|_| Error::GraphOffload {
                reason: format!("negative e5rt port stride {s} in {:?}", layout.strides_bytes),
            })
        })
        .collect::<Result<_>>()?;

    // Fast row-wise path for the standard ANE 64B-padded row layout (contiguous innermost axis).
    if rank >= 1 && strides[rank - 1] == 2 {
        let last_dim = shape[rank - 1];
        let outer_rank = rank - 1;
        let outer_rows = numel / last_dim;
        let row_fp16_bytes = last_dim
            .checked_mul(2)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided row fp16 byte size overflow".into() })?;
        let row_src_bytes = last_dim
            .checked_mul(src_elem_bytes)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided row source byte size overflow".into() })?;
        let zero = f32_to_f16_bits(0.0).to_le_bytes();
        let one = f32_to_f16_bits(1.0).to_le_bytes();
        let mut coords = vec![0usize; outer_rank];

        for row in 0..outer_rows {
            let mut dst_off = 0usize;
            for d in 0..outer_rank {
                let term = coords[d].checked_mul(strides[d]).ok_or_else(|| Error::GraphOffload {
                    reason: "e5rt strided destination byte offset overflow".into(),
                })?;
                dst_off = dst_off.checked_add(term).ok_or_else(|| Error::GraphOffload {
                    reason: "e5rt strided destination byte offset overflow".into(),
                })?;
            }
            let dst_end = dst_off
                .checked_add(row_fp16_bytes)
                .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided destination end offset overflow".into() })?;
            if dst_end > dst.len() {
                return Err(Error::SizeMismatch { expected: dst_end, actual: dst.len() });
            }
            let src_start = row * row_src_bytes;
            let src_end = src_start + row_src_bytes;
            match *src_dtype {
                DType::Scalar(ScalarDType::Float16) => {
                    dst[dst_off..dst_end].copy_from_slice(&src[src_start..src_end]);
                }
                DType::Scalar(ScalarDType::Float32) => {
                    convert_f32_bytes_to_f16_bytes(&src[src_start..src_end], &mut dst[dst_off..dst_end]);
                }
                DType::Scalar(ScalarDType::Bool) => {
                    let dst_row = &mut dst[dst_off..dst_end];
                    for (i, &b) in src[src_start..src_end].iter().enumerate() {
                        let h = if b != 0 { one } else { zero };
                        dst_row[i * 2] = h[0];
                        dst_row[i * 2 + 1] = h[1];
                    }
                }
                _ => unreachable!("checked above"),
            }
            for d in (0..outer_rank).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        return Ok(());
    }

    let mut coords = vec![0usize; rank];
    for flat in 0..numel {
        let mut dst_off = 0usize;
        for d in 0..rank {
            let term = coords[d].checked_mul(strides[d]).ok_or_else(|| Error::GraphOffload {
                reason: "e5rt strided destination byte offset overflow".into(),
            })?;
            dst_off = dst_off.checked_add(term).ok_or_else(|| Error::GraphOffload {
                reason: "e5rt strided destination byte offset overflow".into(),
            })?;
        }
        let dst_end = dst_off
            .checked_add(2)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided destination end offset overflow".into() })?;
        if dst_end > dst.len() {
            return Err(Error::SizeMismatch { expected: dst_end, actual: dst.len() });
        }
        let h_bytes = match *src_dtype {
            DType::Scalar(ScalarDType::Float16) => [src[flat * 2], src[flat * 2 + 1]],
            DType::Scalar(ScalarDType::Float32) => {
                let b = &src[flat * 4..flat * 4 + 4];
                f32_to_f16_bits(f32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes()
            }
            DType::Scalar(ScalarDType::Bool) => f32_to_f16_bits(if src[flat] != 0 { 1.0 } else { 0.0 }).to_le_bytes(),
            _ => unreachable!("checked above"),
        };
        dst[dst_off] = h_bytes[0];
        dst[dst_off + 1] = h_bytes[1];

        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

/// Unpack an `e5rt` fp16 surface honoring `layout.strides_bytes` into compact
/// user buffer bytes (`Float16` or `Float32`).
fn unpack_from_e5_fp16(
    src: &[u8],
    layout: &E5PortLayout,
    shape: &[usize],
    dst: &mut [u8],
    dst_dtype: &DType,
) -> Result<()> {
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::GraphOffload { reason: format!("ANE output shape overflow: {shape:?}") })?;
    let compact_fp16 = numel.checked_mul(2).ok_or_else(|| Error::GraphOffload {
        reason: format!("ANE output fp16 byte size overflow for {numel} elements"),
    })?;
    let dst_elem_bytes = match *dst_dtype {
        DType::Scalar(ScalarDType::Float16) => 2usize,
        DType::Scalar(ScalarDType::Float32) => 4usize,
        ref other => return Err(Error::GraphOffload { reason: format!("unsupported ANE output dtype {other:?}") }),
    };
    let dst_required = numel
        .checked_mul(dst_elem_bytes)
        .ok_or_else(|| Error::GraphOffload { reason: format!("ANE output byte size overflow for {numel} elements") })?;
    if dst.len() < dst_required {
        return Err(Error::SizeMismatch { expected: dst_required, actual: dst.len() });
    }
    if numel == 0 {
        return Ok(());
    }

    if layout.is_compact(compact_fp16) {
        if src.len() < compact_fp16 {
            return Err(Error::SizeMismatch { expected: compact_fp16, actual: src.len() });
        }
        match *dst_dtype {
            DType::Scalar(ScalarDType::Float16) => {
                dst[..compact_fp16].copy_from_slice(&src[..compact_fp16]);
                return Ok(());
            }
            DType::Scalar(ScalarDType::Float32) => {
                convert_f16_bytes_to_f32_bytes(&src[..compact_fp16], &mut dst[..dst_required]);
                return Ok(());
            }
            _ => unreachable!("checked above"),
        }
    }

    let rank = shape.len();
    if layout.strides_bytes.len() != rank {
        return Err(Error::GraphOffload {
            reason: format!("e5rt port stride rank {} != tensor rank {rank}", layout.strides_bytes.len()),
        });
    }
    let strides: Vec<usize> = layout
        .strides_bytes
        .iter()
        .map(|&s| {
            usize::try_from(s).map_err(|_| Error::GraphOffload {
                reason: format!("negative e5rt port stride {s} in {:?}", layout.strides_bytes),
            })
        })
        .collect::<Result<_>>()?;

    // Fast row-wise path for the standard ANE 64B-padded row layout (contiguous innermost axis).
    if rank >= 1 && strides[rank - 1] == 2 {
        let last_dim = shape[rank - 1];
        let outer_rank = rank - 1;
        let outer_rows = numel / last_dim;
        let row_fp16_bytes = last_dim
            .checked_mul(2)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided row fp16 byte size overflow".into() })?;
        let row_dst_bytes = last_dim
            .checked_mul(dst_elem_bytes)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided row destination byte size overflow".into() })?;
        let mut coords = vec![0usize; outer_rank];

        for row in 0..outer_rows {
            let mut src_off = 0usize;
            for d in 0..outer_rank {
                let term = coords[d]
                    .checked_mul(strides[d])
                    .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source byte offset overflow".into() })?;
                src_off = src_off
                    .checked_add(term)
                    .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source byte offset overflow".into() })?;
            }
            let src_end = src_off
                .checked_add(row_fp16_bytes)
                .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source end offset overflow".into() })?;
            if src_end > src.len() {
                return Err(Error::SizeMismatch { expected: src_end, actual: src.len() });
            }
            let dst_start = row * row_dst_bytes;
            let dst_end = dst_start + row_dst_bytes;
            match *dst_dtype {
                DType::Scalar(ScalarDType::Float16) => {
                    dst[dst_start..dst_end].copy_from_slice(&src[src_off..src_end]);
                }
                DType::Scalar(ScalarDType::Float32) => {
                    convert_f16_bytes_to_f32_bytes(&src[src_off..src_end], &mut dst[dst_start..dst_end]);
                }
                _ => unreachable!("checked above"),
            }
            for d in (0..outer_rank).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        return Ok(());
    }

    let mut coords = vec![0usize; rank];
    for flat in 0..numel {
        let mut src_off = 0usize;
        for d in 0..rank {
            let term = coords[d]
                .checked_mul(strides[d])
                .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source byte offset overflow".into() })?;
            src_off = src_off
                .checked_add(term)
                .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source byte offset overflow".into() })?;
        }
        let src_end = src_off
            .checked_add(2)
            .ok_or_else(|| Error::GraphOffload { reason: "e5rt strided source end offset overflow".into() })?;
        if src_end > src.len() {
            return Err(Error::SizeMismatch { expected: src_end, actual: src.len() });
        }
        let h_bits = u16::from_le_bytes([src[src_off], src[src_off + 1]]);
        match *dst_dtype {
            DType::Scalar(ScalarDType::Float16) => {
                let b = h_bits.to_le_bytes();
                dst[flat * 2] = b[0];
                dst[flat * 2 + 1] = b[1];
            }
            DType::Scalar(ScalarDType::Float32) => {
                let v = f16_bits_to_f32(h_bits);
                dst[flat * 4..flat * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            _ => unreachable!("checked above"),
        }

        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

/// Compiled Apple Neural Engine program implementing Svod's [`CompiledGraph`].
pub struct AneCompiledGraph {
    name: String,
    program: Arc<CachedProgram>,
    inputs: Vec<MilPortSpec>,
    output: MilPortSpec,
    session_finished: Arc<AtomicBool>,
    metrics: Arc<AneMetrics>,
}

impl CompiledGraph for AneCompiledGraph {
    fn name(&self) -> &str {
        &self.name
    }

    fn est_flops(&self) -> Option<u64> {
        Some(self.program.est_flops)
    }

    fn owns_storage(&self, storage: &dyn svod_device::Storage) -> bool {
        storage.as_any().is::<AneSurfaceStorage>()
    }

    fn new_replay_state(&self) -> Result<Box<dyn GraphReplayState>> {
        let op = E5ComputeOp::from_function(&self.program.func)?;
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for spec in &self.inputs {
            let port = op.retain_input_port(&spec.name)?;
            inputs.push(BoundPort::new(spec.clone(), port)?);
        }
        let out_port = op.retain_output_port(&self.output.name)?;
        let output = BoundPort::new(self.output.clone(), out_port)?;
        let single_stream = SharedE5Stream::new()?;

        self.metrics.replay_states_created.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(AneReplayState {
            inner: Mutex::new(AneReplayInner {
                inputs,
                output,
                op,
                _func: Arc::clone(&self.program.func),
                single_stream,
                encoded_in: None,
                session_finished: Arc::clone(&self.session_finished),
            }),
        }))
    }

    fn execute(&self, buffers: &[&Buffer], _vals: &[i64], state: &mut dyn GraphReplayState) -> Result<()> {
        if !self.session_finished.load(Ordering::Acquire) {
            return Err(Error::GraphOffload {
                reason: format!("AneCompiledGraph '{}' executed before GraphCompileSession::finish()", self.name),
            });
        }
        let replay = state
            .as_any_mut()
            .downcast_mut::<AneReplayState>()
            .ok_or_else(|| Error::GraphOffload { reason: "unexpected GraphReplayState type for ANE".into() })?
            .inner
            .get_mut();

        let mut any_port_changed = false;
        for port in &mut replay.inputs {
            let buf = buffers.get(port.spec.slot).ok_or_else(|| Error::GraphOffload {
                reason: format!("ANE input slot {} out of bounds for {} buffers", port.spec.slot, buffers.len()),
            })?;
            if port.clear_forwarding(&mut replay.encoded_in)? {
                any_port_changed = true;
            }
            if port.ensure_zero_copy_bound(buf, &mut replay.encoded_in)? {
                any_port_changed = true;
            }
            port.upload_if_staged(buf)?;
        }

        let out_buf = buffers.get(replay.output.spec.slot).ok_or_else(|| Error::GraphOffload {
            reason: format!("ANE output slot {} out of bounds for {} buffers", replay.output.spec.slot, buffers.len()),
        })?;
        if replay.output.ensure_zero_copy_bound(out_buf, &mut replay.encoded_in)? {
            any_port_changed = true;
        }

        let single_arc = Arc::clone(&replay.single_stream);
        let already_encoded_here =
            replay.encoded_in.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &single_arc)) && single_arc.lock().encoded;

        if !already_encoded_here || any_port_changed {
            replay.detach_from_stream()?;
            let mut guard = single_arc.lock();
            guard.reset_if_encoded()?;
            replay.op.prepare_for_encode()?;
            guard.stream.encode(&replay.op)?;
            guard.stream.prewire_in_use_allocations();
            guard.encoded = true;
            replay.encoded_in = Some(Arc::clone(&single_arc));
            guard.stream.execute_sync()?;
        } else {
            let mut guard = single_arc.lock();
            guard.stream.execute_sync()?;
        }

        replay.output.download_if_staged(out_buf)?;

        self.metrics.executions.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn execute_timed(
        &self,
        buffers: &[&Buffer],
        vals: &[i64],
        state: &mut dyn GraphReplayState,
    ) -> Result<Option<Duration>> {
        let start = Instant::now();
        self.execute(buffers, vals, state)?;
        Ok(Some(start.elapsed()))
    }
}

/// Per-plan ANE [`GraphStreamExecutor`] batching consecutive zero-copy
/// [`AneCompiledGraph`] ops onto a single cached `e5rt_execution_stream`.
struct AneStreamExecutor {
    cached_streams: HashMap<Vec<usize>, Arc<Mutex<SharedE5Stream>>>,
    metrics: Arc<AneMetrics>,
}

impl std::fmt::Debug for AneStreamExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AneStreamExecutor").field("cached_streams", &self.cached_streams.len()).finish()
    }
}

impl AneStreamExecutor {
    fn execute_zero_copy_subrun(
        &mut self,
        sub: &mut [GraphBatchItem<'_>],
        needed_by_later_subruns: &HashSet<BufferId>,
    ) -> Result<()> {
        let mut op_ids = Vec::with_capacity(sub.len());
        let mut any_port_changed = false;
        // Maps `Buffer::storage_id` -> `(output layout, compact fp16 bytes, staging surface)`
        // for outputs produced by earlier ops in this same sub-run so downstream
        // consumers bind directly to the producer's on-chip `IOSurface`.
        let mut produced_staging: HashMap<BufferId, (E5PortLayout, usize, Arc<IoSurfaceHandle>)> = HashMap::new();
        let mut last_writer: HashMap<BufferId, usize> = HashMap::new();

        for (idx, item) in sub.iter_mut().enumerate() {
            let replay = item
                .state
                .as_any_mut()
                .downcast_mut::<AneReplayState>()
                .ok_or_else(|| Error::GraphOffload { reason: "unexpected GraphReplayState type for ANE".into() })?
                .inner
                .get_mut();
            if !replay.session_finished.load(Ordering::Acquire) {
                return Err(Error::GraphOffload {
                    reason: format!(
                        "AneCompiledGraph '{}' executed before GraphCompileSession::finish()",
                        item.graph.name()
                    ),
                });
            }
            for port in &mut replay.inputs {
                let buf = item.buffers.get(port.spec.slot).ok_or_else(|| Error::GraphOffload {
                    reason: format!(
                        "ANE input slot {} out of bounds for {} buffers",
                        port.spec.slot,
                        item.buffers.len()
                    ),
                })?;
                let sid = buf.storage_id();
                if let Some((prod_layout, prod_compact, prod_surface)) = produced_staging.get(&sid)
                    && port.can_forward_from(prod_layout, *prod_compact)
                {
                    if port.bind_forwarded_surface(prod_surface, &mut replay.encoded_in)? {
                        any_port_changed = true;
                    }
                } else {
                    if port.clear_forwarding(&mut replay.encoded_in)? {
                        any_port_changed = true;
                    }
                    if port.ensure_zero_copy_bound(buf, &mut replay.encoded_in)? {
                        any_port_changed = true;
                    }
                    port.upload_if_staged(buf)?;
                }
            }
            let out_buf = item.buffers.get(replay.output.spec.slot).ok_or_else(|| Error::GraphOffload {
                reason: format!(
                    "ANE output slot {} out of bounds for {} buffers",
                    replay.output.spec.slot,
                    item.buffers.len()
                ),
            })?;
            if replay.output.ensure_zero_copy_bound(out_buf, &mut replay.encoded_in)? {
                any_port_changed = true;
            }
            let out_sid = out_buf.storage_id();
            last_writer.insert(out_sid, idx);
            if let Some(staging) = &replay.output.staging {
                let compact_bytes = replay.output.spec.shape.iter().product::<usize>() * 2;
                produced_staging
                    .insert(out_sid, (replay.output.layout.clone(), compact_bytes, Arc::clone(&staging.surface)));
            } else {
                produced_staging.remove(&out_sid);
            }
            op_ids.push(replay.op.raw_id());
        }

        let stream_arc = match self.cached_streams.entry(op_ids) {
            std::collections::hash_map::Entry::Occupied(e) => Arc::clone(e.get()),
            std::collections::hash_map::Entry::Vacant(e) => Arc::clone(e.insert(SharedE5Stream::new()?)),
        };

        let all_encoded_here = !any_port_changed
            && stream_arc.lock().encoded
            && sub.iter_mut().all(|item| {
                item.state.as_any_mut().downcast_mut::<AneReplayState>().is_some_and(|r| {
                    r.inner.get_mut().encoded_in.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &stream_arc))
                })
            });

        if !all_encoded_here {
            for item in sub.iter_mut() {
                let replay =
                    item.state.as_any_mut().downcast_mut::<AneReplayState>().expect("checked above").inner.get_mut();
                replay.detach_from_stream()?;
            }
            let mut guard = stream_arc.lock();
            guard.reset_if_encoded()?;
            for item in sub.iter_mut() {
                let replay =
                    item.state.as_any_mut().downcast_mut::<AneReplayState>().expect("checked above").inner.get_mut();
                replay.op.prepare_for_encode()?;
                guard.stream.encode(&replay.op)?;
                guard.encoded = true;
                replay.encoded_in = Some(Arc::clone(&stream_arc));
            }
            guard.stream.prewire_in_use_allocations();
            guard.stream.execute_sync()?;
        } else {
            let mut guard = stream_arc.lock();
            guard.stream.execute_sync()?;
        }

        for (idx, item) in sub.iter_mut().enumerate() {
            let replay =
                item.state.as_any_mut().downcast_mut::<AneReplayState>().expect("checked above").inner.get_mut();
            let out_buf = item.buffers[replay.output.spec.slot];
            let out_sid = out_buf.storage_id();
            if last_writer.get(&out_sid).copied() == Some(idx)
                && replay.output.staging.is_some()
                && (item.output_observed_outside_batch || needed_by_later_subruns.contains(&out_sid))
            {
                replay.output.download_if_staged(out_buf)?;
            }
        }

        self.metrics.executions.fetch_add(sub.len(), Ordering::Relaxed);
        self.metrics.stream_submits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl GraphStreamExecutor for AneStreamExecutor {
    fn execute_batch(&mut self, items: &mut [GraphBatchItem<'_>]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        // Partition into maximal sub-runs where all intermediate handoffs stay
        // zero-copy on-chip inside one `e5rt_execution_stream` (either direct
        // `Float16` IOSurface-to-IOSurface or compatible staging-to-staging
        // surface forwarding).
        let mut start = 0usize;
        let mut written_zero_copy: HashSet<BufferId> = HashSet::new();
        let mut produced_staging: HashMap<BufferId, (E5PortLayout, usize)> = HashMap::new();

        for i in 0..items.len() {
            let needs_flush = {
                let item = &mut items[i];
                let replay = item
                    .state
                    .as_any_mut()
                    .downcast_mut::<AneReplayState>()
                    .ok_or_else(|| Error::GraphOffload { reason: "unexpected GraphReplayState type for ANE".into() })?
                    .inner
                    .get_mut();
                replay.inputs.iter().any(|port| {
                    item.buffers.get(port.spec.slot).is_some_and(|buf| {
                        let sid = buf.storage_id();
                        if let Some((prod_layout, prod_compact)) = produced_staging.get(&sid) {
                            !port.can_forward_from(prod_layout, *prod_compact)
                        } else {
                            port.staging.is_some() && written_zero_copy.contains(&sid)
                        }
                    })
                })
            };

            if needs_flush && i > start {
                let mut later_reads: HashSet<BufferId> = HashSet::new();
                for later in &mut items[i..] {
                    if let Some(r) = later.state.as_any_mut().downcast_mut::<AneReplayState>() {
                        for port in &r.inner.get_mut().inputs {
                            if let Some(buf) = later.buffers.get(port.spec.slot) {
                                later_reads.insert(buf.storage_id());
                            }
                        }
                    }
                }
                self.execute_zero_copy_subrun(&mut items[start..i], &later_reads)?;
                start = i;
                written_zero_copy.clear();
                produced_staging.clear();
            }

            let item = &mut items[i];
            let replay =
                item.state.as_any_mut().downcast_mut::<AneReplayState>().expect("checked above").inner.get_mut();
            if let Some(out_buf) = item.buffers.get(replay.output.spec.slot) {
                let sid = out_buf.storage_id();
                if replay.output.staging.is_some() {
                    let compact_bytes = replay.output.spec.shape.iter().product::<usize>() * 2;
                    produced_staging.insert(sid, (replay.output.layout.clone(), compact_bytes));
                    written_zero_copy.remove(&sid);
                } else {
                    written_zero_copy.insert(sid);
                    produced_staging.remove(&sid);
                }
            }
        }

        let empty_reads: HashSet<BufferId> = HashSet::new();
        self.execute_zero_copy_subrun(&mut items[start..], &empty_reads)
    }
}
