//! A kernel module — a `ptxas` cubin loaded as is, or PTX text JIT-compiled
//! by the driver — dispatched with `cuLaunchKernel`; kernel arguments are
//! packed into one blob laid out by [`ClikeKernargLayout`] (8-byte device
//! pointers, 4-byte `i32` scalars, 128-byte tensor maps, ascending PARAM slot
//! order) and passed as `kernelParams`, a pointer to each one.

use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use object::elf::{ELFDATA2LSB, EM_CUDA, FileHeader64};
use object::read::elf::{ElfFile64, FileHeader};
use object::{LittleEndian, Object, ObjectSymbol, SymbolKind};
use smallvec::SmallVec;

use super::device::{CudaDevice, CudaEvent};
use super::sys::{Api, CUfunction, CUmodule, CUresult, CUstream, func_attribute, jit_option};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, CompiledSpec, Program};
use svod_device::hcq::ClikeKernargLayout;
use svod_device::profile::KernelResources;
use svod_device::{Error, Result};

const JIT_LOG_BYTES: usize = 16 << 10;

/// A loaded module, shared by the program and any graph that captured it so
/// the kernel outlives the program that loaded it.
pub(crate) struct CudaModule {
    dev: Arc<CudaDevice>,
    raw: CUmodule,
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if self.dev.enter().is_ok() {
            // SAFETY: the module this value loaded.
            unsafe { (self.dev.api().module_unload)(self.raw) };
        }
    }
}

/// Grid (blocks), block (threads) and dynamic shared bytes of one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
}

pub struct CudaProgram {
    dev: Arc<CudaDevice>,
    module: Arc<CudaModule>,
    function: CUfunction,
    name: String,
    layout: ClikeKernargLayout,
    max_threads_per_block: u32,
    num_regs: u32,
    shared_bytes: u32,
    /// Dynamic shared memory every launch passes; the module exports it (see
    /// [`super::DYNAMIC_SHARED_BYTES_SYMBOL`]) and the function is opted in.
    dynamic_shared_bytes: u32,
    local_bytes: u32,
    /// Block size of the latest launch, the occupancy query's input.
    last_block: AtomicU32,
}

impl std::fmt::Debug for CudaProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaProgram")
            .field("name", &self.name)
            .field("buf_count", &self.layout.globals)
            .field("var_count", &self.layout.vars)
            .field("num_regs", &self.num_regs)
            .field("shared_bytes", &self.shared_bytes)
            .field("dynamic_shared_bytes", &self.dynamic_shared_bytes)
            .finish_non_exhaustive()
    }
}

impl CudaProgram {
    /// Load `spec.bytes` — a cubin (ELF) or PTX text — and bind entry point
    /// `spec.name`.
    pub fn load(dev: Arc<CudaDevice>, spec: &CompiledSpec) -> Result<Self> {
        if is_cubin(&spec.bytes) {
            Self::load_cubin(dev, &spec.bytes, &spec.name, &spec.abi)
        } else {
            Self::load_ptx(dev, &spec.bytes, &spec.name, &spec.abi)
        }
    }

    /// JIT PTX text; the entry's `.param` list is checked against `abi` first.
    pub fn load_ptx(dev: Arc<CudaDevice>, ptx: &[u8], name: &str, abi: &[AbiParamDescriptor]) -> Result<Self> {
        let layout = validate_abi(&dev, name, abi)?;
        let jit_error = |cause: &str| cuda_jit_error(name, cause, "");
        if ptx.is_empty() {
            return Err(jit_error("empty PTX image"));
        }
        // The driver parses PTX as a NUL-terminated string.
        let image = CString::new(ptx).map_err(|_| jit_error("PTX text contains an interior NUL byte"))?;
        if let Ok(text) = std::str::from_utf8(ptx) {
            check_ptx_entry_abi(text, name, abi)?;
        }
        Self::load_image(dev, image.as_bytes_with_nul(), name, layout)
    }

    /// Load a cubin produced by `ptxas` for this device's architecture; the
    /// image is validated by [`validate_cubin`] before it reaches the driver.
    pub fn load_cubin(dev: Arc<CudaDevice>, cubin: &[u8], name: &str, abi: &[AbiParamDescriptor]) -> Result<Self> {
        let layout = validate_abi(&dev, name, abi)?;
        validate_cubin(cubin, name)?;
        Self::load_image(dev, cubin, name, layout)
    }

    fn load_image(dev: Arc<CudaDevice>, image: &[u8], name: &str, layout: ClikeKernargLayout) -> Result<Self> {
        let entry = CString::new(name).map_err(|_| cuda_jit_error(name, "kernel name contains a NUL byte", ""))?;
        let api = dev.enter()?;
        let mut error_log = vec![0 as c_char; JIT_LOG_BYTES];
        let mut info_log = vec![0 as c_char; JIT_LOG_BYTES];
        let mut options = [
            jit_option::ERROR_LOG_BUFFER,
            jit_option::ERROR_LOG_BUFFER_SIZE_BYTES,
            jit_option::INFO_LOG_BUFFER,
            jit_option::INFO_LOG_BUFFER_SIZE_BYTES,
        ];
        // Size options are passed by value in the pointer slot, per `cuda.h`.
        let mut values: [*mut c_void; 4] = [
            error_log.as_mut_ptr().cast(),
            JIT_LOG_BYTES as *mut c_void,
            info_log.as_mut_ptr().cast(),
            JIT_LOG_BYTES as *mut c_void,
        ];
        let mut raw = CUmodule::NULL;
        // SAFETY: the option arrays are the same length; the log buffers
        // outlive the call; the image is a complete cubin or NUL-terminated
        // PTX, which is how the driver tells them apart.
        let result = unsafe {
            (api.module_load_data_ex)(
                &mut raw,
                image.as_ptr().cast(),
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        let log_text = |log: &[c_char]| -> String {
            let bytes: Vec<u8> = log.iter().take_while(|byte| **byte != 0).map(|byte| *byte as u8).collect();
            String::from_utf8_lossy(&bytes).trim().to_string()
        };
        if result != CUresult::SUCCESS {
            let (code, message) = result.describe();
            return Err(cuda_jit_error(name, &format!("{code}: {message}"), &log_text(&error_log)));
        }
        let module = Arc::new(CudaModule { dev: Arc::clone(&dev), raw });
        let info = log_text(&info_log);
        if !info.is_empty() {
            tracing::debug!(kernel = name, info, "module load log");
        }

        let mut function = CUfunction::NULL;
        // SAFETY: a live module and a NUL-terminated entry name.
        unsafe { (api.module_get_function)(&mut function, raw, entry.as_ptr()) }
            .check("cuModuleGetFunction")
            .map_err(|error| cuda_jit_error(name, &format!("no entry point: {error}"), ""))?;
        let attribute = |id: i32| -> Result<u32> {
            let mut value: c_int = 0;
            // SAFETY: out-pointer to a live integer.
            unsafe { (api.func_get_attribute)(&mut value, id, function) }.check("cuFuncGetAttribute")?;
            Ok(u32::try_from(value).unwrap_or(0))
        };
        let shared_bytes = attribute(func_attribute::SHARED_SIZE_BYTES)?;
        let dynamic_shared_bytes = exported_dynamic_shared_bytes(api, raw, name)?;
        if dynamic_shared_bytes > 0 {
            let limit = dev.limits().shared_per_block_optin;
            if u64::from(shared_bytes) + u64::from(dynamic_shared_bytes) > u64::from(limit) {
                return Err(Error::Backend {
                    backend: "CUDA",
                    reason: format!(
                        "CUDA kernel {name:?} needs {shared_bytes} static + {dynamic_shared_bytes} dynamic bytes of \
                         shared memory, above the device's {limit}-byte per-block opt-in limit"
                    ),
                });
            }
            // SAFETY: a live function; the value is within the opt-in limit.
            unsafe {
                (api.func_set_attribute)(
                    function,
                    func_attribute::MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dynamic_shared_bytes as c_int,
                )
            }
            .check("cuFuncSetAttribute")?;
        }
        Ok(Self {
            max_threads_per_block: attribute(func_attribute::MAX_THREADS_PER_BLOCK)?,
            num_regs: attribute(func_attribute::NUM_REGS)?,
            shared_bytes,
            dynamic_shared_bytes,
            local_bytes: attribute(func_attribute::LOCAL_SIZE_BYTES)?,
            dev,
            module,
            function,
            name: name.to_string(),
            layout,
            last_block: AtomicU32::new(0),
        })
    }

    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.dev
    }

    pub(crate) fn module(&self) -> &Arc<CudaModule> {
        &self.module
    }

    pub(crate) fn function(&self) -> CUfunction {
        self.function
    }

    pub fn layout(&self) -> &ClikeKernargLayout {
        &self.layout
    }

    /// `global_size` is the grid in blocks and `local_size` the block in
    /// threads (the work-group convention AMD and Metal use); `None` is one.
    pub fn launch_dims(&self, global_size: Option<[usize; 3]>, local_size: Option<[usize; 3]>) -> Result<Launch> {
        let dims = |what: &str, size: [usize; 3]| -> Result<[u32; 3]> {
            let mut out = [1u32; 3];
            for (dst, dim) in out.iter_mut().zip(size) {
                *dst = u32::try_from(dim).ok().filter(|dim| *dim > 0).ok_or_else(|| Error::Runtime {
                    message: format!("CUDA kernel '{}' {what} {size:?} is not a positive 32-bit size", self.name),
                })?;
            }
            Ok(out)
        };
        let grid = dims("grid", global_size.unwrap_or([1, 1, 1]))?;
        let block = dims("block", local_size.unwrap_or([1, 1, 1]))?;
        let threads = block.iter().try_fold(1u32, |acc, dim| acc.checked_mul(*dim)).unwrap_or(u32::MAX);
        if threads > self.max_threads_per_block {
            return Err(Error::Runtime {
                message: format!(
                    "CUDA kernel '{}' block {block:?} ({threads} threads) exceeds its maxThreadsPerBlock {} \
                     (numRegs {}, sharedSizeBytes {}, localSizeBytes {})",
                    self.name, self.max_threads_per_block, self.num_regs, self.shared_bytes, self.local_bytes
                ),
            });
        }
        Ok(Launch { grid, block, dynamic_shared_bytes: self.dynamic_shared_bytes })
    }

    /// Pack `buffers`/`vals` into a fresh kernarg blob.
    pub(crate) fn pack(&self, buffers: &[u64], vals: &[i64]) -> Result<Vec<u8>> {
        let mut blob = vec![0u8; self.layout.packed_size()];
        let api = self.dev.enter()?;
        super::tensor_map::pack(api, &self.layout, &mut blob, buffers, vals).map_err(|error| match error {
            Error::ProgramAbiMismatch { reason } => {
                Error::ProgramAbiMismatch { reason: format!("kernel {}: {reason}", self.name) }
            }
            other => other,
        })?;
        Ok(blob)
    }

    /// Launch on `stream`; asynchronous.
    ///
    /// # Safety
    ///
    /// Same contract as [`Program::execute`].
    pub(crate) unsafe fn launch(
        &self,
        stream: CUstream,
        buffers: &[u64],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        local_size: Option<[usize; 3]>,
    ) -> Result<()> {
        let mut blob = self.pack(buffers, vals)?;
        let launch = self.launch_dims(global_size, local_size)?;
        let api = self.dev.enter()?;
        let mut params = kernel_params(&self.layout, &mut blob);
        let [gx, gy, gz] = launch.grid;
        let [bx, by, bz] = launch.block;
        // SAFETY: one pointer per kernel parameter, each to its packed bytes
        // in a live local; the caller guarantees the buffer addresses.
        let result = unsafe {
            (api.launch_kernel)(
                self.function,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                launch.dynamic_shared_bytes,
                stream,
                params.as_mut_ptr(),
                null_mut(),
            )
        };
        self.dev.check(result, "cuLaunchKernel")?;
        self.last_block.store(bx * by * bz, Ordering::Relaxed);
        Ok(())
    }

    /// Resident blocks per SM for `block_threads`-sized blocks
    /// (`cuOccupancyMaxActiveBlocksPerMultiprocessor`).
    pub fn max_active_blocks_per_sm(&self, block_threads: u32) -> Result<u32> {
        let api = self.dev.enter()?;
        let mut blocks: c_int = 0;
        // SAFETY: out-pointer to a live integer; the function is live.
        unsafe {
            (api.occupancy_max_active_blocks_per_multiprocessor)(
                &mut blocks,
                self.function,
                block_threads as c_int,
                self.dynamic_shared_bytes as usize,
            )
        }
        .check("cuOccupancyMaxActiveBlocksPerMultiprocessor")?;
        Ok(u32::try_from(blocks).unwrap_or(0))
    }
}

/// The `u32` a module exports under [`super::DYNAMIC_SHARED_BYTES_SYMBOL`],
/// or 0 when its shared memory is all static.
fn exported_dynamic_shared_bytes(api: &Api, module: CUmodule, kernel: &str) -> Result<u32> {
    let symbol = CString::new(super::DYNAMIC_SHARED_BYTES_SYMBOL).expect("symbol has no NUL");
    let (mut address, mut size) = (0, 0usize);
    // SAFETY: out-pointers to live locals; a live module and a NUL-terminated name.
    let result = unsafe { (api.module_get_global)(&mut address, &mut size, module, symbol.as_ptr()) };
    if result == CUresult::NOT_FOUND {
        return Ok(0);
    }
    result.check("cuModuleGetGlobal")?;
    let mut bytes = [0u8; 4];
    if size != bytes.len() {
        return Err(cuda_jit_error(kernel, &format!("{symbol:?} is {size} bytes, not a u32"), ""));
    }
    // SAFETY: copies the 4-byte global into a 4-byte local.
    unsafe { (api.memcpy_dtoh)(bytes.as_mut_ptr().cast(), address, bytes.len()) }.check("cuMemcpyDtoH")?;
    Ok(u32::from_le_bytes(bytes))
}

/// The kernarg layout of `abi`, once the descriptors pass the shared checks
/// and `dev` can access the tensor maps it takes.
fn validate_abi(dev: &CudaDevice, name: &str, abi: &[AbiParamDescriptor]) -> Result<ClikeKernargLayout> {
    let var_names: Vec<String> =
        abi.iter().filter(|param| param.is_scalar()).map(|param| param.name.clone().unwrap_or_default()).collect();
    let buffers = abi.iter().filter(|param| param.is_storage()).count();
    svod_device::device::validate_abi_descriptors(abi, buffers, &var_names)?;
    if !dev.limits().tensor_map_access && abi.iter().any(|param| matches!(param.kind, AbiParamKind::TensorMap(_))) {
        return Err(Error::TensorMapUnsupportedDevice { kernel: name.into(), device: dev.name().into() });
    }
    ClikeKernargLayout::from_abi(abi)
}

/// Does `image` start like an ELF (a cubin) rather than PTX text?
pub fn is_cubin(image: &[u8]) -> bool {
    image.starts_with(&object::elf::ELFMAG)
}

/// Check a cubin before it reaches the driver, on cached and fresh bytes
/// alike: a little-endian ELF64 for `EM_CUDA` that defines `entry` as code.
/// The compute capability is not readable here (the `e_flags` encoding
/// changes between toolkits); the compiler keys its cache on it and the
/// driver rejects a mismatch at load.
pub fn validate_cubin(cubin: &[u8], entry: &str) -> Result<()> {
    let reject = |cause: String| Err(cuda_jit_error(entry, &cause, ""));
    let header = match FileHeader64::<LittleEndian>::parse(cubin) {
        Ok(header) => header,
        Err(error) => return reject(format!("cubin is not an ELF64 image: {error}")),
    };
    if header.e_ident().data != ELFDATA2LSB {
        return reject("cubin is not little-endian".into());
    }
    let machine = header.e_machine(LittleEndian);
    if machine != EM_CUDA {
        return reject(format!("cubin e_machine is {machine}, not EM_CUDA ({EM_CUDA})"));
    }
    let file = match ElfFile64::<LittleEndian>::parse(cubin) {
        Ok(file) => file,
        Err(error) => return reject(format!("cubin sections are unreadable: {error}")),
    };
    let defined = file
        .symbols()
        .any(|symbol| symbol.name() == Ok(entry) && symbol.is_definition() && symbol.kind() == SymbolKind::Text);
    if !defined {
        return reject(format!("cubin has no entry {entry:?}"));
    }
    Ok(())
}

/// `check_entry_params` on the entry of `ptx`, when the text declares one:
/// the guard the PTX loader applies, exposed so a compiler that assembles
/// PTX to a cubin (whose parameter list is not readable) can apply it first.
pub fn check_ptx_entry_abi(ptx: &str, entry: &str, abi: &[AbiParamDescriptor]) -> Result<()> {
    match ptx_entry_params(ptx, entry) {
        Some(params) => check_entry_params(entry, &params, abi),
        None => Ok(()),
    }
}

/// The driver copies each argument from its packed bytes (8-byte buffers,
/// 4-byte scalars, 128-byte tensor maps) at the size the entry declares, so
/// the entry must declare exactly those footprints — a tensor map as a
/// 64-aligned 128-byte array; the driver checks none of it and a wider
/// parameter is read past its bytes. A parameter of a type this parser cannot
/// size passes, except where a tensor map belongs.
fn check_entry_params(name: &str, params: &[(String, PtxParam)], abi: &[AbiParamDescriptor]) -> Result<()> {
    let mismatch = |reason: String| Err(Error::ProgramAbiMismatch { reason: format!("kernel {name}: {reason}") });
    if params.len() != abi.len() {
        return mismatch(format!("PTX entry declares {} parameters, the ABI describes {}", params.len(), abi.len()));
    }
    for (index, ((param, actual), descriptor)) in params.iter().zip(abi).enumerate() {
        let expected = match descriptor.kind {
            AbiParamKind::Storage(_) => PtxParam::Scalar(8),
            AbiParamKind::Scalar => PtxParam::Scalar(4),
            AbiParamKind::TensorMap(_) => {
                PtxParam::Array { align: Some(svod_ir::TensorMap::ALIGN), bytes: svod_ir::TensorMap::BYTES }
            }
        };
        let unsized_scalar = *actual == PtxParam::Unknown && matches!(expected, PtxParam::Scalar(_));
        if *actual != expected && !unsized_scalar {
            return mismatch(format!(
                "PTX parameter {index} ({param}) is {actual}, the ABI slot {} needs {expected}",
                descriptor.slot
            ));
        }
    }
    Ok(())
}

/// The footprint of one PTX `.param`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PtxParam {
    /// A scalar of this many bytes.
    Scalar(usize),
    /// A by-value array (`.align A .b8 x[N]`) of `bytes` bytes.
    Array { align: Option<usize>, bytes: usize },
    /// A type this parser does not size.
    Unknown,
}

impl std::fmt::Display for PtxParam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(bytes) => write!(f, "{bytes} bytes wide"),
            Self::Array { align: Some(align), bytes } => write!(f, "a {bytes}-byte array aligned to {align}"),
            Self::Array { align: None, bytes } => write!(f, "a {bytes}-byte array"),
            Self::Unknown => write!(f, "of an unknown size"),
        }
    }
}

/// `(name, footprint)` of every `.param` of PTX entry `entry`, or `None` when
/// the module declares no such entry. Accepts `.visible`/`.weak` prefixes and
/// multi-line lists.
pub(crate) fn ptx_entry_params(ptx: &str, entry: &str) -> Option<Vec<(String, PtxParam)>> {
    let list = ptx.match_indices(".entry ").find_map(|(at, directive)| {
        let after = ptx[at + directive.len()..].trim_start().strip_prefix(entry)?.trim_start().strip_prefix('(')?;
        after.split_once(')').map(|(list, _)| list)
    })?;
    let width = |ty: &str| -> Option<usize> {
        let bits = ty.strip_prefix('.')?.trim_start_matches(['u', 's', 'b', 'f']);
        (ty.len() == bits.len() + 2).then(|| bits.parse::<usize>().ok().map(|bits| bits / 8)).flatten()
    };
    let params = list
        .split(',')
        .map(str::split_whitespace)
        .filter_map(|mut tokens| {
            tokens.next().filter(|token| *token == ".param")?;
            let tokens: Vec<&str> = tokens.collect();
            let element = tokens.iter().find_map(|token| width(token));
            let (name, param) = match tokens.last()?.split_once('[') {
                Some((name, count)) => {
                    let count = count.strip_suffix(']').and_then(|count| count.parse::<usize>().ok());
                    let align =
                        tokens.windows(2).find(|pair| pair[0] == ".align").and_then(|pair| pair[1].parse().ok());
                    let param = element.zip(count).map_or(PtxParam::Unknown, |(element, count)| PtxParam::Array {
                        align,
                        bytes: element * count,
                    });
                    (name, param)
                }
                None => (*tokens.last()?, element.map_or(PtxParam::Unknown, PtxParam::Scalar)),
            };
            Some((name.to_string(), param))
        })
        .collect();
    Some(params)
}

/// The `cuLaunchKernel` / kernel-node `kernelParams` of a blob `layout`
/// packed: a pointer to each argument's bytes. The driver places every
/// argument in the parameter space itself, at its alignment relative to an
/// arch-specific base (0x210 on sm_90), so a 64-aligned tensor map sits at a
/// blob offset no packed `extra` buffer could know (48 after one pointer on
/// sm_90, not 64).
pub(crate) fn kernel_params(layout: &ClikeKernargLayout, blob: &mut [u8]) -> SmallVec<[*mut c_void; 8]> {
    layout.offsets().map(|offset| blob[offset..].as_mut_ptr().cast()).collect()
}

impl Program for CudaProgram {
    unsafe fn execute(
        &self,
        buffers: &[u64],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        local_size: Option<[usize; 3]>,
        wait: bool,
    ) -> Result<()> {
        let lane = self.dev.dispatch_lane();
        self.dev.order_launch(lane)?;
        // Fire-and-forget dispatches have no owner to publish a token: the
        // lane stays flagged and every scoped host wait drains it.
        lane.mark_unpublished();
        // SAFETY: forwarded contract.
        unsafe { self.launch(lane.raw(), buffers, vals, global_size, local_size) }?;
        if wait { self.dev.synchronize_lane(lane) } else { Ok(()) }
    }

    /// The run is warm: two events on the stream bracket the launch, and
    /// nothing flushes the caches the stream's earlier work left.
    unsafe fn execute_timed(
        &self,
        buffers: &[u64],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        local_size: Option<[usize; 3]>,
    ) -> Result<Option<std::time::Duration>> {
        let lane = self.dev.dispatch_lane();
        self.dev.order_launch(lane)?;
        let stream = lane.raw();
        let start = CudaEvent::new(Arc::clone(&self.dev), true)?;
        let end = CudaEvent::new(Arc::clone(&self.dev), true)?;
        start.record(stream)?;
        // SAFETY: forwarded contract.
        unsafe { self.launch(stream, buffers, vals, global_size, local_size) }?;
        end.record(stream)?;
        end.wait(0)?;
        let ms = end.elapsed_ms_since(start.raw())?;
        Ok(Some(std::time::Duration::from_secs_f64(f64::from(ms.max(0.0)) * 1e-3)))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn owns_storage(&self, storage: &dyn svod_device::allocator::Storage) -> bool {
        storage
            .as_any()
            .downcast_ref::<super::allocator::CudaStorage>()
            .is_some_and(|cuda| Arc::ptr_eq(cuda.device(), &self.dev))
    }

    fn new_exec_context(&self) -> Result<Option<Box<dyn svod_device::device::PlanContext>>> {
        Ok(Some(Box::new(super::sync::CudaPlanCtx::new(Arc::clone(&self.dev))?)))
    }

    /// Static function attributes; occupancy is the driver's resident-block
    /// count for the latest launch's block size (the kernel's maximum before
    /// any launch) over the SM's thread capacity.
    fn resource_usage(&self) -> Option<KernelResources> {
        let limits = self.dev.limits();
        let block = match self.last_block.load(Ordering::Relaxed) {
            0 => self.max_threads_per_block,
            block => block,
        };
        let occupancy = self
            .max_active_blocks_per_sm(block)
            .ok()
            .filter(|_| limits.max_threads_per_sm > 0)
            .map(|blocks| ((blocks * block) as f32 / limits.max_threads_per_sm as f32).min(1.0));
        Some(KernelResources {
            vgprs: Some(self.num_regs),
            agprs: None,
            sgprs: None,
            lds_bytes: self.shared_bytes + self.dynamic_shared_bytes,
            scratch_bytes: Some(self.local_bytes),
            wave_size: limits.warp_size,
            occupancy,
        })
    }
}

fn cuda_jit_error(kernel: &str, cause: &str, log: &str) -> Error {
    let reason = if log.is_empty() {
        format!("CUDA JIT of kernel {kernel:?} failed: {cause}")
    } else {
        format!("CUDA JIT of kernel {kernel:?} failed: {cause}\n{log}")
    };
    Error::Backend { backend: "CUDA", reason }
}
