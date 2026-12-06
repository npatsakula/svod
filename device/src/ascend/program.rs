use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::Arc;

use svod_dtype::{DType, ScalarDType};

use super::device::AscendDevice;
use super::sys::{AclError, AclrtArgsHandle, AclrtBinHandle, AclrtFuncHandle, AclrtParamHandle, Api};
use crate::device::{AbiParamDescriptor, AbiParamKind, CompiledSpec, Program};
use crate::{Error, Result};

const ASCEND_MAX_NUM_BLOCKS: usize = 65_535;

struct AscendBinary {
    dev: Arc<AscendDevice>,
    raw: AclrtBinHandle,
}

impl Drop for AscendBinary {
    fn drop(&mut self) {
        if let Err(error) = self.dev.unload(self.raw) {
            tracing::warn!(?error, "Ascend binary quarantined");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarArgument {
    Bool(u8),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaunchArgument {
    Pointer(usize),
    Scalar(ScalarArgument),
}

impl ScalarArgument {
    fn from_i64(name: &str, param: &AbiParamDescriptor, value: i64) -> Result<Self> {
        let DType::Scalar(dtype) = &param.dtype else {
            return Err(scalar_type_error(name, param, value));
        };
        let invalid = || scalar_type_error(name, param, value);
        let signed = |value: i64| value;
        let unsigned = |value: i64| u64::try_from(value).map_err(|_| invalid());
        Ok(match dtype {
            ScalarDType::Bool => match value {
                0 => Self::Bool(0),
                1 => Self::Bool(1),
                _ => return Err(invalid()),
            },
            ScalarDType::Int8 => Self::I8(i8::try_from(signed(value)).map_err(|_| invalid())?),
            ScalarDType::UInt8 => Self::U8(u8::try_from(unsigned(value)?).map_err(|_| invalid())?),
            ScalarDType::Int16 => Self::I16(i16::try_from(signed(value)).map_err(|_| invalid())?),
            ScalarDType::UInt16 => Self::U16(u16::try_from(unsigned(value)?).map_err(|_| invalid())?),
            ScalarDType::Int32 => Self::I32(i32::try_from(signed(value)).map_err(|_| invalid())?),
            ScalarDType::UInt32 => Self::U32(u32::try_from(unsigned(value)?).map_err(|_| invalid())?),
            ScalarDType::Int64 | ScalarDType::Index => Self::I64(value),
            ScalarDType::UInt64 => Self::U64(unsigned(value)?),
            ScalarDType::Float32 => {
                let converted = value as f32;
                let in_range = value < 0 || converted < 9_223_372_036_854_775_808.0f32;
                if !in_range || converted as i64 != value {
                    return Err(invalid());
                }
                Self::F32(converted.to_bits())
            }
            _ => return Err(invalid()),
        })
    }
}

fn scalar_type_error(name: &str, param: &AbiParamDescriptor, value: i64) -> Error {
    Error::ProgramAbiMismatch {
        reason: format!(
            "Ascend kernel {name} scalar {:?}={value} is invalid or does not fit {:?} without narrowing",
            param.name, param.dtype
        ),
    }
}

pub struct AscendProgram {
    dev: Arc<AscendDevice>,
    _binary: Arc<AscendBinary>,
    function: AclrtFuncHandle,
    name: String,
    abi: Vec<AbiParamDescriptor>,
    buffers: usize,
    vals: usize,
}

impl std::fmt::Debug for AscendProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AscendProgram")
            .field("name", &self.name)
            .field("buf_count", &self.buffers)
            .field("var_count", &self.vals)
            .finish_non_exhaustive()
    }
}

impl AscendProgram {
    pub fn load(dev: Arc<AscendDevice>, spec: &CompiledSpec) -> Result<Self> {
        Self::load_data(dev, &spec.bytes, &spec.name, &spec.abi)
    }

    pub fn load_data(dev: Arc<AscendDevice>, image: &[u8], name: &str, abi: &[AbiParamDescriptor]) -> Result<Self> {
        if image.is_empty() {
            return Err(Error::AscendProgram { kernel: name.into(), reason: "empty kernel binary".into() });
        }
        let (buffers, vals) = validate_abi(abi)?;
        let entry = CString::new(name).map_err(|_| Error::AscendProgram {
            kernel: name.into(),
            reason: "kernel name contains a NUL byte".into(),
        })?;
        let mut binary = AclrtBinHandle::NULL;
        dev.with_stream(|api, _| {
            // SAFETY: image is live for the call, options are absent, and the
            // output points to a live handle slot.
            unsafe { (api.binary_load_from_data)(image.as_ptr().cast(), image.len(), std::ptr::null(), &mut binary) }
                .check("aclrtBinaryLoadFromData")
        })?;
        let binary = Arc::new(AscendBinary { dev: Arc::clone(&dev), raw: binary });
        let function = get_function(&dev, binary.raw, &entry, name)?;
        Ok(Self { dev, _binary: binary, function, name: name.into(), abi: abi.to_vec(), buffers, vals })
    }

    pub fn load_file(dev: Arc<AscendDevice>, path: &Path, name: &str, abi: &[AbiParamDescriptor]) -> Result<Self> {
        let (buffers, vals) = validate_abi(abi)?;
        let entry = CString::new(name).map_err(|_| Error::AscendProgram {
            kernel: name.into(),
            reason: "kernel name contains a NUL byte".into(),
        })?;
        let path = path.to_str().ok_or_else(|| Error::AscendProgram {
            kernel: name.into(),
            reason: "binary path is not valid UTF-8".into(),
        })?;
        let path = CString::new(path).map_err(|_| Error::AscendProgram {
            kernel: name.into(),
            reason: "binary path contains a NUL byte".into(),
        })?;
        let mut binary = AclrtBinHandle::NULL;
        dev.with_stream(|api, _| {
            // SAFETY: path is NUL-terminated, options are absent, and the output
            // points to a live handle slot.
            unsafe { (api.binary_load_from_file)(path.as_ptr(), null_mut(), &mut binary) }
                .check("aclrtBinaryLoadFromFile")
        })?;
        let binary = Arc::new(AscendBinary { dev: Arc::clone(&dev), raw: binary });
        let function = get_function(&dev, binary.raw, &entry, name)?;
        Ok(Self { dev, _binary: binary, function, name: name.into(), abi: abi.to_vec(), buffers, vals })
    }

    pub(crate) fn arguments(&self, buffers: &[*mut u8], vals: &[i64]) -> Result<Vec<LaunchArgument>> {
        launch_arguments(&self.name, &self.abi, buffers, vals)
    }

    pub(crate) fn num_blocks(&self, global_size: Option<[usize; 3]>, local_size: Option<[usize; 3]>) -> Result<u32> {
        block_count(&self.name, global_size, local_size)
    }
}

pub(crate) fn launch_arguments(
    name: &str,
    abi: &[AbiParamDescriptor],
    buffers: &[*mut u8],
    vals: &[i64],
) -> Result<Vec<LaunchArgument>> {
    let expected_buffers = abi.iter().filter(|param| param.is_storage()).count();
    let expected_vals = abi.iter().filter(|param| param.is_scalar()).count();
    if buffers.len() != expected_buffers || vals.len() != expected_vals {
        return Err(Error::ProgramAbiMismatch {
            reason: format!(
                "Ascend kernel {name} expected {expected_buffers} buffers/{expected_vals} vars, got {}/{}",
                buffers.len(),
                vals.len()
            ),
        });
    }
    let mut buffers = buffers.iter();
    let mut vals = vals.iter();
    abi.iter()
        .map(|param| match param.kind {
            AbiParamKind::Storage(_) => Ok(LaunchArgument::Pointer(*buffers.next().expect("counted") as usize)),
            AbiParamKind::Scalar => {
                let value = *vals.next().expect("counted");
                Ok(LaunchArgument::Scalar(ScalarArgument::from_i64(name, param, value)?))
            }
            AbiParamKind::TensorMap(_) => unreachable!("tensor maps rejected at load"),
        })
        .collect()
}

pub(crate) fn block_count(name: &str, global_size: Option<[usize; 3]>, local_size: Option<[usize; 3]>) -> Result<u32> {
    let global = global_size.unwrap_or([1, 1, 1]);
    let local = local_size.unwrap_or([1, 1, 1]);
    if global[1..] != [1, 1] || local != [1, 1, 1] {
        return Err(Error::Runtime {
            message: format!(
                "Ascend kernel {name} requires global_size [numBlocks, 1, 1] and no/unit local_size, got {global:?}/{local:?}"
            ),
        });
    }
    if global[0] == 0 || global[0] > ASCEND_MAX_NUM_BLOCKS {
        return Err(Error::Runtime {
            message: format!("Ascend kernel {name} numBlocks {} is outside 1..={ASCEND_MAX_NUM_BLOCKS}", global[0]),
        });
    }
    Ok(global[0] as u32)
}

fn validate_abi(abi: &[AbiParamDescriptor]) -> Result<(usize, usize)> {
    let var_names: Vec<String> =
        abi.iter().filter(|param| param.is_scalar()).map(|param| param.name.clone().unwrap_or_default()).collect();
    let buffers = abi.iter().filter(|param| param.is_storage()).count();
    crate::device::validate_abi_descriptors_for_device(
        abi,
        buffers,
        &var_names,
        &svod_dtype::DeviceSpec::Ascend { device_id: 0 },
    )?;
    crate::device::reject_tensor_maps(abi, "Ascend")?;
    for param in abi.iter().filter(|param| param.is_storage()) {
        if param.kind != AbiParamKind::Storage(svod_dtype::AddrSpace::Global) || !supported_storage_dtype(&param.dtype)
        {
            return Err(Error::ProgramAbiMismatch {
                reason: format!("Ascend storage PARAM slot {} has an invalid address space or dtype", param.slot),
            });
        }
    }
    Ok((buffers, var_names.len()))
}

fn supported_storage_dtype(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Scalar(
            ScalarDType::Bool
                | ScalarDType::Int8
                | ScalarDType::UInt8
                | ScalarDType::Int16
                | ScalarDType::UInt16
                | ScalarDType::Int32
                | ScalarDType::UInt32
                | ScalarDType::Int64
                | ScalarDType::UInt64
                | ScalarDType::Float32
        )
    )
}

fn get_function(
    dev: &Arc<AscendDevice>,
    binary: AclrtBinHandle,
    entry: &CString,
    name: &str,
) -> Result<AclrtFuncHandle> {
    let mut function = AclrtFuncHandle::NULL;
    dev.with_stream(|api, _| {
        // SAFETY: live binary and NUL-terminated entry name; out-pointer to a
        // live function handle slot.
        unsafe { (api.binary_get_function)(binary, entry.as_ptr(), &mut function) }.check("aclrtBinaryGetFunction")
    })?;
    if function == AclrtFuncHandle::NULL {
        return Err(Error::AscendProgram {
            kernel: name.into(),
            reason: "CANN returned a null function handle".into(),
        });
    }
    Ok(function)
}

/// Append one native value; CANN copies it before this call returns.
unsafe fn append_native<T>(api: &Api, args: AclrtArgsHandle, value: &mut T, param: &mut AclrtParamHandle) -> AclError {
    unsafe { (api.kernel_args_append)(args, (value as *mut T).cast(), std::mem::size_of::<T>(), param) }
}

impl Program for AscendProgram {
    unsafe fn execute(
        &self,
        buffers: &[*mut u8],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        local_size: Option<[usize; 3]>,
        wait: bool,
    ) -> Result<()> {
        let arguments = self.arguments(buffers, vals)?;
        let blocks = self.num_blocks(global_size, local_size)?;
        self.dev.with_stream(|api, stream| {
            let mut args = AclrtArgsHandle::NULL;
            // SAFETY: live function handle and out-pointer to an argument handle.
            unsafe { (api.kernel_args_init)(self.function, &mut args) }.check("aclrtKernelArgsInit")?;
            for argument in arguments {
                let mut param_handle = AclrtParamHandle::NULL;
                match argument {
                    LaunchArgument::Pointer(mut value) => unsafe {
                        append_native(api, args, &mut value, &mut param_handle)
                    },
                    LaunchArgument::Scalar(mut value) => unsafe {
                        match &mut value {
                            ScalarArgument::Bool(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::I8(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::U8(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::I16(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::U16(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::I32(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::U32(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::I64(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::U64(value) => append_native(api, args, value, &mut param_handle),
                            ScalarArgument::F32(value) => append_native(api, args, value, &mut param_handle),
                        }
                    },
                }
                .check("aclrtKernelArgsAppend")?;
            }
            // SAFETY: arguments were appended in signature order.
            unsafe { (api.kernel_args_finalize)(args) }.check("aclrtKernelArgsFinalize")?;
            // SAFETY: live function, finalized arguments and device stream;
            // null config/reserve are the documented defaults. The caller owns
            // every bound buffer until completion through the execution plan.
            unsafe {
                (api.launch_kernel_with_config)(self.function, blocks, stream, null_mut(), args, null_mut::<c_void>())
            }
            .check("aclrtLaunchKernelWithConfig")?;
            if wait { self.dev.synchronize_on_stream(api) } else { Ok(()) }
        })
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
