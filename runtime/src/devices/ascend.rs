//! Ascend device factory and CANN fatbin compiler.

use std::sync::Arc;

use svod_codegen::ascend::AscendRenderer;
use svod_device::Result;
use svod_device::ascend::{AscendDevice, AscendProgram};
use svod_device::device::{CompiledSpec, Compiler, Device, Program, ProgramSpec, Renderer, RuntimeFactory};
use svod_device::registry::DeviceRegistry;
use svod_dtype::{AscendArch, DeviceSpec};

use crate::ascend::compile::{AscendToolchain, ascend_flags};
use crate::object_cache::{CompilerIdentity, OBJECT_CACHE_SCHEMA, ObjectCache, ObjectCacheKey};

/// Create an `ASCEND:N` device. CANN supplies the exact SoC used by both the
/// fatbin project and the object-cache identity.
pub fn create_ascend_device(registry: &DeviceRegistry, device_id: usize) -> Result<Device> {
    let dev = AscendDevice::open(device_id)?;
    let spec = DeviceSpec::Ascend { device_id };
    let allocator = registry.get(&spec)?;
    let (renderer, compiler) = create_ascend_codegen_with_soc(device_id, dev.arch(), Some(dev.soc_name().to_string()))?;
    let runtime_dev = Arc::clone(&dev);
    let runtime: RuntimeFactory =
        Arc::new(move |compiled: &CompiledSpec| create_ascend_program(&runtime_dev, compiled));
    Ok(Device::new(spec, allocator, renderer, compiler, runtime))
}

pub fn create_ascend_program(dev: &Arc<AscendDevice>, compiled: &CompiledSpec) -> Result<Box<dyn Program>> {
    if compiled.bytes.is_empty() {
        return Err(svod_device::Error::Runtime {
            message: "Ascend RuntimeFactory: CompiledSpec has an empty fatbin".into(),
        });
    }
    Ok(Box::new(AscendProgram::load(Arc::clone(dev), compiled)?))
}

/// Construct Ascend renderer/compiler components without opening hardware.
pub fn create_ascend_codegen(device_id: usize, arch: AscendArch) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    let soc = AscendDevice::opened(device_id).map(|dev| dev.soc_name().to_string());
    create_ascend_codegen_with_soc(device_id, arch, soc)
}

/// BEAM workers reproduce the parent's exact opened-SoC identity through this
/// entry point; no CANN device API is called.
pub fn create_ascend_codegen_with_soc(
    device_id: usize,
    arch: AscendArch,
    soc_name: Option<String>,
) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    let device = DeviceSpec::Ascend { device_id };
    let cache = ObjectCache::from_env().map_err(runtime_as_device)?.map(Arc::new);
    let toolchain = AscendToolchain::discover(cache.as_deref()).map_err(runtime_as_device)?;
    let cube_target = svod_codegen::ascend::cube::CubeTarget::ascend_910b3();
    let toolchain_identity = toolchain.identity();
    let driver = std::env::var("SVOD_ASCEND_DRIVER_VERSION").ok();
    let cube_supported = soc_name.as_deref() == Some(cube_target.soc.as_str())
        && toolchain_identity.contains("CANN=9.1.0")
        && toolchain_identity.contains("15.0.5")
        && driver.as_deref() == Some(cube_target.driver.as_str());
    let mut renderer = AscendRenderer::for_device(device_id);
    if !cube_supported {
        renderer = renderer.with_cube(false);
    }
    let renderer = Arc::new(renderer);
    let identity = ascend_compiler_identity(arch, soc_name.as_deref(), &toolchain);
    let cache_key = identity.cache_key();
    let compiler = Arc::new(AscendCompiler { device, cache, toolchain, identity, cache_key, soc_name });
    Ok((renderer, compiler))
}

pub(crate) fn ascend_compiler_identity(
    arch: AscendArch,
    soc_name: Option<&str>,
    toolchain: &AscendToolchain,
) -> CompilerIdentity {
    CompilerIdentity {
        schema: OBJECT_CACHE_SCHEMA,
        backend: "ascend-cann-cmake".into(),
        target_architecture: format!("{arch}/dav-2201;soc={}", soc_name.unwrap_or("Ascend910B")),
        toolchain: toolchain.identity(),
        flags: ascend_flags(soc_name),
        // The argument handles are unchanged; the physical-plan version
        // identifies the generated kernel contract (block/tile loops, UB
        // tiles, synchronization) a cached fatbin was built for.
        abi: format!(
            "ascendc-kernel-args-v1;pointer-width={};native-scalar-widths;block-spmd-v1;physical-plan-v{}",
            std::mem::size_of::<usize>(),
            svod_codegen::ascend::plan::PHYSICAL_PLAN_VERSION
        ),
        object_format: "elf64-ascend-cann-fatbin-v1".into(),
    }
}

struct AscendCompiler {
    device: DeviceSpec,
    cache: Option<Arc<ObjectCache>>,
    toolchain: AscendToolchain,
    identity: CompilerIdentity,
    cache_key: String,
    soc_name: Option<String>,
}

impl Compiler for AscendCompiler {
    fn compile(&self, spec: &ProgramSpec) -> Result<CompiledSpec> {
        let mut source = spec.src.clone().into_bytes();
        source.extend_from_slice(format!("\0abi={:?}", spec.abi).as_bytes());
        if let Some(plan) = &spec.plan {
            let identity = &plan.identity;
            source.extend_from_slice(b"\0plan-backend=");
            source.extend_from_slice(identity.backend.as_str().as_bytes());
            source.extend_from_slice(b"\0plan-schema=");
            source.extend_from_slice(&identity.schema.to_le_bytes());
            source.extend_from_slice(b"\0plan-choices=");
            source.extend_from_slice(&identity.choices.0);
            source.extend_from_slice(b"\0plan-program=");
            source.extend_from_slice(&identity.planned_program.0);
            source.extend_from_slice(b"\0plan-launch=");
            source.extend_from_slice(&identity.launch.0);
        }
        let key = ObjectCacheKey::new(&source, self.identity.clone());
        let validate = |bytes: &[u8]| self.toolchain.validate(bytes, &spec.name);
        let produce = || self.toolchain.compile(&spec.src, self.soc_name.as_deref());
        let bytes = if let Some(cache) = &self.cache {
            cache.get_or_compile(&key, validate, produce)
        } else {
            produce().and_then(|bytes| validate(&bytes).map(|()| bytes))
        }
        .map_err(runtime_as_device)?;
        let mut compiled = CompiledSpec::from_bytes_for_device(
            spec.name.clone(),
            bytes,
            spec.ast.clone(),
            spec.abi.clone(),
            &self.device,
        )?;
        compiled.global_size = spec.global_size.clone();
        compiled.local_size = spec.local_size.clone();
        Ok(compiled)
    }

    fn cache_key(&self) -> &str {
        &self.cache_key
    }
}

fn runtime_as_device(error: crate::Error) -> svod_device::Error {
    svod_device::Error::Runtime { message: error.to_string() }
}

#[cfg(test)]
#[path = "../test/unit/ascend.rs"]
mod tests;
