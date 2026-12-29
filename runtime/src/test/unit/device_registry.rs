use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_device::device::{CompiledSpec, Compiler, Device, Program, ProgramSpec, Renderer};
use svod_device::registry::DeviceRegistry;
use svod_dtype::DeviceSpec;
use svod_ir::UOp;

use crate::Error;
use crate::device_registry::DeviceFactoryRegistry;

struct StubRenderer(DeviceSpec);

impl Renderer for StubRenderer {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> svod_device::Result<ProgramSpec> {
        Ok(ProgramSpec::new(name.unwrap_or("stub").to_string(), String::new(), self.0, ast.clone()))
    }

    fn device(&self) -> &DeviceSpec {
        &self.0
    }

    fn supported_ops(&self) -> svod_ir::RendererOps {
        svod_ir::RendererOps::all()
    }
}

struct StubCompiler(&'static str);

impl Compiler for StubCompiler {
    fn compile(&self, spec: &ProgramSpec) -> svod_device::Result<CompiledSpec> {
        CompiledSpec::from_bytes(spec.name.clone(), vec![1], spec.ast.clone(), spec.abi.clone())
    }

    fn cache_key(&self) -> &str {
        self.0
    }
}

struct StubProgram;

impl Program for StubProgram {
    unsafe fn execute(
        &self,
        _buffers: &[u64],
        _vals: &[i64],
        _global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        _wait: bool,
    ) -> svod_device::Result<()> {
        Ok(())
    }

    fn name(&self) -> &str {
        "stub"
    }
}

fn stub_device(spec: &DeviceSpec, alloc_reg: &DeviceRegistry) -> svod_device::Result<Device> {
    let allocator = alloc_reg.get(&DeviceSpec::cpu())?;
    Ok(Device::new(
        *spec,
        allocator,
        Arc::new(StubRenderer(*spec)),
        Arc::new(StubCompiler("stub:v1")),
        Arc::new(|_| Ok(Box::new(StubProgram))),
    ))
}

#[test]
fn registry_starts_empty_and_registers_custom_device_and_codegen_factories() {
    let alloc_reg = DeviceRegistry::new();
    let factories = DeviceFactoryRegistry::new();

    // `svod-runtime` ships with zero built-in device backends.
    assert!(!factories.has_factory("CPU"));
    assert!(!factories.has_factory("STUB_ACCEL"));

    // Unregistered device returns typed UnsupportedDevice error.
    let stub0 = DeviceSpec::indexed("STUB_ACCEL", 0);
    let err = factories.device(&stub0, &alloc_reg).err().expect("expected UnsupportedDevice");
    assert!(matches!(err, Error::UnsupportedDevice { ref device } if device == "STUB_ACCEL"), "{err:?}");

    let err = factories.codegen(&stub0, None, "key").err().expect("expected UnsupportedDevice");
    assert!(matches!(err, Error::UnsupportedDevice { ref device } if device == "STUB_ACCEL"), "{err:?}");

    // Registering a custom device factory makes it resolvable and cached per spec.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    factories.register_factory(
        "stub_accel",
        Arc::new(move |spec, reg| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            stub_device(spec, reg)
        }),
    );
    assert!(factories.has_factory("STUB_ACCEL"));

    let d1 = factories.device(&stub0, &alloc_reg).expect("custom device resolves");
    let d2 = factories.device(&stub0, &alloc_reg).expect("cached custom device");
    assert!(Arc::ptr_eq(&d1, &d2));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Re-registering drops cached entries for that family.
    factories.register_factory("STUB_ACCEL", Arc::new(stub_device));
    let d3 = factories.device(&stub0, &alloc_reg).expect("re-registered custom device");
    assert!(!Arc::ptr_eq(&d1, &d3));

    // Registering a custom codegen factory works through the same API and receives opaque target_arch.
    let seen_arch = Arc::new(parking_lot::Mutex::new(None::<String>));
    let seen_arch_ref = Arc::clone(&seen_arch);
    factories.register_codegen_factory(
        "stub_accel",
        Arc::new(move |spec, arch, _| {
            *seen_arch_ref.lock() = arch.map(str::to_string);
            Ok((Arc::new(StubRenderer(*spec)), Arc::new(StubCompiler("stub:v3"))))
        }),
    );
    let (_ren, comp) = factories.codegen(&stub0, Some("stub_v3"), "ignored").expect("custom codegen resolves");
    assert_eq!(comp.cache_key(), "stub:v3");
    assert_eq!(seen_arch.lock().as_deref(), Some("stub_v3"));
}

#[test]
fn object_cache_schema_stays_compatible_across_device_id_migration() {
    assert_eq!(
        crate::object_cache::OBJECT_CACHE_SCHEMA,
        1,
        "OBJECT_CACHE_SCHEMA must not be bumped by DeviceId migration"
    );
}
