//! AMD GPU backend for Svod (KFD-direct, no HIP runtime).
//!
//! Compiled on all Unix hosts (the FFI is `cfg(unix)` — `nix`/KFD ioctls).
//! Availability is decided at runtime, not compile time: [`register`] installs
//! the `"AMD"` runtime device factory only when [`has_devices`] finds a
//! supported GPU, so a host with no `/dev/kfd` simply never opens hardware.
//!
//! Call [`register`] once at startup to register the `"AMD"` device class
//! (with alias `"HIP"`), runtime device factory (when an AMD GPU is present),
//! and BEAM codegen factory through Svod's open backend registries.
//!
//! # Hardware findings and open gates
//!
//! The HCQ port is pinned to Tinygrad `8c8b43de62515abe6c820b1de5aa26b30f48e43a`.
//! What the code cannot express on its own:
//!
//! - **User queues never flush HDP in-queue.** The CP's
//!   `GPU_HDP_FLUSH_REQ/DONE` handshake is one channel per bit, shared by
//!   every queue of every process (the kernel gives each of its rings a bit
//!   of its own; a user queue cannot know one), so concurrent requesters can
//!   wait forever. The host flushes HDP instead (`iface::Hdp`): through KFD's
//!   MMIO-remap page, else by reading back a VRAM word, as CLR does.
//!   gfx11 MEC firmware rejects the AMD barrier-value vendor AQL packet as an
//!   illegal opcode (probed), and barrier-AND is decrement-to-zero only, so
//!   no AQL packet there expresses a monotonic timeline wait.
//! - **Pending hardware gates**: multi-XCC AQL with XCC0 `PRED_EXEC`
//!   predication, two-GPU peer/sentinel validation, and near-capacity ring
//!   stress.
//! - **Open on gfx1151**: the merged tensor doctest binary under
//!   `SVOD_DEVICE=AMD:0` faults (`NotPresent` at offset 0 of a live
//!   `QueueGart` descriptor page) in a handful of random doctests per run,
//!   and passes with `--test-threads=1`; the unit suites do not show it. Its
//!   symptom matches the root PD clear race that `KfdIface::open` waits out.
//! - **Structural debt**: linked plans publish SDMA work on a plan-local
//!   timeline, so `AmdCopyQueue` must retain foreign finalizers; the wider
//!   fix is one per-device timeline signal as in Tinygrad's `HCQCompiled`.
//!   `AmdCopyQueue::drop` is unreachable today because the installed
//!   `SignalPool` holds the `AmdDeviceCore` while the core holds the pool.
//!   Cross-queue `opt_deps` wait narrowing in graph capture is deferred.
//! - AMD exposes no verified per-allocation peer-access query, so mixed-device
//!   plans stage through the host unless a target reports both directions.

pub mod codegen;
pub mod compile;
pub mod occupancy;
pub mod runtime;
pub mod sys;
pub mod topology;

/// Userspace AMD ("AM") driver — groundwork for a second [`iface::AmdIface`]
/// backend that drives the GPU's PCI BARs directly, bypassing the kernel
/// amdgpu/KFD driver. Not wired into [`AmdDevice`] yet (`SVOD_AMD_BACKEND`
/// accepts only `kfd`). The memory-manager submodules (`am::mm`) are pure
/// logic and unit-test without a GPU; the privileged bring-up targets the
/// gfx9.4.x SR-IOV VF. Compiled on all Unix hosts (no extra deps) so it's
/// always type-checked, linted, and tested.
#[cfg(unix)]
pub mod am;

#[cfg(unix)]
pub mod allocator;
#[cfg(unix)]
pub mod connector;
#[cfg(unix)]
pub mod device;
#[cfg(unix)]
pub mod graph;
#[cfg(unix)]
pub mod iface;
#[cfg(unix)]
pub mod kernarg;
#[cfg(unix)]
pub(crate) mod linked_plan;
#[cfg(all(test, unix))]
pub(crate) use linked_plan::AmdLinkedPlan;
#[cfg(unix)]
pub mod pmc;
#[cfg(unix)]
pub mod program;
#[cfg(unix)]
pub mod queue;
#[cfg(unix)]
pub mod regwrite;
#[cfg(unix)]
pub mod signal;
#[cfg(unix)]
pub mod sqtt;
#[cfg(unix)]
pub mod va_registry;

#[cfg(test)]
mod test;

use std::collections::HashSet;
use std::sync::{Arc, Once};

use svod_device::{DeviceClass, Error, Result};
use svod_dtype::{AmdArch, DType, DeviceSpec, ScalarDType};

#[cfg(unix)]
pub use allocator::AmdAllocator;
pub use codegen::{AmdTargetHooks, amd_extra_matcher, amd_renderer, tr};
pub use compile::{
    assemble_gcn, compile_ir_to_amd_asm, compile_ir_to_amd_object, compile_ir_to_amd_object_as, has_amdgpu_target,
};
#[cfg(unix)]
pub use device::{AmdDevice, AmdDeviceCore};
#[cfg(unix)]
pub use graph::AmdGraph;
#[cfg(unix)]
pub use iface::{AllocKind, AllocResult, AmdIface, KfdIface, QueueHandle, QueueTeardown, RingDesc};
#[cfg(unix)]
pub use kernarg::KernargArena;
#[cfg(unix)]
pub use program::AmdProgram;
#[cfg(unix)]
pub use queue::{AmdComputeQueue, AmdCopyQueue};
pub use runtime::{LocatedAmd, create_amd_codegen, create_amd_device};
#[cfg(unix)]
pub use signal::{AmdSignal, SignalPool, Timeline};
pub use topology::{AmdNode, enumerate, has_devices};
#[cfg(unix)]
pub use va_registry::AllocTag;

/// Canonical uppercase device family name for AMD GPUs.
pub const DEVICE_NAME: &str = "AMD";

/// Prefix used by [`queue_still_active_error`] so `setup_ring` callers can
/// reliably identify an unrecoverable active queue and poison the device.
#[cfg(unix)]
pub(crate) const QUEUE_STILL_ACTIVE_PREFIX: &str = "AMD queue still active: ";

/// Helper constructing an `Error::Backend { backend: "AMD", .. }`.
#[cfg(unix)]
pub(crate) fn amd_error(reason: impl Into<String>) -> Error {
    Error::Backend { backend: DEVICE_NAME, reason: reason.into() }
}

/// Helper constructing an AMD ioctl failure error.
#[cfg(unix)]
pub(crate) fn ioctl_error(ioctl: &'static str, errno: i32) -> Error {
    amd_error(format!("AMD ioctl {ioctl} failed (errno {errno})"))
}

/// Helper constructing an unrecoverable active-queue teardown failure.
#[cfg(unix)]
pub(crate) fn queue_still_active_error(queue_id: u32, cause: impl std::fmt::Display) -> Error {
    amd_error(format!(
        "{QUEUE_STILL_ACTIVE_PREFIX}queue {queue_id} remained active after setup rollback failed: {cause}"
    ))
}

/// Whether `error` reports a queue that stayed active after setup rollback failed.
#[cfg(unix)]
pub(crate) fn is_queue_still_active(error: &Error) -> bool {
    matches!(error, Error::Backend { backend: DEVICE_NAME, reason } if reason.starts_with(QUEUE_STILL_ACTIVE_PREFIX))
}

static REGISTERED: Once = Once::new();

fn common_amd_storage_dtypes() -> HashSet<ScalarDType> {
    use ScalarDType::*;
    [Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, BFloat16, Float32, Float64]
        .into_iter()
        .collect()
}

fn fp8_amd_storage_dtypes() -> HashSet<ScalarDType> {
    let mut ret = common_amd_storage_dtypes();
    ret.extend([ScalarDType::FP8E4M3, ScalarDType::FP8E5M2]);
    ret
}

fn require_amd_device_id(spec: &DeviceSpec) -> Result<usize> {
    if spec.base_type() != DEVICE_NAME {
        return Err(Error::DeviceUnavailable { reason: format!("AMD factory called with non-AMD spec: {spec}") });
    }
    spec.device_id()
        .ok_or_else(|| Error::DeviceUnavailable { reason: format!("AMD factory requires numeric device id: {spec}") })
}

/// Idempotently register the AMD backend with Svod's open registries:
/// - `svod_device::register_device_class` (`"AMD"`, alias `"HIP"`,
///   `max_buffers: Some(128)`, arch-aware FP8 storage dtype hook, `AmdAllocator`)
/// - `svod_runtime::DEVICE_FACTORIES.register_factory` (when a supported AMD GPU is present)
/// - `svod_runtime::DEVICE_FACTORIES.register_codegen_factory`
pub fn register() {
    REGISTERED.call_once(|| {
        svod_device::register_device_class(DeviceClass {
            name: DEVICE_NAME,
            aliases: &["HIP"],
            max_buffers: Some(128),
            parse_instance: None,
            create_allocator: Arc::new(|spec| {
                #[cfg(unix)]
                {
                    let device_id =
                        spec.device_id().ok_or_else(|| Error::InvalidDevice { device: spec.canonicalize() })?;
                    Ok(Arc::new(AmdAllocator::new(device_id)?))
                }
                #[cfg(not(unix))]
                {
                    let _ = spec;
                    Err(Error::DeviceUnavailable { reason: "AMD KFD backend requires Unix".into() })
                }
            }),
            use_buffer_pool: true,
            has_kernel_backend: true,
            supported_storage_dtypes: Some(Arc::new(|spec| {
                if let Some(device_id) = spec.device_id()
                    && let Ok(arch) = resolve_amd_arch_from_topology(device_id)
                    && (matches!(arch, AmdArch::Gfx942 | AmdArch::Gfx950) || arch.is_rdna4())
                {
                    fp8_amd_storage_dtypes()
                } else {
                    common_amd_storage_dtypes()
                }
            })),
            preferred_compute_dtype: Some(Arc::new(|_| DType::BFloat16)),
        });

        if has_devices() {
            svod_runtime::DEVICE_FACTORIES.register_factory(
                DEVICE_NAME,
                Arc::new(|spec, alloc_reg| {
                    let device_id = require_amd_device_id(spec)?;
                    let arch = resolve_amd_arch_from_topology(device_id)?;
                    create_amd_device(alloc_reg, device_id, arch)
                }),
            );
        }

        svod_runtime::DEVICE_FACTORIES.register_codegen_factory(
            DEVICE_NAME,
            Arc::new(|spec, target_arch, _compiler_key| {
                let device_id = require_amd_device_id(spec)?;
                let arch = target_arch.and_then(AmdArch::parse).ok_or_else(|| Error::DeviceUnavailable {
                    reason: match target_arch {
                        Some(raw) => format!("unrecognized AMD target architecture: {raw:?}"),
                        None => "AMD codegen initialization has no target architecture".into(),
                    },
                })?;
                create_amd_codegen(device_id, arch)
            }),
        );
        // SAFETY: `svod_amd_register_backend` is an exported `extern "C" fn()`
        // symbol in this crate with no parameters and idempotent registration behavior.
        unsafe {
            svod_runtime::DEVICE_FACTORIES.register_worker_init_symbol(DEVICE_NAME, "svod_amd_register_backend");
        }
    });
}

/// Exported C-ABI hook invoked by spawned BEAM workers via `dlsym` to register
/// the AMD backend before `main()` runs.
#[unsafe(no_mangle)]
pub extern "C" fn svod_amd_register_backend() {
    register();
}

#[cfg(target_os = "linux")]
extern "C" fn amd_beam_worker_init() {
    // Only register inside spawned BEAM worker processes so normal binaries never
    // probe `/dev/kfd` or KFD sysfs topology before `main()` under the loader lock.
    if std::env::var_os("SVOD_BEAM_WORKER_SOCKET").is_some_and(|v| !v.is_empty()) {
        register();
    }
}

/// On Linux, register the lazy AMD factories before `svod-tensor`'s BEAM worker
/// constructor (`.init_array.65535`) when running as a spawned worker so workers
/// see `"AMD"` even when the executable is not linked with `-rdynamic`.
#[cfg(target_os = "linux")]
#[used]
#[unsafe(link_section = ".init_array.65000")]
static AMD_BEAM_REGISTER: extern "C" fn() = amd_beam_worker_init;

/// Read the gfx arch of AMD device `device_id` from KFD topology.
pub fn resolve_amd_arch_from_topology(device_id: usize) -> Result<AmdArch> {
    let nodes = topology::enumerate();
    let node = nodes.get(device_id).ok_or_else(|| Error::DeviceUnavailable {
        reason: format!("AMD device_id {device_id} out of range; {} GPU node(s) present", nodes.len()),
    })?;
    AmdArch::from_gfx_target_version(node.gfx_target_version).ok_or_else(|| Error::DeviceUnavailable {
        reason: format!("unsupported gfx_target_version {} on AMD device {device_id}", node.gfx_target_version),
    })
}
