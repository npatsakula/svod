use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use test_case::test_case;

use crate::{DeviceId, DeviceSpec};

#[test]
fn canonical_strings_and_accessors() {
    assert_eq!(DeviceSpec::cpu().canonical(), "CPU:0");
    assert_eq!(DeviceSpec::cpu().base_type(), "CPU");
    assert_eq!(DeviceSpec::cpu().instance(), Some("0"));
    assert_eq!(DeviceSpec::cpu().device_id(), Some(0));
    assert!(DeviceSpec::cpu().is_cpu());
    assert!(!DeviceSpec::cpu().is_disk());
    assert_eq!(DeviceSpec::cpu_node(0), DeviceSpec::cpu());
    assert_eq!(DeviceSpec::cpu_node(2).canonical(), "CPU:2");
    assert_eq!(DeviceSpec::cpu_node(2).device_id(), Some(2));

    assert_eq!(DeviceSpec::cuda(0).canonical(), "CUDA:0");
    assert_eq!(DeviceSpec::cuda(0).base_type(), "CUDA");
    assert_eq!(DeviceSpec::cuda(0).instance(), Some("0"));
    assert_eq!(DeviceSpec::cuda(0).device_id(), Some(0));

    assert_eq!(DeviceSpec::cuda(2).canonical(), "CUDA:2");
    assert_eq!(DeviceSpec::cuda(2).device_id(), Some(2));

    assert_eq!(DeviceSpec::amd(0).canonical(), "AMD:0");
    assert_eq!(DeviceSpec::amd(3).canonical(), "AMD:3");
    assert_eq!(DeviceSpec::amd(3).base_type(), "AMD");
    assert_eq!(DeviceSpec::amd(3).device_id(), Some(3));

    assert_eq!(DeviceSpec::metal(0).canonical(), "Metal:0");
    assert_eq!(DeviceSpec::metal(1).canonical(), "Metal:1");
    assert_eq!(DeviceSpec::metal(1).base_type(), "METAL");
    assert_eq!(DeviceSpec::metal(1).device_id(), Some(1));

    assert_eq!(DeviceSpec::webgpu().canonical(), "WebGPU");
    assert_eq!(DeviceSpec::webgpu().base_type(), "WEBGPU");
    assert_eq!(DeviceSpec::webgpu().device_id(), None);

    let disk = DeviceSpec::disk("Data/MixedCase/日本.bin");
    assert_eq!(disk.canonical(), "DISK:Data/MixedCase/日本.bin");
    assert_eq!(disk.base_type(), "DISK");
    assert!(disk.is_disk());
    assert_eq!(disk.device_id(), None);
    assert_eq!(disk.disk_path(), Some(Path::new("Data/MixedCase/日本.bin")));

    let ane = DeviceId::indexed("ane", 0);
    assert_eq!(ane.canonical(), "ANE:0");
    assert_eq!(ane.base_type(), "ANE");
    assert_eq!(ane.device_id(), Some(0));
    assert_eq!(ane, DeviceId::indexed("ANE", 0));

    let custom = DeviceId::named("mynpu", "Core/A");
    assert_eq!(custom.canonical(), "MYNPU:Core/A");
    assert_eq!(custom.base_type(), "MYNPU");
    assert_eq!(custom.instance(), Some("Core/A"));
    assert_eq!(custom.device_id(), None);
}

#[test]
fn interning_deduplicates_pointer_identity() {
    let a = DeviceId::indexed("CUDA", 0);
    let b = DeviceId::cuda(0);
    assert_eq!(a, b);
    assert!(std::ptr::eq(a.0, b.0));

    let c1 = DeviceId::indexed("CUSTOM_NPU", 7);
    let c2 = DeviceId::from_canonical("custom_npu:7").unwrap();
    assert_eq!(c1, c2);
    assert!(std::ptr::eq(c1.0, c2.0));

    let cpu_singleton = DeviceId::singleton("CPU");
    assert_eq!(cpu_singleton, DeviceId::cpu());
    assert!(std::ptr::eq(cpu_singleton.0, DeviceId::cpu().0));
    assert_eq!(DeviceId::singleton("cpu"), DeviceId::cpu());
}

/// Cross-process hash stability invariant: `DeviceId::hash` must depend ONLY on
/// canonical `(kind, instance)`, never on intern slot or heap pointer address.
#[test_case(DeviceSpec::cpu(), "CPU", Some("0") ; "cpu0")]
#[test_case(DeviceSpec::cpu_node(2), "CPU", Some("2") ; "cpu2")]
#[test_case(DeviceSpec::cuda(0), "CUDA", Some("0") ; "cuda0")]
#[test_case(DeviceSpec::metal(2), "METAL", Some("2") ; "metal2")]
#[test_case(DeviceSpec::webgpu(), "WEBGPU", None ; "webgpu")]
#[test_case(DeviceSpec::disk("/tmp/Weights.bin"), "DISK", Some("/tmp/Weights.bin") ; "disk")]
#[test_case(DeviceId::indexed("ANE", 0), "ANE", Some("0") ; "ane0")]
#[test_case(DeviceId::singleton("ASCEND"), "ASCEND", None ; "ascend singleton")]
fn hash_matches_canonical_kind_and_instance(spec: DeviceId, kind: &str, instance: Option<&str>) {
    let mut actual = DefaultHasher::new();
    spec.hash(&mut actual);

    let mut expected = DefaultHasher::new();
    kind.hash(&mut expected);
    instance.hash(&mut expected);

    assert_eq!(actual.finish(), expected.finish());
}

#[test]
fn from_canonical_round_trips_known_and_unknown_devices() {
    for raw in [
        "CPU:0",
        "CPU:2",
        "CUDA:0",
        "CUDA:4",
        "AMD:0",
        "AMD:1",
        "Metal:0",
        "Metal:2",
        "WebGPU",
        "DISK:/var/data/Model.safetensors",
        "DISK:",
        "ANE:0",
        "ASCEND:3",
        "RKNN:npu0",
        "QNN_HTP",
    ] {
        let parsed = DeviceId::from_canonical(raw).unwrap_or_else(|| panic!("should parse {raw:?}"));
        assert_eq!(parsed.canonical(), raw);
    }

    // Case normalization on kind while preserving instance case
    assert_eq!(DeviceId::from_canonical("CPU"), Some(DeviceSpec::cpu()));
    assert_eq!(DeviceId::from_canonical("cpu"), Some(DeviceSpec::cpu()));
    assert_eq!(DeviceId::from_canonical("metal:0"), Some(DeviceSpec::metal(0)));
    assert_eq!(DeviceId::from_canonical("webgpu"), Some(DeviceSpec::webgpu()));
    assert_eq!(DeviceId::from_canonical("disk:Mixed/Path"), Some(DeviceSpec::disk("Mixed/Path")));

    // Invalid canonical forms
    assert_eq!(DeviceId::from_canonical(""), None);
    assert_eq!(DeviceId::from_canonical(":0"), None);
    assert_eq!(DeviceId::from_canonical("ANE:"), None);
}

#[test]
fn ord_is_canonical_and_deterministic() {
    let mut list = vec![
        DeviceSpec::webgpu(),
        DeviceSpec::metal(0),
        DeviceSpec::cpu(),
        DeviceId::indexed("ANE", 0),
        DeviceSpec::amd(1),
        DeviceSpec::amd(0),
    ];
    list.sort();
    assert_eq!(
        list,
        vec![
            DeviceSpec::amd(0),
            DeviceSpec::amd(1),
            DeviceId::indexed("ANE", 0),
            DeviceSpec::cpu(),
            DeviceSpec::metal(0),
            DeviceSpec::webgpu(),
        ]
    );
}

#[test]
fn builtin_max_buffers_defaults() {
    assert_eq!(DeviceSpec::cpu().max_buffers(), None);
    assert_eq!(DeviceSpec::disk("x").max_buffers(), None);
    assert_eq!(DeviceSpec::cuda(0).max_buffers(), Some(128));
    assert_eq!(DeviceSpec::amd(0).max_buffers(), Some(128));
    assert_eq!(DeviceSpec::metal(0).max_buffers(), Some(31));
    assert_eq!(DeviceSpec::webgpu().max_buffers(), Some(8));
    assert_eq!(DeviceId::indexed("UNREGISTERED_NPU", 0).max_buffers(), None);
}

#[test]
fn disk_path_rejects_pathless_or_empty_disk() {
    assert_eq!(DeviceSpec::disk("/tmp/x").disk_path(), Some(Path::new("/tmp/x")));
    let pathless = DeviceId::from_canonical("DISK").unwrap();
    assert_eq!(pathless.disk_path(), None);
    let empty = DeviceId::from_canonical("DISK:").unwrap();
    assert_eq!(empty.disk_path(), None);
    assert_eq!(DeviceSpec::disk("").disk_path(), None);
    assert_eq!(DeviceId::singleton("DISK").disk_path(), None);
    assert_eq!(DeviceSpec::cpu().disk_path(), None);
}
