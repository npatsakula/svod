use super::*;
use svod_dtype::DType;

fn key(name: &str) -> WeightKey {
    WeightKey {
        path: std::path::PathBuf::from("/fake/checkpoint.safetensors"),
        name: name.to_string(),
        dtype: DType::Float32,
        shape: vec![4],
        device: svod_dtype::DeviceSpec::cpu(),
    }
}

#[test]
fn same_provenance_shares_immutable_storage() {
    let bytes = [1u8; 16];
    let a = shared_weight_buffer(key("w_share"), &bytes);
    let b = shared_weight_buffer(key("w_share"), &bytes);
    assert_eq!(a.storage_id(), b.storage_id(), "same provenance must share storage");
    assert!(a.is_immutable());

    let other = shared_weight_buffer(key("w_other"), &bytes);
    assert_ne!(a.storage_id(), other.storage_id(), "distinct provenance must not share");

    // Teardown frees: dropping every owner kills the entry, and a reload
    // allocates fresh storage instead of resurrecting the dead one.
    let old = a.storage_id();
    drop(a);
    drop(b);
    let again = shared_weight_buffer(key("w_share"), &bytes);
    assert_ne!(again.storage_id(), old);
}

/// A weight's storage returns to the allocator's pool like any other when its
/// last owner drops — the pool's byte budget, not a per-buffer exemption, is
/// what bounds retention — and a weight uploads its every byte, so a recycled
/// block's stale contents never show through one.
#[test]
fn a_reloaded_weight_uploads_every_byte() {
    let bytes = [5u8; 4_099];
    let key = WeightKey { dtype: DType::UInt8, shape: vec![bytes.len()], ..key("w_recycled") };
    drop(shared_weight_buffer(key.clone(), &bytes));

    let mut out = [0u8; 4_099];
    let fresh = [7u8; 4_099];
    shared_weight_buffer(key, &fresh).copyout(&mut out).unwrap();
    assert_eq!(out, fresh, "the reload shows its own bytes, not the block's previous ones");
}

#[test]
fn shared_weight_refuses_host_writes() {
    let bytes = [2u8; 16];
    let buffer = shared_weight_buffer(key("w_frozen"), &bytes);
    let mut handle = (*buffer).clone();
    assert!(handle.copyin(&[0u8; 16]).is_err(), "copyin into sealed storage must fail");
    assert!(handle.host_write_bytes().is_err(), "host write into sealed storage must fail");
    let mut out = [0u8; 16];
    buffer.copyout(&mut out).unwrap();
    assert_eq!(out, [2u8; 16], "reads stay legal and correct");
}
