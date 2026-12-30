//! Storage & buffer conformance suite: allocation, fresh and recycled zero-init,
//! copyin/copyout, buffer transfers (including overlapping memmove views),
//! views, immutability sealing, and cross-device CPU roundtrips.

use svod_device::{Buffer, BufferSpec};
use svod_dtype::DeviceSpec;

use crate::capabilities::{BackendCapabilities, FeatureFlags, Requirements, decode_realized_to_f32};
use crate::runner::ConformanceCase;
use crate::suites::{decode_float_bytes, encode_float_bytes, primary_float, tensor_float_from_slice};

pub fn cases() -> Vec<ConformanceCase> {
    vec![
        ConformanceCase::new("storage::alloc_zero_init", Requirements::any_float(), alloc_zero_init),
        ConformanceCase::new(
            "storage::zero_init_fresh_and_recycled",
            Requirements::any_float(),
            zero_init_fresh_and_recycled,
        ),
        ConformanceCase::new("storage::copyin_copyout", Requirements::any_float(), copyin_copyout),
        ConformanceCase::new(
            "storage::buffer_transfer_and_overlap",
            Requirements::any_float(),
            buffer_transfer_and_overlap,
        ),
        ConformanceCase::new(
            "storage::view_slicing",
            Requirements::any_float().with_features(FeatureFlags::VIEWS),
            view_slicing,
        ),
        ConformanceCase::new(
            "storage::mark_immutable_rejects_write",
            Requirements::any_float(),
            mark_immutable_rejects_write,
        ),
        ConformanceCase::new(
            "storage::cross_device_cpu_roundtrip",
            Requirements::any_float(),
            cross_device_cpu_roundtrip,
        ),
    ]
}

fn alloc_zero_init(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let buf = Buffer::allocate_with_zero_init(allocator, dtype.clone(), vec![16], BufferSpec::default(), true)
        .map_err(|e| format!("allocate_with_zero_init failed: {e}"))?;
    let mut raw = vec![0xffu8; 16 * dtype.bytes()];
    buf.copyout(&mut raw).map_err(|e| format!("copyout failed: {e}"))?;
    if let Some((idx, &b)) = raw.iter().enumerate().find(|&(_, &b)| b != 0) {
        return Err(format!("zero_init buffer had non-zero byte {b:#x} at offset {idx}"));
    }
    Ok(())
}

fn zero_init_fresh_and_recycled(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let elem_count = 64usize;
    let nbytes = elem_count * dtype.bytes();

    // 1. Fresh zero-initialized allocation must read back all zeros.
    let mut first = Buffer::allocate_with_zero_init(
        allocator.clone(),
        dtype.clone(),
        vec![elem_count],
        BufferSpec::default(),
        true,
    )
    .map_err(|e| format!("fresh allocate_with_zero_init failed: {e}"))?;
    let mut raw = vec![0xffu8; nbytes];
    first.copyout(&mut raw).map_err(|e| format!("fresh copyout failed: {e}"))?;
    if let Some((idx, &b)) = raw.iter().enumerate().find(|&(_, &b)| b != 0) {
        return Err(format!("fresh zero_init buffer had non-zero byte {b:#x} at offset {idx}"));
    }

    // 2. Dirty the allocation with non-zero data, then drop it back to any allocator pool.
    let dirty: Vec<u8> = (0..nbytes).map(|i| ((i % 251) as u8) | 1).collect();
    first.copyin(&dirty).map_err(|e| format!("dirty copyin failed: {e}"))?;
    drop(first);

    // 3. Allocate a matching buffer with zero_init=true; even if recycled from pool, it must be zeroed.
    let second = Buffer::allocate_with_zero_init(allocator, dtype, vec![elem_count], BufferSpec::default(), true)
        .map_err(|e| format!("recycled allocate_with_zero_init failed: {e}"))?;
    raw.fill(0xff);
    second.copyout(&mut raw).map_err(|e| format!("recycled copyout failed: {e}"))?;
    if let Some((idx, &b)) = raw.iter().enumerate().find(|&(_, &b)| b != 0) {
        return Err(format!("recycled zero_init buffer had non-zero byte {b:#x} at offset {idx}"));
    }
    Ok(())
}

fn copyin_copyout(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let mut buf = Buffer::allocate(allocator, dtype.clone(), vec![12], BufferSpec::default())
        .map_err(|e| format!("allocate failed: {e}"))?;
    let expected: Vec<f32> = (0..12).map(|i| (i as f32) * 1.25 - 4.5).collect();
    let in_bytes = encode_float_bytes(&dtype, &expected)?;
    buf.copyin(&in_bytes).map_err(|e| format!("copyin failed: {e}"))?;

    let mut out_bytes = vec![0u8; in_bytes.len()];
    buf.copyout(&mut out_bytes).map_err(|e| format!("copyout failed: {e}"))?;
    if out_bytes != in_bytes {
        return Err("copyin/copyout byte mismatch".to_string());
    }
    Ok(())
}

fn buffer_transfer_and_overlap(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let elem_bytes = dtype.bytes();
    let count = 64 / elem_bytes;
    let nbytes = count * elem_bytes;
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;

    let pattern_vals: Vec<f32> = (0..count).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let pattern = encode_float_bytes(&dtype, &pattern_vals)?;

    let mut src = Buffer::allocate(allocator.clone(), dtype.clone(), vec![count], BufferSpec::default())
        .map_err(|e| format!("src allocate failed: {e}"))?;
    src.copyin(&pattern).map_err(|e| format!("src copyin failed: {e}"))?;

    // 1. Full buffer-to-buffer copy on the same device.
    let mut dst =
        Buffer::allocate_with_zero_init(allocator.clone(), dtype.clone(), vec![count], BufferSpec::default(), true)
            .map_err(|e| format!("dst allocate failed: {e}"))?;
    dst.copy_from(&src).map_err(|e| format!("dst.copy_from(&src) failed: {e}"))?;
    let mut back = vec![0u8; nbytes];
    dst.copyout(&mut back).map_err(|e| format!("dst copyout failed: {e}"))?;
    if back != pattern {
        return Err("buffer-to-buffer copy_from byte mismatch".to_string());
    }

    // 2. Sub-region transfer and overlapping intra-buffer transfers (memmove semantics)
    // when the backend supports sub-buffer views.
    if caps.features.contains(FeatureFlags::VIEWS) {
        let mut dst_region =
            Buffer::allocate_with_zero_init(allocator, dtype, vec![count], BufferSpec::default(), true)
                .map_err(|e| format!("dst_region allocate failed: {e}"))?;
        dst_region.copy_region_from(8, &src, 0, 32).map_err(|e| format!("copy_region_from failed: {e}"))?;
        dst_region.copyout(&mut back).map_err(|e| format!("dst_region copyout failed: {e}"))?;
        if back[8..40] != pattern[0..32] {
            return Err("copy_region_from copied slice mismatch".to_string());
        }
        if back[..8].iter().chain(&back[40..]).any(|&b| b != 0) {
            return Err("copy_region_from corrupted bytes outside target range".to_string());
        }

        // Forward overlap: src[0..32] -> src[4..36]
        let mut dst_fwd = src.view(4, 32).map_err(|e| format!("forward dst view failed: {e}"))?;
        let src_fwd = src.view(0, 32).map_err(|e| format!("forward src view failed: {e}"))?;
        dst_fwd.copy_from(&src_fwd).map_err(|e| format!("forward overlapping copy_from failed: {e}"))?;
        src.copyout(&mut back).map_err(|e| format!("forward overlap copyout failed: {e}"))?;
        if back[4..36] != pattern[0..32] {
            return Err("forward overlapping intra-buffer transfer violated memmove semantics".to_string());
        }

        // Backward overlap: restore pattern, then src[4..36] -> src[0..32]
        src.copyin(&pattern).map_err(|e| format!("restore src pattern failed: {e}"))?;
        let mut dst_bwd = src.view(0, 32).map_err(|e| format!("backward dst view failed: {e}"))?;
        let src_bwd = src.view(4, 32).map_err(|e| format!("backward src view failed: {e}"))?;
        dst_bwd.copy_from(&src_bwd).map_err(|e| format!("backward overlapping copy_from failed: {e}"))?;
        src.copyout(&mut back).map_err(|e| format!("backward overlap copyout failed: {e}"))?;
        if back[0..32] != pattern[4..36] {
            return Err("backward overlapping intra-buffer transfer violated memmove semantics".to_string());
        }
    }

    Ok(())
}

fn view_slicing(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let elem_bytes = dtype.bytes();
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let mut base = Buffer::allocate(allocator, dtype.clone(), vec![8], BufferSpec::default())
        .map_err(|e| format!("allocate failed: {e}"))?;
    if !base.supports_views() {
        return Err("backend declared FeatureFlags::VIEWS but buffer.supports_views() is false".to_string());
    }
    let init: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let init_bytes = encode_float_bytes(&dtype, &init)?;
    base.copyin(&init_bytes).map_err(|e| format!("base copyin failed: {e}"))?;

    let mut view = base.view(2 * elem_bytes, 4 * elem_bytes).map_err(|e| format!("view failed: {e}"))?;
    let mut view_bytes = vec![0u8; 4 * elem_bytes];
    view.copyout(&mut view_bytes).map_err(|e| format!("view copyout failed: {e}"))?;
    let got = decode_float_bytes(&dtype, &view_bytes)?;
    if got != vec![2.0, 3.0, 4.0, 5.0] {
        return Err(format!("view read mismatch: got {got:?}, expected [2.0, 3.0, 4.0, 5.0]"));
    }

    let replacement = encode_float_bytes(&dtype, &[20.0, 30.0, 40.0, 50.0])?;
    view.copyin(&replacement).map_err(|e| format!("view copyin failed: {e}"))?;

    let mut full_bytes = vec![0u8; 8 * elem_bytes];
    base.copyout(&mut full_bytes).map_err(|e| format!("base copyout failed: {e}"))?;
    let full = decode_float_bytes(&dtype, &full_bytes)?;
    if full != vec![0.0, 1.0, 20.0, 30.0, 40.0, 50.0, 6.0, 7.0] {
        return Err(format!("base buffer after view write mismatch: got {full:?}"));
    }
    Ok(())
}

fn mark_immutable_rejects_write(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let mut buf = Buffer::allocate(allocator, dtype.clone(), vec![4], BufferSpec::default())
        .map_err(|e| format!("allocate failed: {e}"))?;
    let orig = encode_float_bytes(&dtype, &[1.0, 2.0, 3.0, 4.0])?;
    buf.copyin(&orig).map_err(|e| format!("initial copyin failed: {e}"))?;

    buf.mark_immutable();
    if !buf.is_immutable() {
        return Err("mark_immutable() did not set is_immutable()".to_string());
    }
    let zeros = vec![0u8; orig.len()];
    match buf.copyin(&zeros) {
        Err(svod_device::Error::ImmutableBuffer { .. }) => {}
        Err(other) => return Err(format!("expected ImmutableBuffer error, got {other:?}")),
        Ok(()) => return Err("copyin succeeded on an immutable buffer".to_string()),
    }

    let mut check = vec![0u8; orig.len()];
    buf.copyout(&mut check).map_err(|e| format!("copyout failed: {e}"))?;
    if check != orig {
        return Err("immutable buffer contents changed after rejected write".to_string());
    }
    Ok(())
}

fn cross_device_cpu_roundtrip(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5 - 5.0).collect();
    let cpu_in = svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        tensor_float_from_slice(&dtype, &data, &[24])
    })?;
    let expected = decode_realized_to_f32(&cpu_in)?;

    let on_target = cpu_in.to(caps.device);
    on_target.realize_with(&caps.prepare_config).map_err(|e| format!("CPU -> target copy failed: {e}"))?;
    if on_target.device() != caps.device {
        return Err(format!("expected device {:?}, got {:?}", caps.device, on_target.device()));
    }

    let back_cpu = on_target.to(DeviceSpec::cpu());
    back_cpu.realize_with(&caps.prepare_config).map_err(|e| format!("target -> CPU copy failed: {e}"))?;
    let got = decode_realized_to_f32(&back_cpu)?;
    if got != expected {
        return Err(format!("CPU <-> target roundtrip mismatch: got {got:?}, expected {expected:?}"));
    }
    Ok(())
}
