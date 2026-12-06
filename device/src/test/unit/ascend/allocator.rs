use crate::allocator::{Allocator, BufferSpec};
use crate::ascend::AscendAllocator;

fn hardware_allocator() -> Option<AscendAllocator> {
    if std::env::var("SVOD_DEVICE").as_deref() != Ok("ASCEND:0") {
        return None;
    }
    Some(AscendAllocator::new(0).expect("SVOD_DEVICE=ASCEND:0 requires an openable Ascend 910B"))
}

/// Hardware validation: allocation, zero, staged H2D/D2H, D2D, views' offsets,
/// and reclamation. This returns early unless explicitly selected on a 910B.
#[test]
fn ascend_buffer_round_trip_on_hardware() {
    let Some(allocator) = hardware_allocator() else { return };
    let options = BufferSpec::default();
    let len = 2 * crate::ascend::device::STAGING_BYTES + 31;
    let source = allocator._alloc(len, &options, true).expect("zeroed source allocation");
    assert!(!source.cpu_accessible());
    let mut host = vec![0xAA; len];
    allocator._copyout(&mut host, &source, 0).expect("initial D2H");
    assert!(host.iter().all(|byte| *byte == 0));

    let input: Vec<u8> = (0..len).map(|index| (index % 251) as u8).collect();
    allocator._copyin(&source, 3, &input[3..]).expect("staged H2D with an offset");
    let destination = allocator._alloc(len, &options, false).expect("destination allocation");
    allocator._transfer(&destination, 0, &source, 0, len).expect("D2D");
    allocator._copyout(&mut host, &destination, 0).expect("staged D2H after D2D");
    assert_eq!(host[3..], input[3..]);
    assert_eq!(&host[..3], &[0, 0, 0]);

    allocator._free(source, &options);
    allocator._free(destination, &options);
}

/// Hardware validation: dropping storage into the ordinary pool and handing it
/// back out must drain earlier work and re-zero the complete allocation.
#[test]
fn ascend_pool_reuse_is_synchronized_on_hardware() {
    let Some(base) = hardware_allocator() else { return };
    let pool = crate::allocator::BufferPool::new(Box::new(base));
    let options = BufferSpec::default();
    let input = pool.alloc(4096, &options, false).expect("input allocation");
    let output = pool.alloc(4096, &options, false).expect("output allocation");
    let bytes = vec![0x5A; 4096];
    pool._copyin(&input, 0, &bytes).expect("H2D");
    pool._transfer(&output, 0, &input, 0, 4096).expect("asynchronous D2D");
    pool.free(input, 4096, &options);
    pool.free(output, 4096, &options);

    let reused = pool.alloc(2048, &options, true).expect("synchronized reuse");
    let mut output = vec![0xAA; 4096];
    pool._copyout(&mut output, &reused, 0).expect("D2H");
    assert!(output.iter().all(|byte| *byte == 0));
    pool.free(reused, 2048, &options);
    pool.empty_cache();
}
