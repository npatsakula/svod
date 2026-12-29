use svod_device::allocator::BufferSpec;
use test_case::test_case;

use crate::{CudaAllocator, CudaMemory};

#[test_case(BufferSpec { cpu_access: false, ..BufferSpec::default() }, true, CudaMemory::Device; "device local")]
#[test_case(BufferSpec { cpu_access: false, ..BufferSpec::default() }, false, CudaMemory::Device; "device local without managed")]
#[test_case(BufferSpec::default(), true, CudaMemory::Managed; "cpu access with coherent managed memory")]
#[test_case(BufferSpec::default(), false, CudaMemory::Pinned; "cpu access without it is pinned")]
#[test_case(BufferSpec { host: true, ..BufferSpec::default() }, true, CudaMemory::Pinned; "host memory is pinned")]
fn memory_kind_honours_cpu_access_without_managed_memory(spec: BufferSpec, managed: bool, expected: CudaMemory) {
    assert_eq!(CudaAllocator::memory_kind(&spec, managed), expected);
}
