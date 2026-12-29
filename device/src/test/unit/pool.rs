//! The pool's contract, observed through a backend that counts what reaches it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use proptest::prelude::*;

use crate::allocator::{AllocSpec, Allocator, BufferPool, BufferSpec, CpuAllocator, CpuStorage, Storage};
use crate::error::Result;

const KIB: usize = 1024;

/// A CPU backend that counts the allocations and frees that reach its
/// `_alloc`/`_free`, records the order of the frees by size, and can be told to
/// refuse allocations — as a device out of memory — until the pool has released
/// enough bytes back.
#[derive(Debug, Default)]
struct CountingBackend {
    allocs: AtomicUsize,
    frees: AtomicUsize,
    released: AtomicUsize,
    refuse_until_released: AtomicUsize,
    freed_sizes: Mutex<Vec<usize>>,
}

/// The backend behind a shared handle, as the pool holds it.
#[derive(Debug)]
struct Counting(Arc<CountingBackend>);

impl Allocator for Counting {
    fn alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        if self.0.released.load(Ordering::SeqCst) < self.0.refuse_until_released.load(Ordering::SeqCst) {
            return crate::error::OutOfMemorySnafu { size: req.size, reason: "as told".to_string() }.fail();
        }
        self._alloc(req, zero)
    }

    fn free(&self, storage: Box<dyn Storage>, size: usize, _options: &BufferSpec) {
        self.0.released.fetch_add(size, Ordering::SeqCst);
        self.0.freed_sizes.lock().unwrap().push(size);
        self.0.frees.fetch_add(1, Ordering::SeqCst);
        drop(storage);
    }

    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self.0.allocs.fetch_add(1, Ordering::SeqCst);
        CpuAllocator._alloc(req, zero)
    }

    fn name(&self) -> &str {
        "counting"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::cpu()
    }
}

fn pooled(backend: Arc<CountingBackend>, budget: usize) -> (Arc<BufferPool>, Arc<dyn Allocator>) {
    let pool = Arc::new(BufferPool::with_budget(Arc::new(Counting(backend.clone())), budget));
    let allocator: Arc<dyn Allocator> = pool.clone();
    (pool, allocator)
}

fn round_trip(allocator: &dyn Allocator, size: usize, spec: BufferSpec) {
    let buffer = allocator.alloc(&AllocSpec::bytes(size, spec), false).expect("alloc");
    allocator.free(buffer, size, &spec);
}

/// Allocate `n` buffers of `size` at once — so none recycles another — then
/// free them all: the pool holds `n` entries afterwards.
fn fill(allocator: &dyn Allocator, n: usize, size: usize, spec: BufferSpec) {
    let buffers: Vec<_> =
        (0..n).map(|_| allocator.alloc(&AllocSpec::bytes(size, spec), false).expect("alloc")).collect();
    assert_eq!(allocator.stats().allocated_bytes, n * size);
    for buffer in buffers {
        allocator.free(buffer, size, &spec);
    }
    assert_eq!(allocator.stats().allocated_bytes, 0);
}

fn cpu_access(cpu_access: bool) -> BufferSpec {
    BufferSpec { cpu_access, ..Default::default() }
}

#[test]
fn a_freed_block_serves_any_later_request_that_fits() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, 1100, BufferSpec::default());
    assert_eq!(allocator.stats().pooled_bytes, 1100, "held at exactly what the backend allocated");

    round_trip(&*allocator, KIB, BufferSpec::default());
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 1, "the smaller request reused the freed block");
    assert_eq!(allocator.stats().pool_entries, 1);
    assert_eq!(allocator.stats().pooled_bytes, 1100, "and returned it at its full size");
}

#[test]
fn a_larger_request_reaches_the_backend() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, KIB, BufferSpec::default());
    round_trip(&*allocator, 3 * KIB, BufferSpec::default());
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2);
    assert_eq!(allocator.stats().pool_entries, 2, "the smaller block stayed for a smaller request");
}

#[test]
fn a_block_more_than_twice_the_request_is_not_spent_on_it() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, 4 * KIB, BufferSpec::default());
    round_trip(&*allocator, KIB, BufferSpec::default());
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "4 KiB is more than twice 1 KiB: not spent on it");
    assert_eq!(allocator.stats().pool_entries, 2);

    round_trip(&*allocator, 3 * KIB, BufferSpec::default());
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "3 KiB fits the 4 KiB block");
}

#[test]
fn storage_of_different_specs_never_share() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, KIB, cpu_access(true));
    round_trip(&*allocator, KIB, cpu_access(false));
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "a host-mapped block is not a device-local one");
    assert_eq!(allocator.stats().pool_entries, 2);
}

#[test]
fn free_never_reaches_the_backend() {
    let backend = Arc::new(CountingBackend::default());
    let (pool, allocator) = pooled(backend.clone(), usize::MAX);
    fill(&*allocator, 100, KIB, BufferSpec::default());
    assert_eq!(backend.frees.load(Ordering::SeqCst), 0, "free only pushes");
    assert_eq!(allocator.stats().pool_entries, 100);

    pool.empty_cache();
    assert_eq!(backend.frees.load(Ordering::SeqCst), 100, "and an explicit release reaches the backend");
    assert_eq!(allocator.stats().pool_entries, 0);
}

#[test]
fn past_its_budget_the_pool_trims_to_half_of_it_on_the_allocation_path() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), 4 * KIB);
    fill(&*allocator, 8, KIB, BufferSpec::default());
    assert_eq!(backend.frees.load(Ordering::SeqCst), 0, "over the budget, free still only pushes");
    assert_eq!(allocator.stats().pooled_bytes, 8 * KIB);

    // The hit takes its block first — never released in front of the request —
    // then the trim brings the rest back under half the budget; the hit's own
    // block returns on top, still under the budget.
    round_trip(&*allocator, KIB, BufferSpec::default());
    let frees = backend.frees.load(Ordering::SeqCst);
    assert_eq!(frees, 5, "seven KiB were left; five went to reach two");
    assert!(allocator.stats().pooled_bytes <= 4 * KIB, "{}", allocator.stats().pooled_bytes);

    // Steady state at the budget does not pay a release per allocation.
    for _ in 0..100 {
        round_trip(&*allocator, KIB, BufferSpec::default());
    }
    assert_eq!(backend.frees.load(Ordering::SeqCst), frees, "the gap to the budget is headroom");
}

#[test]
fn the_ladder_releases_the_older_half_then_everything() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    for size in [KIB, 2 * KIB, 4 * KIB, 8 * KIB] {
        round_trip(&*allocator, size, BufferSpec::default());
    }
    assert_eq!(allocator.stats().pool_entries, 4);

    // The device is out of memory until 3 KiB come back. A request no pooled
    // class fits goes to the backend, which refuses: the older half (1 + 2
    // KiB) is exactly enough, and the retry then succeeds.
    backend.refuse_until_released.store(3 * KIB, Ordering::SeqCst);
    let buffer =
        allocator.alloc(&AllocSpec::bytes(16 * KIB, BufferSpec::default()), false).expect("the ladder freed room");
    assert_eq!(*backend.freed_sizes.lock().unwrap(), vec![KIB, 2 * KIB], "least recently freed first");
    allocator.free(buffer, 16 * KIB, &BufferSpec::default());

    // Until everything comes back: the older half is tried, then the rest,
    // then the backend's error is the one reported.
    backend.freed_sizes.lock().unwrap().clear();
    backend.released.store(0, Ordering::SeqCst);
    backend.refuse_until_released.store(usize::MAX, Ordering::SeqCst);
    let error = allocator
        .alloc(&AllocSpec::bytes(32 * KIB, BufferSpec::default()), false)
        .expect_err("the backend never recovers");
    assert_eq!(*backend.freed_sizes.lock().unwrap(), vec![4 * KIB, 8 * KIB, 16 * KIB]);
    assert!(error.to_string().contains("as told"), "{error}");
    assert_eq!(backend.frees.load(Ordering::SeqCst), 5, "every entry was released in the attempt");
    assert_eq!(allocator.stats().pool_entries, 0);
}

#[test]
fn direct_allocations_bypass_the_pool_and_its_accounting() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, KIB, BufferSpec::default());

    let buffer = allocator.alloc_direct(&AllocSpec::bytes(KIB, BufferSpec::default()), false).expect("direct");
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "never handed a recycled block");
    drop(buffer);
    assert_eq!(allocator.stats().pool_entries, 1, "the pooled block is untouched");
    assert_eq!(allocator.stats().allocated_bytes, 0, "direct storage is outside the accounting");
}

#[test]
fn stats_track_what_is_handed_out_and_what_is_held() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend, usize::MAX);
    let stats = allocator.stats();
    assert_eq!((stats.allocated_bytes, stats.pooled_bytes, stats.pool_entries), (0, 0, 0));

    let buffer = allocator.alloc(&AllocSpec::bytes(3 * KIB, BufferSpec::default()), false).expect("alloc");
    let stats = allocator.stats();
    assert_eq!((stats.allocated_bytes, stats.pooled_bytes), (3 * KIB, 0), "handed out at its request");

    allocator.free(buffer, 3 * KIB, &BufferSpec::default());
    let stats = allocator.stats();
    assert_eq!(
        (stats.allocated_bytes, stats.pooled_bytes, stats.pool_entries),
        (0, 3 * KIB, 1),
        "held at its full size"
    );
}

// A freed block of `capacity` bytes serves a request of `size` bytes exactly
// when `size <= capacity <= 2 * size`: anything fits that is not wasted.
proptest! {
    #[test]
    fn a_block_fits_what_it_is_not_wasted_on(size in 1usize..(8 * KIB), slack in 0usize..(2 * KIB)) {
        let backend = Arc::new(CountingBackend::default());
        let (_, allocator) = pooled(backend.clone(), usize::MAX);
        let fits = size + slack;
        round_trip(&*allocator, fits, BufferSpec::default());
        round_trip(&*allocator, size, BufferSpec::default());
        prop_assert_eq!(backend.allocs.load(Ordering::SeqCst) == 1, fits <= 2 * size);

        let backend = Arc::new(CountingBackend::default());
        let (_, allocator) = pooled(backend.clone(), usize::MAX);
        round_trip(&*allocator, 2 * size + 1, BufferSpec::default());
        round_trip(&*allocator, size, BufferSpec::default());
        prop_assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "one byte more than twice the size is not spent on it");
    }
}

#[test]
fn the_smallest_fitting_block_is_taken_not_the_largest() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    fill(&*allocator, 1, 2 * KIB, BufferSpec::default());
    fill(&*allocator, 1, 3 * KIB, BufferSpec::default());
    let buffer = allocator.alloc(&AllocSpec::bytes(1536, BufferSpec::default()), false).expect("alloc");
    allocator.free(buffer, 1536, &BufferSpec::default());
    assert_eq!(allocator.stats().pooled_bytes, 5 * KIB, "the 2 KiB block was taken and returned at its size");
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 2, "both blocks were fresh once");
}

/// Held together so none recycles another, then freed oldest-candidate first:
/// eviction must follow the time of the free, not the size or the map order.
#[test]
fn eviction_goes_by_time_freed_not_by_size() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), 12 * KIB);
    let spec = BufferSpec::default();
    let sizes = [KIB, 2 * KIB, 4 * KIB, 8 * KIB];
    let mut buffers: Vec<Option<Box<dyn Storage>>> =
        sizes.iter().map(|&size| Some(allocator.alloc(&AllocSpec::bytes(size, spec), false).unwrap())).collect();
    for index in [3, 0, 1, 2] {
        allocator.free(buffers[index].take().unwrap(), sizes[index], &spec);
    }
    assert_eq!(allocator.stats().pooled_bytes, 15 * KIB);
    // Over the 12 KiB budget: the trim releases down to 6 KiB, oldest first.
    round_trip(&*allocator, 16 * KIB, spec);
    assert_eq!(
        *backend.freed_sizes.lock().unwrap(),
        vec![8 * KIB, KIB],
        "8 KiB (freed first) before 1 KiB (freed second)"
    );
}

#[test]
fn dropping_the_pool_releases_everything_it_held() {
    let backend = Arc::new(CountingBackend::default());
    let frees = {
        let (pool, allocator) = pooled(backend.clone(), usize::MAX);
        fill(&*allocator, 10, KIB, BufferSpec::default());
        drop(allocator);
        drop(pool);
        backend.frees.load(Ordering::SeqCst)
    };
    assert_eq!(frees, 10);
}

#[test]
fn a_recycled_hand_out_is_accounted_like_a_fresh_one() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, KIB, BufferSpec::default());
    let buffer = allocator.alloc(&AllocSpec::bytes(KIB, BufferSpec::default()), false).expect("alloc");
    assert_eq!(allocator.stats().allocated_bytes, KIB, "the recycled block is handed out");
    allocator.free(buffer, KIB, &BufferSpec::default());
    assert_eq!(allocator.stats().allocated_bytes, 0);
}

#[test]
fn a_recycled_block_is_zeroed_when_zero_was_asked() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend, usize::MAX);
    let spec = BufferSpec::default();
    let block = allocator.alloc(&AllocSpec::bytes(4 * KIB, spec), false).expect("alloc");
    if let Some(cpu) = block.as_any().downcast_ref::<CpuStorage>() {
        unsafe { cpu.as_mut_slice().fill(0xAA) };
    }
    allocator.free(block, 4 * KIB, &spec);

    let zeroed = allocator.alloc(&AllocSpec::bytes(2 * KIB, spec), true).expect("alloc");
    let cpu = zeroed.as_any().downcast_ref::<CpuStorage>().expect("cpu");
    assert!(
        unsafe { cpu.as_slice().iter() }.all(|&b| b == 0),
        "every byte of the recycled block, not just the request"
    );
}

#[test]
fn a_block_larger_than_the_whole_budget_is_released_first() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), 4 * KIB);
    round_trip(&*allocator, 8 * KIB, BufferSpec::default());
    round_trip(&*allocator, KIB, BufferSpec::default());
    assert_eq!(backend.freed_sizes.lock().unwrap().len(), 1, "the oversized block went before any small one");
    assert_eq!(allocator.stats().pooled_bytes, KIB);
}

#[test]
fn the_ladder_with_one_entry_tries_nothing_then_everything() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    fill(&*allocator, 1, KIB, BufferSpec::default());
    backend.refuse_until_released.store(usize::MAX, Ordering::SeqCst);
    assert!(allocator.alloc(&AllocSpec::bytes(16 * KIB, BufferSpec::default()), false).is_err());
    assert_eq!(backend.frees.load(Ordering::SeqCst), 1, "half of one entry is none, then all of it");
}

#[test]
fn a_zero_size_block_is_not_pooled_and_a_zero_budget_keeps_nothing() {
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), usize::MAX);
    round_trip(&*allocator, 0, BufferSpec::default());
    assert_eq!(allocator.stats().pool_entries, 0, "nothing to recycle");
    assert_eq!(backend.frees.load(Ordering::SeqCst), 1);

    // A zero budget keeps nothing across an allocation: free never evicts, so
    // the block waits for the next allocation to be released.
    let backend = Arc::new(CountingBackend::default());
    let (_, allocator) = pooled(backend.clone(), 0);
    round_trip(&*allocator, KIB, BufferSpec::default());
    assert_eq!(allocator.stats().pool_entries, 1);
    round_trip(&*allocator, KIB, BufferSpec::default());
    assert_eq!(allocator.stats().pool_entries, 1, "the same block again");
    assert_eq!(backend.allocs.load(Ordering::SeqCst), 1);
    round_trip(&*allocator, 4 * KIB, BufferSpec::default());
    assert_eq!(allocator.stats().pool_entries, 1, "only the newest block, until the next allocation");
}

#[test]
fn non_oom_errors_do_not_evict_the_pool() {
    #[derive(Debug)]
    struct FailRuntime(AtomicUsize);

    impl Allocator for FailRuntime {
        fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
            if self.0.fetch_add(1, Ordering::SeqCst) >= 2 {
                return Err(crate::Error::Runtime { message: "device poisoned".into() });
            }
            CpuAllocator._alloc(req, zero)
        }

        fn name(&self) -> &str {
            "fail-runtime"
        }

        fn device_spec(&self) -> svod_dtype::DeviceSpec {
            svod_dtype::DeviceSpec::cpu()
        }
    }

    assert!(crate::Error::OutOfMemory { size: 64, reason: "oom".into() }.is_out_of_memory());
    assert!(!crate::Error::Runtime { message: "not oom".into() }.is_out_of_memory());

    let pool = BufferPool::with_budget(Arc::new(FailRuntime(AtomicUsize::new(0))), usize::MAX);
    round_trip(&pool, KIB, BufferSpec::default());
    round_trip(&pool, 4 * KIB, BufferSpec::default());
    assert_eq!(pool.stats().pool_entries, 2);

    let err = pool.alloc(&AllocSpec::bytes(16 * KIB, BufferSpec::default()), false).unwrap_err();
    assert!(err.to_string().contains("device poisoned"), "{err}");
    assert_eq!(pool.stats().pool_entries, 2, "non-OOM errors must leave pooled entries intact");
}
