use std::sync::Arc;

use svod_device::allocator::AllocSpec;
use svod_device::device::{AbiParamDescriptor, AbiParamKind, GraphKernel};
use svod_device::error::Error;

use super::test_support::{
    MockAmdCall, MockAmdIface, install_signal_pool, mock_device, pool_queue, replay_dwords, retire_lane,
    scripted_error, synthetic_amd_elf,
};
use crate::AmdAllocator;
use crate::device::AmdDevice;
use crate::graph::AmdGraph;
use crate::iface::AllocKind;
use crate::program::AmdProgram;
use crate::sys::hsa::{
    AmdHsaKernelDescriptor, amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR,
    amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32,
};
use crate::va_registry::AllocTag;

fn global_f32_buffer_abi() -> [AbiParamDescriptor; 1] {
    [AbiParamDescriptor {
        slot: 0,
        kind: AbiParamKind::Storage(svod_dtype::AddrSpace::Global),
        dtype: svod_dtype::DType::Float32,
        name: None,
    }]
}

fn empty_kd() -> AmdHsaKernelDescriptor {
    AmdHsaKernelDescriptor {
        kernel_code_properties: amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32 as u16,
        ..Default::default()
    }
}

fn empty_elf() -> Vec<u8> {
    synthetic_amd_elf("empty", empty_kd())
}

fn store_arg_elf() -> Vec<u8> {
    synthetic_amd_elf(
        "store_arg",
        AmdHsaKernelDescriptor {
            kernarg_size: 8,
            kernel_code_properties: amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32
                as u16,
            ..Default::default()
        },
    )
}

fn dispatch_ptr_elf() -> Vec<u8> {
    synthetic_amd_elf(
        "dispatch_ptr_program",
        AmdHsaKernelDescriptor {
            kernel_code_properties: (amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32
                | amd_kernel_code_properties_t_AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR)
                as u16,
            ..Default::default()
        },
    )
}

struct MockProgram {
    iface: Arc<MockAmdIface>,
    device: Arc<AmdDevice>,
    allocator: AmdAllocator,
    program: AmdProgram,
}

fn load_mock_program(bytes: &[u8], name: &str, abi: &[AbiParamDescriptor], graph: bool) -> MockProgram {
    load_mock_program_on(1, bytes, name, abi, graph)
}

/// [`load_mock_program`] on an `xccs`-XCC device (more than one is AQL).
fn load_mock_program_on(xccs: u32, bytes: &[u8], name: &str, abi: &[AbiParamDescriptor], graph: bool) -> MockProgram {
    let (iface, allocator) = mock_device(xccs);
    let device = Arc::clone(&allocator.dev);
    if graph {
        install_signal_pool(&allocator);
        device.core().set_pm4_graph(true);
    }
    let program = AmdProgram::load(Arc::clone(&device), &allocator, bytes, name, abi).expect("program load");
    MockProgram { iface, device, allocator, program }
}

fn graph_kernel(program: &AmdProgram, buffers: Vec<u64>, deps: Vec<usize>) -> GraphKernel<'_> {
    GraphKernel { program, buffers, vals: Vec::new(), global_size: Some([1, 1, 1]), local_size: Some([1, 1, 1]), deps }
}

// -------------------------------------------------------------- code upload

/// The host uploads a code object into VRAM through the BAR and flushes HDP
/// once its stores are done, before any dispatch can fetch it.
#[test]
fn code_upload_flushes_hdp_after_its_stores() {
    let bytes = empty_elf();
    let (iface, allocator) = mock_device(1);
    iface.set_hdp_flush_register();
    let _program = AmdProgram::load(Arc::clone(&allocator.dev), &allocator, &bytes, "empty", &[]).expect("load");
    let transcript = iface.transcript();
    assert!(
        matches!(transcript[..], [MockAmdCall::Alloc { cpu_access: true, zero: false, .. }, MockAmdCall::HdpFlush]),
        "{transcript:?}"
    );
    assert_eq!(iface.alloc_kinds_for_tag(AllocTag::Vram), [AllocKind::DeviceVram { executable: true }]);
}

#[test]
fn program_code_allocation_is_balanced_on_success_and_failure() {
    let bytes = empty_elf();
    let mock = load_mock_program(&bytes, "empty", &[], false);
    assert_eq!(mock.iface.counts(), (1, 0, 1));
    drop(mock.program);
    assert_eq!(mock.iface.counts(), (1, 1, 0));

    let (iface, allocator) = mock_device(1);
    iface.script_alloc(Err(scripted_error("code allocation")));
    assert!(AmdProgram::load(Arc::clone(&allocator.dev), &allocator, &bytes, "empty", &[]).is_err());
    assert_eq!(iface.counts(), (0, 0, 0));
}

/// A kernel needing SGPR dispatch-pointer setup is rejected — after its code has
/// already been allocated, so the reclaim path runs.
#[test]
fn program_post_allocation_validation_reclaims_code() {
    let bytes = dispatch_ptr_elf();
    let (iface, allocator) = mock_device(1);
    assert!(matches!(
        AmdProgram::load(Arc::clone(&allocator.dev), &allocator, &bytes, "dispatch_ptr_program", &[]),
        Err(Error::Runtime { message }) if message.contains("ENABLE_SGPR_DISPATCH_PTR")
    ));
    assert_eq!(iface.counts(), (1, 1, 0));
}

// ---------------------------------------------------------- graph capture (mock)

#[test]
fn graph_capture_storage_unwinds_each_post_lane_allocation() {
    let bytes = empty_elf();
    // Stages 0..7 belong to the lane itself (covered by the pool-queue unwind
    // test); 7..=9 are the graph's own kernarg and command-stream buffers.
    for fail_at in 7..=9 {
        let mock = load_mock_program(&bytes, "empty", &[], true);
        let (allocations, frees, live) = mock.iface.counts();
        mock.iface.script_alloc_fail_at(fail_at, "graph allocation");
        let kernels = [graph_kernel(&mock.program, Vec::new(), Vec::new())];
        assert!(AmdGraph::capture(&mock.allocator, &kernels).is_err(), "fail_at={fail_at}");
        let counts = (allocations + fail_at, frees + fail_at - 7, live + 7);
        assert_eq!(mock.iface.counts(), counts, "fail_at={fail_at}");
        assert!(mock.iface.free_issues().is_empty());
    }
}

#[test]
fn graph_success_drop_frees_kernarg_and_both_resident_streams_once() {
    let mock = load_mock_program(&empty_elf(), "empty", &[], true);
    let allocations = mock.iface.allocation_count();
    let kernels = [graph_kernel(&mock.program, Vec::new(), Vec::new())];
    let graph = AmdGraph::capture(&mock.allocator, &kernels).unwrap().expect("graph");
    assert_eq!(mock.iface.allocation_count() - allocations, 10);
    drop(graph);
    assert_eq!(mock.iface.free_count(), 3, "kernargs plus both resident streams");
    assert!(mock.iface.free_issues().is_empty());
}

#[test]
fn graph_replay_skips_repacking_unchanged_kernargs() {
    let mock = load_mock_program(&store_arg_elf(), "store_arg", &global_f32_buffer_abi(), true);
    let kernels = [graph_kernel(&mock.program, vec![0x1000], Vec::new())];
    let graph = AmdGraph::capture_amd(&mock.allocator, &kernels).unwrap().expect("graph");

    assert_eq!(graph.kernarg_pack_probe(&[0x2000], &[]).unwrap(), 1);
    assert_eq!(graph.kernarg_pack_probe(&[0x2000], &[]).unwrap(), 1, "identical arguments must not repack");
    assert_eq!(graph.kernarg_pack_probe(&[0x3000], &[]).unwrap(), 2, "changed arguments repack");
}

#[test]
fn graph_capture_emits_one_memory_barrier_for_the_whole_chain() {
    use crate::sys::pm4;
    let mock = load_mock_program(&empty_elf(), "empty", &[], true);
    let kernels = std::array::from_fn::<_, 3, _>(|_| graph_kernel(&mock.program, Vec::new(), Vec::new()));
    let graph = AmdGraph::capture_amd(&mock.allocator, &kernels).unwrap().expect("graph");
    let dwords = replay_dwords(graph.linked_bytes());
    let runs = |needle: &[u32]| dwords.windows(needle.len()).filter(|run| *run == needle).count();

    // One full acquire for the whole graph (tinygrad graph/hcq.py:157)...
    assert_eq!(runs(&pm4::acquire_mem_gfx9()) + runs(&pm4::acquire_mem()), 1);
    // ...while every dispatch keeps its own CS_PARTIAL_FLUSH.
    assert_eq!(runs(&pm4::event_write(pm4::CS_PARTIAL_FLUSH, pm4::EVENT_INDEX_PARTIAL_FLUSH)), 3);
}

const MAILBOX: crate::iface::QueueEventMailbox =
    crate::iface::QueueEventMailbox { address: 0x7_0000_1238, event_id: 9 };

/// A captured graph ends on the KFD completion interrupt, after its timeline
/// store, so a host blocked in `WAIT_EVENTS` wakes as the replay retires; a
/// backend without the mailbox captures the stream unchanged.
#[test]
fn graph_capture_ends_on_the_completion_interrupt() {
    let mock = load_mock_program(&empty_elf(), "empty", &[], true);
    let kernels = std::array::from_fn::<_, 2, _>(|_| graph_kernel(&mock.program, Vec::new(), Vec::new()));
    let capture =
        || replay_dwords(AmdGraph::capture_amd(&mock.allocator, &kernels).unwrap().expect("graph").linked_bytes());
    let quiet = capture();
    mock.iface.set_queue_event_mailbox(MAILBOX);
    let woken = capture();
    let interrupt = crate::sys::pm4::release_mem_event(MAILBOX.address, MAILBOX.event_id, false);
    // Each capture links its own kernargs, so compare the shape around them.
    assert!(woken.ends_with(&interrupt), "{woken:x?}");
    assert_eq!(woken.len(), quiet.len() + interrupt.len());
    assert!(!quiet.windows(interrupt.len()).any(|run| run == interrupt));
}

/// A one-kernel linked plan on lane 0 of the mock device.
fn one_kernel_semantic_plan() -> svod_device::hcq::SemanticLinkedPlan {
    let lane = svod_device::hcq::LaneSubmission {
        lane: svod_device::hcq::DeviceQueue {
            device: svod_dtype::DeviceSpec::amd(0),
            queue: svod_device::hcq::QueueKind::Compute(0),
        },
        waits: Vec::new(),
        commands: vec![svod_device::hcq::TopologyCommand { operation: 0, copy_leg: None }],
        signal_value: 1,
    };
    svod_device::hcq::SemanticLinkedPlan::from_lane_submissions(vec![lane], |_| [0x1000, 0x1008]).unwrap()
}

/// Everything the host rewrites per replay shares one placement: the device's
/// kernarg arena (which also holds AQL control programs), graph and
/// linked-plan kernargs, and their PM4 IBs and AQL control programs live in
/// VRAM on a multi-XCC part and in uncached system memory elsewhere.
#[test_case::test_case(1, AllocKind::UncachedGtt; "pm4")]
#[test_case::test_case(2, AllocKind::DeviceVram { executable: true }; "aql")]
fn replayed_kernargs_and_command_buffers_share_one_placement(xccs: u32, kind: AllocKind) {
    let bytes = empty_elf();
    let mock = load_mock_program_on(xccs, &bytes, "empty", &[], true);
    let kinds = |tag| mock.iface.alloc_kinds_for_tag(tag);
    let system = |count| vec![kind; count];

    let kernels = [graph_kernel(&mock.program, Vec::new(), Vec::new())];
    let _graph = AmdGraph::capture_amd(&mock.allocator, &kernels).unwrap().expect("graph");
    // The lane's arena, then the graph's kernargs; a command buffer for each
    // of the plain and the profiled stream.
    assert_eq!((kinds(AllocTag::Kernarg), kinds(AllocTag::CommandBuffer)), (system(2), system(2)));

    let pool = pool_queue(&mock.allocator);
    let owner = crate::connector::OwnerCtx::new(Arc::clone(mock.device.core()), mock.allocator.clone());
    let calls = [svod_device::device::PlanCall::Program {
        program: &mock.program,
        buffers: &[],
        vals: &[],
        global_size: Some([1, 1, 1]),
        local_size: Some([1, 1, 1]),
    }];
    let plan = crate::AmdLinkedPlan::capture(&owner, &pool, &one_kernel_semantic_plan(), &calls)
        .unwrap()
        .expect("linked plan");
    // The plan's kernargs; on AQL, a control program per native submission.
    let control_programs = if xccs > 1 { plan.submission_bytes().len() } else { 0 };
    assert_eq!(kinds(AllocTag::Kernarg), system(3));
    assert_eq!(kinds(AllocTag::CommandBuffer), system(2 + control_programs));
}

/// Every native submission of a linked plan ends on the completion interrupt:
/// the last one's timeline store is the plan's.
#[test]
fn linked_plan_submissions_end_on_the_completion_interrupt() {
    let mock = load_mock_program(&empty_elf(), "empty", &[], false);
    install_signal_pool(&mock.allocator);
    mock.iface.set_queue_event_mailbox(MAILBOX);
    let pool = pool_queue(&mock.allocator);
    let owner = crate::connector::OwnerCtx::new(Arc::clone(mock.device.core()), mock.allocator.clone());
    let semantic = one_kernel_semantic_plan();
    let calls = [svod_device::device::PlanCall::Program {
        program: &mock.program,
        buffers: &[],
        vals: &[],
        global_size: Some([1, 1, 1]),
        local_size: Some([1, 1, 1]),
    }];
    let linked = crate::AmdLinkedPlan::capture(&owner, &pool, &semantic, &calls).unwrap().expect("linked plan");
    let interrupt = crate::sys::pm4::release_mem_event(MAILBOX.address, MAILBOX.event_id, false);
    let streams = linked.submission_bytes();
    assert!(!streams.is_empty());
    for stream in streams {
        let dwords = replay_dwords(stream);
        assert!(dwords.ends_with(&interrupt), "{dwords:x?}");
        assert_eq!(dwords.windows(interrupt.len()).filter(|run| *run == interrupt).count(), 1);
    }
}

/// An AQL graph replay rewrites its control program, which holds XCC0's
/// timeline store, only once every XCC is done with the previous replay; a
/// PM4 replay rewrites at the timeline point.
#[test_case::test_case(1; "pm4")]
#[test_case::test_case(2; "aql")]
fn graph_replay_rewrites_its_program_once_every_xcc_is_done(xccs: u32) {
    let bytes = empty_elf();
    let mock = load_mock_program_on(xccs, &bytes, "empty", &[], true);
    let kernels = [graph_kernel(&mock.program, Vec::new(), Vec::new())];
    let graph = AmdGraph::capture(&mock.allocator, &kernels).unwrap().expect("graph");
    let lane = || mock.device.core().lease_queue(&mock.allocator).expect("the one lane");
    graph.replay(&[], &[]).expect("first replay");
    let retired = {
        let lane = lane();
        svod_device::sync::TimelineSignal::set(&**lane.pm4_signal(), lane.pm4_value() - 1);
        lane.retired().cloned()
    };
    std::thread::scope(|scope| {
        let second = scope.spawn(|| graph.replay(&[], &[]));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(second.is_finished(), xccs == 1, "xccs={xccs}");
        if let Some(retired) = &retired {
            retired.signal().complete_packet();
        }
        second.join().unwrap().expect("second replay");
    });
    retire_lane(&lane());
}

/// A linked plan's replay retires, and the next one rewrites its control
/// programs and kernargs, once the CP completed the last packet of each of its
/// AQL submissions; on PM4 at the plan's final point.
#[test_case::test_case(1; "pm4")]
#[test_case::test_case(2; "aql")]
fn linked_plan_replay_retires_once_every_xcc_is_done(xccs: u32) {
    let bytes = empty_elf();
    let mock = load_mock_program_on(xccs, &bytes, "empty", &[], false);
    install_signal_pool(&mock.allocator);
    let pool = pool_queue(&mock.allocator);
    let owner = crate::connector::OwnerCtx::new(Arc::clone(mock.device.core()), mock.allocator.clone());
    let calls = [svod_device::device::PlanCall::Program {
        program: &mock.program,
        buffers: &[],
        vals: &[],
        global_size: Some([1, 1, 1]),
        local_size: Some([1, 1, 1]),
    }];
    let mut linked = crate::AmdLinkedPlan::capture(&owner, &pool, &one_kernel_semantic_plan(), &calls)
        .unwrap()
        .expect("linked plan");
    linked.replay(&owner, &pool, &calls).map_err(|failure| failure.error).expect("replay");
    let finalizer = owner.newest().expect("the replay's finalizer");
    finalizer.land_timeline();
    assert_eq!(finalizer.retired(), xccs == 1, "xccs={xccs}");
    if let Some(retired) = pool.retired() {
        assert_eq!(retired.current() - 1, linked.submission_bytes().len() as u64, "one count per submission");
        let last = pool.queue().ring_packet(pool.queue().ring_write_idx() - 1);
        assert_eq!(last[56..], retired.signal().handle().to_le_bytes());
        retire_lane(&pool);
    }
    assert!(finalizer.retired());
}

#[test]
fn graph_failed_drain_quarantines_graph_program_and_queue_storage() {
    let mock = load_mock_program(&empty_elf(), "empty", &[], true);
    let kernels = [graph_kernel(&mock.program, Vec::new(), Vec::new())];
    let graph = AmdGraph::capture(&mock.allocator, &kernels).unwrap().expect("graph");
    graph.replay(&[], &[]).expect("mock publication");
    mock.iface.script_wait(Err(crate::ioctl_error("mock graph drain", 5)));
    let allocations = mock.iface.allocation_count();
    drop(graph);
    drop(kernels);
    drop(mock.program);
    assert!(mock.device.is_poisoned());
    assert_eq!(mock.iface.counts(), (allocations, 0, allocations));
}

/// A linked plan owns its kernargs transactionally: nothing is allocated when
/// capture fails, and a replay that fails before the doorbell leaves the device
/// usable while one that fails after it poisons and quarantines.
#[test]
fn linked_plan_capture_and_transactional_publication_own_storage() {
    let mock = load_mock_program(&empty_elf(), "empty", &[], false);
    install_signal_pool(&mock.allocator);
    let pool = pool_queue(&mock.allocator);
    let owner = crate::connector::OwnerCtx::new(Arc::clone(mock.device.core()), mock.allocator.clone());
    let semantic = one_kernel_semantic_plan();
    let calls = [svod_device::device::PlanCall::Program {
        program: &mock.program,
        buffers: &[],
        vals: &[],
        global_size: Some([1, 1, 1]),
        local_size: Some([1, 1, 1]),
    }];

    let allocations = mock.iface.allocation_count();
    mock.iface.script_alloc(Err(scripted_error("linked kernarg allocation")));
    assert!(crate::AmdLinkedPlan::capture(&owner, &pool, &semantic, &calls).is_err());
    assert_eq!(mock.iface.allocation_count(), allocations);

    let mut linked = crate::AmdLinkedPlan::capture(&owner, &pool, &semantic, &calls).unwrap().expect("linked plan");
    assert_eq!(mock.iface.allocation_count(), allocations + 1);

    // Failing checkpoint `stage`: only a failure after the doorbell has actually
    // published, and only that poisons the device.
    for stage in 0..3 {
        for _ in 0..stage {
            mock.iface.script_publication(Ok(()));
        }
        mock.iface.script_publication(Err(scripted_error("linked publication")));
        let published = stage == 2;
        assert_eq!(linked.replay(&owner, &pool, &calls).unwrap_err().published, published, "stage={stage}");
        assert_eq!(mock.device.is_poisoned(), published, "stage={stage}");
    }
    drop(linked);
    assert_eq!(mock.iface.free_count(), 0, "linked kernargs and all device storage must be quarantined");
}

/// A dispatch invalidates its lane's caches with a full barrier only after
/// stores reached memory behind them: the host's through HDP and the copy
/// engine's, or on the lane's first dispatch. A timed dispatch always does, so
/// a tuner measures every candidate cold; a barrier counts as done only once
/// its dispatch was published. Every dispatch's completion still writes L2
/// back before the timeline store the host polls, and an AQL dispatch keeps
/// its system-scope release.
#[test_case::test_case(1; "pm4")]
#[test_case::test_case(2; "aql")]
fn a_dispatch_invalidates_caches_only_after_stores_behind_them(xccs: u32) {
    use svod_device::allocator::Allocator;
    use svod_device::hcq::{Command, Submission};

    use crate::sys::{hsa, pm4};

    let bytes = empty_elf();
    let mock = load_mock_program_on(xccs, &bytes, "empty", &[], true);
    let core = mock.device.core();
    let pool = pool_queue(&mock.allocator);
    let owner = crate::connector::OwnerCtx::new(Arc::clone(core), mock.allocator.clone());
    let gfx9 = core.arch.gfx_major() == 9;
    let full: &[u32] = if gfx9 { &pm4::acquire_mem_gfx9() } else { &pm4::acquire_mem() };
    let dispatch = |profile: bool| {
        let (ring, packet, value) = (pool.queue().ring_write_idx(), pool.queue().ring_write_idx(), pool.pm4_value());
        let result = unsafe {
            mock.program.execute_on(&owner, &pool, &[], &[], Some([1, 1, 1]), Some([1, 1, 1]), false, profile)
        };
        let dwords = pool.queue().published_pm4(ring);
        let completion = pm4::release_mem_write(pool.pm4_signal().value_addr(), value, true, true, false, gfx9);
        if result.is_ok() {
            assert_eq!(dwords.windows(completion.len()).filter(|run| *run == completion).count(), 1, "{dwords:x?}");
            let flush = if gfx9 { pm4::EOP_TC_WB_ACTION_EN } else { pm4::RELEASE_MEM_GCR_GL2_WB };
            assert_ne!(completion[1] & flush, 0, "the host reads what the completion wrote back");
        }
        if xccs > 1 && result.is_ok() {
            let header = u16::from_le_bytes(pool.queue().ring_packet(packet + 1)[..2].try_into().unwrap());
            let release = (header >> hsa::hsa_packet_header_t_HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) & 3;
            assert_eq!(u32::from(release), hsa::hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM);
        }
        retire_lane(&pool);
        result.map(|_| dwords.windows(full.len()).filter(|run| *run == full).count())
    };

    assert_eq!(dispatch(false).unwrap(), 1, "a new lane's caches are unknown");
    assert_eq!(dispatch(false).unwrap(), 0, "kernel to kernel the dispatch's fences suffice");
    assert_eq!(dispatch(true).unwrap(), 1, "a timed dispatch runs cold");
    assert_eq!(dispatch(true).unwrap(), 1, "every timed dispatch runs cold");
    assert_eq!(dispatch(false).unwrap(), 0);

    let opts = svod_device::allocator::BufferSpec { cpu_access: true, ..Default::default() };
    let buffer = mock.allocator.alloc(&AllocSpec::bytes(64, opts), false).unwrap();
    assert_eq!(dispatch(false).unwrap(), 0, "the host stored nothing yet");
    mock.allocator._copyin(buffer.as_ref(), 0, &[7; 16]).unwrap();
    assert_eq!(dispatch(false).unwrap(), 1, "the host stored into VRAM");
    assert_eq!(dispatch(false).unwrap(), 0);

    let copy = crate::queue::AmdCopyQueue::create(&mock.allocator).unwrap();
    let mut transfer = Submission::new(svod_device::hcq::QueueKind::Copy(0));
    transfer.push(Command::Copy { dst: 0x1000, src: 0x2000, bytes: 4 });
    copy.submit_hcq(&transfer).unwrap();
    mock.iface.script_publication(Err(scripted_error("dispatch publication")));
    assert!(dispatch(false).is_err());
    assert_eq!(dispatch(false).unwrap(), 1, "SDMA stored, and the barrier before was never published");
    assert_eq!(dispatch(false).unwrap(), 0);
    mock.allocator.free(buffer, 64, &opts);
}
