use std::sync::{Arc, Mutex};

use svod_device::device::Program;
use svod_ir::{
    BackendId, LaunchProjection, PhysicalBufferBinding, PhysicalPlan, PhysicalProgramPlan, PhysicalProgramSequence,
    PhysicalSequenceStep, PhysicalTemporary, PhysicalTemporaryAccess, PlanIdentity, StageDigest, UOp,
};

use crate::sequence::SequenceProgram;

struct Physical(PlanIdentity);

impl PhysicalPlan for Physical {
    fn identity(&self) -> &PlanIdentity {
        &self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn child(tag: u8) -> Arc<PhysicalProgramPlan> {
    let program = UOp::sink(vec![UOp::index_const(tag as i64)]);
    let launch = LaunchProjection {
        global_size: [UOp::index_const(1), UOp::index_const(1), UOp::index_const(1)],
        local_size: None,
    };
    let identity =
        PlanIdentity::for_program(&program, &launch, BackendId::new("test"), 1, StageDigest([tag; 32])).unwrap();
    Arc::new(PhysicalProgramPlan {
        identity: identity.clone(),
        program,
        launch,
        physical: Arc::new(Physical(identity)),
    })
}

fn step(tag: u8, buffers: Vec<PhysicalBufferBinding>) -> PhysicalSequenceStep {
    PhysicalSequenceStep { program: child(tag), buffers, variables: vec![] }
}

fn try_sequence(
    steps: Vec<PhysicalSequenceStep>,
    temporaries: Vec<PhysicalTemporary>,
) -> svod_ir::Result<PhysicalProgramSequence> {
    let parent = child(9);
    PhysicalProgramSequence::new(
        &parent.program,
        &parent.launch,
        BackendId::new("test"),
        1,
        StageDigest([9; 32]),
        steps,
        temporaries,
        vec![0, 1, 2],
        vec![0],
        vec![1, 2],
        vec![],
    )
}

fn sequence(steps: Vec<PhysicalSequenceStep>, temporaries: Vec<PhysicalTemporary>) -> PhysicalProgramSequence {
    try_sequence(steps, temporaries).unwrap()
}

#[test]
fn sequence_rejects_read_before_write_and_multiple_producers() {
    let read = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Read };
    let write = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Write };
    let temporaries = vec![PhysicalTemporary { dtype: svod_dtype::DType::Float32, elements: 16 }];
    let error = try_sequence(vec![step(1, vec![read]), step(2, vec![write])], temporaries.clone()).unwrap_err();
    assert!(error.to_string().contains("read before its producer"));

    let error = try_sequence(vec![step(1, vec![write]), step(2, vec![write])], temporaries).unwrap_err();
    assert!(error.to_string().contains("multiple producers"));
}

#[test]
fn sequence_identity_covers_child_order_and_temporary_contract() {
    let write = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Write };
    let read = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Read };
    let steps = || vec![step(1, vec![write]), step(2, vec![read])];
    let temporaries = || vec![PhysicalTemporary { dtype: svod_dtype::DType::Float32, elements: 16 }];
    let baseline = sequence(steps(), temporaries());
    assert_eq!(baseline.identity, sequence(steps(), temporaries()).identity);
    assert_ne!(baseline.identity, sequence(vec![step(3, vec![write]), step(2, vec![read])], temporaries()).identity);
    assert_ne!(
        baseline.identity,
        sequence(steps(), vec![PhysicalTemporary { dtype: svod_dtype::DType::Float32, elements: 32 }]).identity
    );
}

#[derive(Debug)]
struct RecordProgram {
    name: &'static str,
    calls: Arc<Mutex<Vec<(&'static str, Vec<usize>, bool)>>>,
}

impl Program for RecordProgram {
    unsafe fn execute(
        &self,
        buffers: &[*mut u8],
        vals: &[i64],
        _global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        wait: bool,
    ) -> svod_device::Result<()> {
        assert!(vals.is_empty());
        self.calls.lock().unwrap().push((self.name, buffers.iter().map(|ptr| *ptr as usize).collect(), wait));
        Ok(())
    }

    fn name(&self) -> &str {
        self.name
    }
}

#[test]
fn aggregate_launches_in_order_and_waits_only_for_the_final_child() {
    let write = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Write };
    let read = PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Read };
    let sequence = sequence(
        vec![
            step(1, vec![write, PhysicalBufferBinding::External(1), PhysicalBufferBinding::External(2)]),
            step(2, vec![PhysicalBufferBinding::External(0), read]),
        ],
        vec![PhysicalTemporary { dtype: svod_dtype::DType::Float32, elements: 16 }],
    );
    let calls = Arc::new(Mutex::new(Vec::new()));
    let record = |name| -> Box<dyn Program> { Box::new(RecordProgram { name, calls: calls.clone() }) };
    let program = SequenceProgram::new(
        &sequence,
        vec![record("producer"), record("consumer")],
        vec![([1, 1, 1], None), ([2, 1, 1], None)],
    )
    .unwrap();
    let storage = [0x10usize, 0x20, 0x30, 0x40];
    let buffers = storage.map(|address| address as *mut u8);
    for wait in [false, true] {
        unsafe { program.execute(&buffers, &[], None, None, wait) }.unwrap();
    }
    assert_eq!(
        *calls.lock().unwrap(),
        [
            ("producer", vec![0x40, 0x20, 0x30], false),
            ("consumer", vec![0x10, 0x40], false),
            ("producer", vec![0x40, 0x20, 0x30], false),
            ("consumer", vec![0x10, 0x40], true),
        ]
    );
}
