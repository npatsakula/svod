use std::sync::Arc;

use svod_dtype::DeviceSpec;

use crate::{BackendId, LaunchProjection, PlanIdentity, StageDigest, UOp, canonical_graph_digest};

fn launch(n: &Arc<UOp>) -> LaunchProjection {
    LaunchProjection {
        global_size: [n.clone(), UOp::index_const(1), UOp::index_const(1)],
        local_size: Some([UOp::index_const(1), UOp::index_const(1), UOp::index_const(1)]),
    }
}

fn identity(program: &Arc<UOp>, launch: &LaunchProjection, choices: u8) -> PlanIdentity {
    PlanIdentity::for_program(program, launch, BackendId::new("TEST"), 7, StageDigest([choices; 32])).unwrap()
}

#[test]
fn canonical_physical_plan_digests_are_allocation_independent() {
    let first_n = UOp::variable("n".into(), 1, 16, crate::DType::Int32);
    let second_n = UOp::variable("n".into(), 1, 16, crate::DType::Int32);
    let first = UOp::sink(vec![first_n.clone()]);
    let second = UOp::sink(vec![second_n.clone()]);

    let first_identity = identity(&first, &launch(&first_n), 3);
    let second_identity = identity(&second, &launch(&second_n), 3);
    assert_eq!(first_identity, second_identity);

    let direct = canonical_graph_digest(
        "physical-plan-launch-v1",
        &[second_n.clone(), UOp::index_const(1), UOp::index_const(1)],
    )
    .unwrap();
    let full_launch = launch(&second_n).digest().unwrap();
    assert_ne!(direct, full_launch, "local dimensions are part of launch identity");
}

#[test]
fn physical_plan_identity_binds_program_launch_and_choices() {
    let n = UOp::variable("n".into(), 1, 16, crate::DType::Int32);
    let program = UOp::sink(vec![n.clone()]);
    let baseline = identity(&program, &launch(&n), 1);

    let changed_program = UOp::sink(vec![n.clone(), UOp::native_const(1i32)]);
    assert_ne!(baseline.planned_program, identity(&changed_program, &launch(&n), 1).planned_program);

    let changed_launch =
        LaunchProjection { global_size: [n.clone(), UOp::index_const(2), UOp::index_const(1)], local_size: None };
    let changed = identity(&program, &changed_launch, 1);
    assert_ne!(baseline.launch, changed.launch);
    assert_eq!(baseline.planned_program, changed.planned_program);

    assert_ne!(baseline.choices, identity(&program, &launch(&n), 2).choices);
    assert_ne!(baseline, identity(&program, &launch(&n), 2));
}

#[test]
fn source_identity_versions_include_the_optional_plan_contract() {
    assert_eq!(crate::SOURCE_STAGE_IDENTITY_VERSION, 3);
    assert_eq!(crate::BINARY_STAGE_IDENTITY_VERSION, 2);
    assert!(BackendId::from("ascend") == BackendId::new("ascend"));
    assert_eq!(BackendId::from(DeviceSpec::Cpu.base_type()).as_str(), "CPU");
}
