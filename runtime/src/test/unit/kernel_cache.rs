use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_device::device::Program;
use svod_ir::{BackendId, LaunchProjection, PhysicalPlan, PlanIdentity, StageDigest, UOp};

use crate::kernel_cache::{
    CachedKernel, cached_kernel, cached_kernel_planned, get_or_compile_kernel, get_or_compile_kernel_planned,
};

struct CacheProgram(&'static str);

impl Program for CacheProgram {
    unsafe fn execute(
        &self,
        _buffers: &[*mut u8],
        _vals: &[i64],
        _global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        _wait: bool,
    ) -> svod_device::Result<()> {
        Ok(())
    }

    fn name(&self) -> &str {
        self.0
    }
}

struct CachePhysical(PlanIdentity);

impl PhysicalPlan for CachePhysical {
    fn identity(&self) -> &PlanIdentity {
        &self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn artifact(choices: u8, n: &Arc<UOp>) -> Arc<svod_ir::PhysicalProgramPlan> {
    let program = UOp::sink(vec![n.clone()]);
    let launch =
        LaunchProjection { global_size: [n.clone(), UOp::index_const(1), UOp::index_const(1)], local_size: None };
    let identity =
        PlanIdentity::for_program(&program, &launch, BackendId::new("CPU"), 1, StageDigest([choices; 32])).unwrap();
    Arc::new(svod_ir::PhysicalProgramPlan {
        identity: identity.clone(),
        program,
        launch,
        physical: Arc::new(CachePhysical(identity.clone())),
    })
}

fn cached(plan: Arc<svod_ir::PhysicalProgramPlan>) -> CachedKernel {
    CachedKernel {
        program: Box::new(CacheProgram("cache")),
        device: "CPU".into(),
        code: String::new(),
        entry_point: "cache".into(),
        var_names: vec!["n".into()],
        globals: Vec::new(),
        outs: Vec::new(),
        ins: Vec::new(),
        global_size: plan.launch.global_size.clone(),
        local_size: None,
        plan: Some(plan.clone()),
        sequence: None,
    }
}

#[test]
fn kernel_cache_key_contains_the_complete_plan_identity() {
    let n = UOp::variable("n".into(), 1, 16, svod_dtype::DType::Int32);
    let first = artifact(1, &n);
    let second = artifact(2, &n);
    let compiles = AtomicUsize::new(0);
    let compile = |plan: &Arc<svod_ir::PhysicalProgramPlan>| {
        compiles.fetch_add(1, Ordering::SeqCst);
        Ok::<_, ()>(cached(plan.clone()))
    };

    let a = get_or_compile_kernel_planned(91, "plan-cache-test", Some(&first.identity), || compile(&first)).unwrap();
    let a_again =
        get_or_compile_kernel_planned(91, "plan-cache-test", Some(&first.identity), || compile(&first)).unwrap();
    assert!(Arc::ptr_eq(&a, &a_again));
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert!(Arc::ptr_eq(a.plan.as_ref().unwrap(), &first));

    let b = get_or_compile_kernel_planned(91, "plan-cache-test", Some(&second.identity), || compile(&second)).unwrap();
    assert_eq!(compiles.load(Ordering::SeqCst), 2);
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(Arc::ptr_eq(b.plan.as_ref().unwrap(), &second));
    assert!(cached_kernel_planned(91, "plan-cache-test", Some(&first.identity)).is_some());
    assert!(cached_kernel_planned(91, "plan-cache-test", Some(&second.identity)).is_some());
    assert!(cached_kernel(91, "plan-cache-test").is_none());

    let legacy = get_or_compile_kernel(92, "plan-cache-test", || {
        compiles.fetch_add(1, Ordering::SeqCst);
        Ok::<_, ()>(CachedKernel {
            program: Box::new(CacheProgram("legacy")),
            device: "CPU".into(),
            code: String::new(),
            entry_point: "legacy".into(),
            var_names: Vec::new(),
            globals: Vec::new(),
            outs: Vec::new(),
            ins: Vec::new(),
            global_size: [UOp::index_const(1), UOp::index_const(1), UOp::index_const(1)],
            local_size: None,
            plan: None,
            sequence: None,
        })
    })
    .unwrap();
    assert!(legacy.plan.is_none());
    assert!(cached_kernel(92, "plan-cache-test").is_some());
}

#[test]
fn cached_planned_launch_replays_changed_variables() {
    let n = UOp::variable("n".into(), 1, 16, svod_dtype::DType::Int32);
    let expression = UOp::add(&n, &UOp::index_const(1));
    let plan = artifact(4, &expression);
    let kernel = cached(plan);
    for value in [2, 7] {
        let dims = svod_device::device::ProgramSpec::resolve_launch_dims(
            &kernel.global_size,
            None,
            &HashMap::from([("n", value)]),
        )
        .unwrap();
        assert_eq!(dims.global_size, [(value + 1) as usize, 1, 1]);
    }
}
