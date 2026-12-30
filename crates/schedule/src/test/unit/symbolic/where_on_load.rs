//! `pm_move_where_on_load`: a `WHERE` over an INDEX moves what it can of its
//! condition into the index's validity.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::DType;
use svod_ir::{Op, TernaryOp, UOp, ops};

use crate::rewrite::graph_rewrite;
use crate::symbolic::patterns::pm_move_where_on_load;
use crate::test::support::prelude::*;

/// `WHERE(cond, index, 0)`: the selection the pattern moves onto the index.
fn masked(cond: &Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::try_where(cond.clone(), index, UOp::native_const(0.0f32)).expect("WHERE builds")
}

/// An INDEX whose first coordinate is INVALID throughout: what a crop reading
/// nothing but padding lowers to. Built past the constructor's integer check,
/// as the view lowering does.
fn index_invalid_throughout() -> Arc<UOp> {
    let buffer = param(0, 64, DType::Float32);
    let indices = smallvec![UOp::invalid_marker(), UOp::index_const(0)];
    UOp::new(Op::Index(ops::Index { buffer, indices }), DType::Float32)
}

/// A `WHERE` over an index that is INVALID throughout stays as it is: the load
/// is masked already, and the condition has no valid element to move onto.
#[test]
fn a_where_over_an_index_invalid_throughout_stays() {
    let vars = TestVars::new();
    let r#where = masked(&vars.p, index_invalid_throughout());

    let result = graph_rewrite(&pm_move_where_on_load(), r#where.clone(), &mut ());
    assert_same!(result, r#where);
}

/// Over an index with a valid element, the condition moves into its validity and
/// the `WHERE` goes.
#[test]
fn a_where_over_an_index_moves_its_condition_into_the_validity() {
    let vars = TestVars::new();
    let buffer = param(0, 64, DType::Float32);
    let gated = UOp::index()
        .buffer(buffer)
        .indices(vec![vars.x.clone().valid(vars.x.lt(&vars.c(4))), UOp::index_const(0)])
        .call()
        .unwrap();
    let r#where = masked(&vars.p, gated);

    let result = graph_rewrite(&pm_move_where_on_load(), r#where, &mut ());
    let Op::Index(ops::Index { indices, .. }) = result.op() else {
        panic!("expected the INDEX alone, got {}", result.tree())
    };
    let Op::Ternary(TernaryOp::Where, valid, _, invalid) = indices[0].op() else {
        panic!("expected a gated coordinate, got {}", indices[0].tree())
    };
    assert!(UOp::is_invalid_marker(invalid));
    assert_same!(valid, vars.p.clone().and_(&vars.x.lt(&vars.c(4))));
}
