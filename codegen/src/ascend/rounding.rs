use std::sync::Arc;

use svod_dtype::DType;
use svod_ir::{UOp, UnaryOp};

pub fn lower(src: &Arc<UOp>, op: UnaryOp) -> Arc<UOp> {
    assert!(matches!(op, UnaryOp::Round | UnaryOp::Floor | UnaryOp::Ceil));
    assert_eq!(src.dtype(), DType::Float32);

    let zero = src.const_like(0.0);
    let lower = src.const_like(-8_388_608.0);
    let upper = src.const_like(8_388_608.0);
    let in_range = src.gt(&lower).and_(&src.lt(&upper));
    let safe = select(in_range.clone(), src.clone(), zero.clone());
    let truncated = safe.cast(DType::Int32);
    let truncated_float = truncated.cast(DType::Float32);
    let one = truncated.const_like(1);
    let decrement = truncated.sub(&one);
    let increment = truncated.add(&one);

    let rounded = match op {
        UnaryOp::Floor => select(safe.lt(&truncated_float), decrement, truncated.clone()),
        UnaryOp::Ceil => select(safe.gt(&truncated_float), increment, truncated.clone()),
        UnaryOp::Round => {
            let fraction = safe.sub(&truncated_float);
            let half = src.const_like(0.5);
            let negative_half = src.const_like(-0.5);
            let odd = truncated.and_(&one).ne(&truncated.const_like(0));
            let up = fraction.gt(&half).or_(&fraction.eq(&half).and_(&odd));
            let down = fraction.lt(&negative_half).or_(&fraction.eq(&negative_half).and_(&odd));
            select(up, increment, select(down, decrement, truncated.clone()))
        }
        _ => unreachable!(),
    };

    let rounded = rounded.cast(DType::Float32);
    let negative_zero = src.lt(&zero).and_(&rounded.eq(&zero));
    let rounded = select(negative_zero, zero.neg(), rounded);
    let rounded = select(src.eq(&zero), src.clone(), rounded);
    select(in_range, rounded, src.clone())
}

fn select(condition: Arc<UOp>, on_true: Arc<UOp>, on_false: Arc<UOp>) -> Arc<UOp> {
    UOp::try_where(condition, on_true, on_false).expect("Ascend rounding decomposition operands have matching dtypes")
}
