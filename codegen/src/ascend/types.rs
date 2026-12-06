//! Scalar Ascend C types, constants, and target validation.

use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{ConstValue, Op, ReduceOp, UOp, ops};

use crate::common::value_width;
use crate::{Error, Result};

pub fn ascend_dtype(dtype: &DType) -> Result<&'static str> {
    let scalar = match dtype {
        DType::Scalar(scalar) => *scalar,
        DType::Ptr { .. } => {
            return Err(Error::TypeError { reason: format!("expected a scalar Ascend type, got {dtype:?}") });
        }
        DType::Vector { .. } | DType::Image { .. } => {
            return Err(Error::TypeError { reason: format!("Ascend 910B scalar renderer does not support {dtype:?}") });
        }
    };
    match scalar {
        ScalarDType::Bool => Ok("bool"),
        ScalarDType::Int8 => Ok("int8_t"),
        ScalarDType::UInt8 => Ok("uint8_t"),
        ScalarDType::Int16 => Ok("int16_t"),
        ScalarDType::UInt16 => Ok("uint16_t"),
        ScalarDType::Int32 => Ok("int32_t"),
        ScalarDType::UInt32 => Ok("uint32_t"),
        ScalarDType::Int64 | ScalarDType::Index => Ok("int64_t"),
        ScalarDType::UInt64 => Ok("uint64_t"),
        ScalarDType::Float32 => Ok("float"),
        ScalarDType::Void => Ok("void"),
        other => Err(Error::TypeError { reason: format!("Ascend 910B renderer does not support {other:?}") }),
    }
}

pub fn pointer_type(element: &DType, addrspace: Option<AddrSpace>) -> Result<String> {
    let element = ascend_dtype(element)?;
    match addrspace {
        Some(AddrSpace::Global | AddrSpace::Swizzled { .. }) => Ok(format!("__gm__ {element}*")),
        Some(AddrSpace::Reg) | None => Ok(format!("{element}*")),
        Some(AddrSpace::Local) => {
            Err(Error::TypeError { reason: "Ascend 910B scalar renderer does not support local/shared memory".into() })
        }
    }
}

pub fn validate_nodes(nodes: &[Arc<UOp>]) -> Result<()> {
    for node in nodes {
        let dtype = node.dtype();
        let structural_stack =
            matches!(node.op(), Op::Stack(..)) && (dtype == DType::Void || matches!(dtype, DType::Ptr { .. }));
        if matches!(dtype, DType::Vector { .. } | DType::Image { .. })
            || (!structural_stack && dtype != DType::Void && value_width(node) != 1)
        {
            return Err(Error::TypeError {
                reason: format!("Ascend 910B renderer is scalar-only; uop {} has dtype {dtype:?}", node.id),
            });
        }
        if let DType::Ptr { base, addrspace, .. } = &dtype {
            if *addrspace == AddrSpace::Local {
                return Err(Error::TypeError {
                    reason: format!("Ascend 910B renderer does not support local pointer on uop {}", node.id),
                });
            }
            ascend_dtype(base)?;
        } else {
            ascend_dtype(&dtype)?;
        }
        match node.op() {
            Op::Const(value) if matches!(value.0, ConstValue::Invalid) => {
                return Err(Error::TypeError { reason: format!("invalid constant on uop {}", node.id) });
            }
            Op::VConst(..) | Op::Shuffle(..) | Op::Wmma(..) => {
                return Err(Error::UnsupportedOp { op: node.op().as_ref().into() });
            }
            Op::Buffer(ops::Buffer { arg, .. }) if arg.addrspace == Some(AddrSpace::Local) => {
                return Err(Error::TypeError {
                    reason: "Ascend 910B renderer does not support local/shared memory BUFFERs".into(),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn ascend_const(value: &ConstValue, dtype: &DType) -> Result<String> {
    let literal = match value {
        ConstValue::Invalid => {
            return Err(Error::TypeError { reason: "invalid constant reached Ascend rendering".into() });
        }
        ConstValue::Bool(value) => {
            if *value {
                "true".into()
            } else {
                "false".into()
            }
        }
        ConstValue::Int(value) => match dtype.base() {
            ScalarDType::Int64 | ScalarDType::Index => format!("{value}LL"),
            ScalarDType::UInt64 => format!("{}ULL", *value as u64),
            _ => value.to_string(),
        },
        ConstValue::UInt(value) => match dtype.base() {
            ScalarDType::UInt32 => format!("{value}u"),
            ScalarDType::UInt64 => format!("{value}ULL"),
            _ => value.to_string(),
        },
        ConstValue::Float(value) => float_const(*value, dtype)?,
    };
    Ok(literal)
}

fn float_const(value: f64, dtype: &DType) -> Result<String> {
    if dtype.base() != ScalarDType::Float32 {
        return Err(Error::TypeError { reason: format!("unsupported Ascend float constant dtype {dtype:?}") });
    }
    if value.is_nan() {
        return Ok("__builtin_nanf(\"\")".into());
    }
    if value.is_infinite() {
        let sign = if value.is_sign_negative() { "-" } else { "" };
        return Ok(format!("{sign}__builtin_inff()"));
    }
    let value = value as f32;
    if value == 0.0 && value.is_sign_negative() {
        Ok("-0.0f".into())
    } else if value.fract() == 0.0 && value.abs() < 1e15 {
        Ok(format!("{value:.1}f"))
    } else {
        Ok(format!("{value:e}f"))
    }
}

pub fn reduce_identity(op: ReduceOp, dtype: &DType) -> Result<String> {
    let scalar = dtype.base();
    let identity = match op {
        ReduceOp::Add if scalar == ScalarDType::Float32 => "0.0f".into(),
        ReduceOp::Mul if scalar == ScalarDType::Float32 => "1.0f".into(),
        ReduceOp::Add => "0".into(),
        ReduceOp::Mul => "1".into(),
        ReduceOp::Max if scalar == ScalarDType::Float32 => "-__builtin_inff()".into(),
        ReduceOp::Min if scalar == ScalarDType::Float32 => "__builtin_inff()".into(),
        ReduceOp::Max if dtype.is_signed() => match scalar {
            ScalarDType::Int8 => i8::MIN.to_string(),
            ScalarDType::Int16 => i16::MIN.to_string(),
            ScalarDType::Int32 => i32::MIN.to_string(),
            ScalarDType::Int64 => format!("{}LL", i64::MIN),
            ScalarDType::Index => format!("{}LL", i64::MIN),
            _ => "0".into(),
        },
        ReduceOp::Min if dtype.is_signed() => match scalar {
            ScalarDType::Int8 => i8::MAX.to_string(),
            ScalarDType::Int16 => i16::MAX.to_string(),
            ScalarDType::Int32 => i32::MAX.to_string(),
            ScalarDType::Int64 => format!("{}LL", i64::MAX),
            ScalarDType::Index => format!("{}LL", i64::MAX),
            _ => "0".into(),
        },
        ReduceOp::Max => "0".into(),
        ReduceOp::Min => match scalar {
            ScalarDType::UInt8 => u8::MAX.to_string(),
            ScalarDType::UInt16 => u16::MAX.to_string(),
            ScalarDType::UInt32 => format!("{}u", u32::MAX),
            ScalarDType::UInt64 => format!("{}ULL", u64::MAX),
            _ => {
                return Err(Error::TypeError { reason: format!("unsupported {op:?} identity for {dtype:?}") });
            }
        },
    };
    Ok(identity)
}
