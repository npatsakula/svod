//! Symbolic Integer (SInt) - dimensions that can be either concrete or symbolic.
//!
//! This module provides the SInt type, which represents a dimension that can be:
//! - A concrete compile-time constant (`usize`)
//! - A symbolic runtime expression (`Arc<UOp>`)
//! - An inference placeholder (`-1` in reshape)
//!
//! Arithmetic via `std::ops` traits folds concrete values inline via native arithmetic
//! and performs eager constant/affine folding on symbolic expressions (e.g. combining
//! positive constant scales in `Mul`, cancelling matching terms in `Add`/`Sub`, and
//! folding `(x + c1) - c2` when dtype and wrap safety are preserved). Remaining
//! simplification is deferred to the pipeline.
//!
//! `SInt::Infer` panics on any arithmetic — it must be resolved at the API boundary
//! (e.g. `try_reshape`) before computing.

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::ops;
use crate::{BinaryOp, Op, UOp};

fn const_to_i128(v: &crate::ConstValue) -> Option<i128> {
    match v {
        crate::ConstValue::Int(x) => Some(*x as i128),
        crate::ConstValue::UInt(x) => Some(*x as i128),
        _ => None,
    }
}

fn symbolic_contains_max_term(expr: &Arc<UOp>, needle: &Arc<UOp>) -> bool {
    if expr.id == needle.id {
        return true;
    }
    match expr.op() {
        Op::Binary(BinaryOp::Max, lhs, rhs) => {
            symbolic_contains_max_term(lhs, needle) || symbolic_contains_max_term(rhs, needle)
        }
        _ => false,
    }
}

/// Value of a constant leaf, folding `Mul` of constants (`neg` spells `-c` as `c * -1`).
pub(crate) fn const_leaf(uop: &UOp) -> Option<i128> {
    match uop.op() {
        Op::Const(c) => const_to_i128(&c.0),
        Op::Binary(BinaryOp::Mul, lhs, rhs) => const_leaf(lhs)?.checked_mul(const_leaf(rhs)?),
        _ => None,
    }
}

pub(crate) fn strip_lossless_int_casts(mut u: &Arc<UOp>) -> &Arc<UOp> {
    while let Op::Cast(ops::Cast { src, .. }) = u.op() {
        if !is_lossless_int_cast(&src.dtype(), &u.dtype()) {
            break;
        }
        u = src;
    }
    u
}

pub(crate) fn peel_pos_const_mul(mut u: &Arc<UOp>, strip_casts: bool) -> (usize, &Arc<UOp>) {
    let mut scale = 1usize;
    loop {
        let inner = if strip_casts { strip_lossless_int_casts(u) } else { u };
        if let Op::Binary(BinaryOp::Mul, lhs, rhs) = inner.op() {
            if let Some(k) = const_leaf(lhs).and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0)
                && let Some(next) = scale.checked_mul(k)
            {
                scale = next;
                u = rhs;
                continue;
            }
            if let Some(k) = const_leaf(rhs).and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0)
                && let Some(next) = scale.checked_mul(k)
            {
                scale = next;
                u = lhs;
                continue;
            }
        }
        return (scale, u);
    }
}

fn dtype_int_range(dtype: &svod_dtype::DType) -> Option<(i128, i128)> {
    if dtype.is_vector() {
        return None;
    }
    use svod_dtype::ScalarDType;
    match dtype.scalar()? {
        ScalarDType::Int8 => Some((i8::MIN as i128, i8::MAX as i128)),
        ScalarDType::Int16 => Some((i16::MIN as i128, i16::MAX as i128)),
        ScalarDType::Int32 => Some((i32::MIN as i128, i32::MAX as i128)),
        ScalarDType::Int64 | ScalarDType::Index | ScalarDType::WeakInt => Some((i64::MIN as i128, i64::MAX as i128)),
        ScalarDType::UInt8 => Some((0, u8::MAX as i128)),
        ScalarDType::UInt16 => Some((0, u16::MAX as i128)),
        ScalarDType::UInt32 => Some((0, u32::MAX as i128)),
        ScalarDType::UInt64 => Some((0, u64::MAX as i128)),
        _ => None,
    }
}

fn fits_in_dtype(val: i128, dtype: &svod_dtype::DType) -> bool {
    dtype_int_range(dtype).is_some_and(|(lo, hi)| (lo..=hi).contains(&val))
}

fn can_fold_add_sub(inner: &Arc<UOp>, x: &Arc<UOp>, c1: i128, c2: usize) -> bool {
    let dtype = inner.dtype();
    if !fits_in_dtype(c1, &dtype) {
        return false;
    }
    let Ok(c2_i128) = i128::try_from(c2) else {
        return false;
    };
    if !fits_in_dtype(c2_i128, &dtype) {
        return false;
    }
    let (Some(x_min), Some(x_max)) = (const_to_i128(x.vmin()), const_to_i128(x.vmax())) else {
        return false;
    };
    let (Some(lo), Some(hi)) = (x_min.checked_add(c1), x_max.checked_add(c1)) else {
        return false;
    };
    fits_in_dtype(lo, &dtype) && fits_in_dtype(hi, &dtype)
}

/// Split an `Add` chain into its constant addend and the ids of its varying terms.
fn affine_terms(expr: &Arc<UOp>, varying: &mut SmallVec<[u64; 4]>) -> Option<i128> {
    if let Op::Binary(BinaryOp::Add, lhs, rhs) = expr.op() {
        return affine_terms(lhs, varying)?.checked_add(affine_terms(rhs, varying)?);
    }
    Some(const_leaf(expr).unwrap_or_else(|| {
        varying.push(expr.id);
        0
    }))
}

/// `c1 - c2` when `a = terms + c1` and `b = terms + c2` over the same multiset
/// of varying terms, e.g. `(t + 1) - t` or `(1 + t) - (t + 3)`.
///
/// Only an `Add` on either side can carry a cancelling term, so the shape
/// hot paths (`ceildiv` on a bare variable) skip the decomposition.
fn affine_difference(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<i128> {
    let is_add = |uop: &Arc<UOp>| matches!(uop.op(), Op::Binary(BinaryOp::Add, ..));
    if !is_add(a) && !is_add(b) {
        return None;
    }
    let (mut terms_a, mut terms_b) = (SmallVec::new(), SmallVec::new());
    let (c_a, c_b) = (affine_terms(a, &mut terms_a)?, affine_terms(b, &mut terms_b)?);
    terms_a.sort_unstable();
    terms_b.sort_unstable();
    if terms_a != terms_b {
        return None;
    }
    let diff = c_a.checked_sub(c_b)?;
    fits_in_dtype(diff, &a.dtype()).then_some(diff)
}

pub(crate) fn is_lossless_int_cast(src: &svod_dtype::DType, dst: &svod_dtype::DType) -> bool {
    if src.is_vector() || dst.is_vector() {
        return false;
    }
    let (Some(s), Some(d)) = (src.scalar(), dst.scalar()) else {
        return false;
    };
    if !s.is_int() || !d.is_int() {
        return false;
    }
    if s == d {
        return true;
    }
    match (s, d) {
        (svod_dtype::ScalarDType::WeakInt, _) | (_, svod_dtype::ScalarDType::WeakInt) => false,
        (svod_dtype::ScalarDType::Index, _) | (_, svod_dtype::ScalarDType::Index) => false,
        _ if s.is_signed() && d.is_signed() => s.bytes() < d.bytes(),
        _ if s.is_unsigned() && d.is_unsigned() => s.bytes() < d.bytes(),
        _ if s.is_unsigned() && d.is_signed() => s.bytes() < d.bytes(),
        _ => false,
    }
}

fn signed_affine_terms(expr: &Arc<UOp>, sign: i8, varying: &mut SmallVec<[(u64, i8); 4]>) -> Option<i128> {
    match expr.op() {
        Op::Binary(BinaryOp::Add, lhs, rhs) => {
            signed_affine_terms(lhs, sign, varying)?.checked_add(signed_affine_terms(rhs, sign, varying)?)
        }
        Op::Binary(BinaryOp::Mul, lhs, rhs) => {
            if const_leaf(lhs) == Some(-1) {
                return signed_affine_terms(rhs, sign.checked_neg()?, varying);
            }
            if const_leaf(rhs) == Some(-1) {
                return signed_affine_terms(lhs, sign.checked_neg()?, varying);
            }
            match const_leaf(expr) {
                Some(c) => c.checked_mul(sign as i128),
                None => {
                    varying.push((expr.id, sign));
                    Some(0)
                }
            }
        }
        Op::Unary(crate::UnaryOp::Neg, inner) => signed_affine_terms(inner, sign.checked_neg()?, varying),
        Op::Cast(ops::Cast { src, .. })
            if is_lossless_int_cast(&src.dtype(), &expr.dtype())
                && matches!(src.op(), Op::DefineVar(..) | Op::Const(..) | Op::Cast(..)) =>
        {
            signed_affine_terms(src, sign, varying)
        }
        _ => match const_leaf(expr) {
            Some(c) => c.checked_mul(sign as i128),
            None => {
                varying.push((expr.id, sign));
                Some(0)
            }
        },
    }
}

/// Constant sum when every varying term in `a + b` cancels (e.g. `l + (C - l)`).
fn affine_sum(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<i128> {
    let is_compound = |uop: &Arc<UOp>| {
        matches!(
            uop.op(),
            Op::Binary(BinaryOp::Add | BinaryOp::Mul, ..) | Op::Unary(crate::UnaryOp::Neg, ..) | Op::Cast(..)
        )
    };
    if !is_compound(a) && !is_compound(b) {
        return None;
    }
    let mut terms = SmallVec::<[(u64, i8); 4]>::new();
    let constant = signed_affine_terms(a, 1, &mut terms)?.checked_add(signed_affine_terms(b, 1, &mut terms)?)?;
    if !fits_in_dtype(constant, &a.dtype()) {
        return None;
    }
    terms.sort_unstable_by_key(|&(id, _)| id);
    let mut i = 0;
    while i < terms.len() {
        let id = terms[i].0;
        let mut net: i32 = 0;
        while i < terms.len() && terms[i].0 == id {
            net = net.checked_add(terms[i].1 as i32)?;
            i += 1;
        }
        if net != 0 {
            return None;
        }
    }
    Some(constant)
}

/// Symbolic Integer - either a concrete value or a symbolic UOp expression.
///
/// # Examples
///
/// ```rust
/// # use svod_ir::{SInt, UOp, ConstValue, Op, ops};
/// # use svod_dtype::DType;
/// // Concrete dimension
/// let static_dim = SInt::from(32);
/// assert!(static_dim.is_const());
/// assert_eq!(static_dim.as_const(), Some(32));
///
/// // Symbolic dimension - use DefineVar for truly dynamic dimensions
/// let batch_size = UOp::new(
///     Op::DefineVar(ops::DefineVar { name: "batch".to_string(), min_val: 1, max_val: 1024 }),
///     DType::Int32,
/// );
/// let dynamic_dim = SInt::from(batch_size);
/// assert!(!dynamic_dim.is_const());
/// ```
#[derive(Debug, Clone)]
pub enum SInt {
    /// Concrete compile-time constant dimension.
    Const(usize),

    /// Symbolic runtime expression (must have dtype Index or Int).
    Symbolic(Arc<UOp>),

    /// Infer this dimension from the total element count (reshape -1 placeholder).
    Infer,
}

// Manual implementations using stable ID equality for Symbolic (consistent with hash consing)
impl PartialEq for SInt {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (SInt::Const(a), SInt::Const(b)) => a == b,
            (SInt::Symbolic(a), SInt::Symbolic(b)) => a.id == b.id,
            (SInt::Infer, SInt::Infer) => true,
            _ => false,
        }
    }
}

impl Eq for SInt {}

impl std::hash::Hash for SInt {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            SInt::Const(v) => v.hash(state),
            SInt::Symbolic(uop) => uop.id.hash(state),
            SInt::Infer => {}
        }
    }
}

impl fmt::Display for SInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SInt::Const(v) => write!(f, "{v}"),
            SInt::Symbolic(_) => write!(f, "<symbolic>"),
            SInt::Infer => write!(f, "-1"),
        }
    }
}

impl SInt {
    /// Materialize this dimension for arithmetic without narrowing symbolic values.
    pub fn arithmetic_uop(&self) -> Arc<UOp> {
        match self {
            SInt::Const(v) => UOp::index_const(*v as i64),
            SInt::Symbolic(uop) => uop.clone(),
            SInt::Infer => panic!("cannot convert SInt::Infer to UOp - resolve -1 first"),
        }
    }

    fn arithmetic_pair(&self, rhs: &SInt) -> (Arc<UOp>, Arc<UOp>) {
        match (self, rhs) {
            (SInt::Const(_), SInt::Symbolic(value)) => (self.to_uop(value.dtype()), value.clone()),
            (SInt::Symbolic(value), SInt::Const(_)) => (value.clone(), rhs.to_uop(value.dtype())),
            _ => (self.arithmetic_uop(), rhs.arithmetic_uop()),
        }
    }

    /// Check if this is a concrete constant.
    pub fn is_const(&self) -> bool {
        matches!(self, SInt::Const(_))
    }

    /// Check if this is an infer placeholder (-1).
    pub fn is_infer(&self) -> bool {
        matches!(self, SInt::Infer)
    }

    /// Check if this is a symbolic expression.
    pub fn is_symbolic(&self) -> bool {
        matches!(self, SInt::Symbolic(_))
    }

    /// Get concrete value if this is a constant, None otherwise.
    pub fn as_const(&self) -> Option<usize> {
        match self {
            SInt::Const(v) => Some(*v),
            SInt::Symbolic(_) | SInt::Infer => None,
        }
    }

    /// Maximum bound (Tinygrad's `x.vmax`).
    ///
    /// For `Const` returns the value. For `Symbolic` returns the symbolic
    /// expression's `vmax` if it resolves to a non-negative integer, and
    /// `None` otherwise so callers can fall back to the worst case rather
    /// than silently treating distinct degenerate ranges as equal. For
    /// `Infer` returns `None`.
    pub fn vmax(&self) -> Option<usize> {
        match self {
            SInt::Const(v) => Some(*v),
            SInt::Symbolic(uop) => match uop.vmax() {
                crate::ConstValue::Int(v) if *v >= 0 => Some(*v as usize),
                crate::ConstValue::UInt(v) => Some(*v as usize),
                _ => None,
            },
            SInt::Infer => None,
        }
    }

    /// Get symbolic UOp if this is symbolic, None otherwise.
    pub fn as_symbolic(&self) -> Option<&Arc<UOp>> {
        match self {
            SInt::Symbolic(uop) => Some(uop),
            SInt::Const(_) | SInt::Infer => None,
        }
    }

    /// Factor a symbolic dimension into `(scale, base)` where `scale` is a
    /// positive constant multiplier peeled through lossless integer casts and
    /// `base` is the canonical inner symbolic node (verified against `vmax`).
    pub fn factor_positive_scale(&self) -> Option<(usize, Arc<UOp>)> {
        let SInt::Symbolic(u) = self else { return None };
        let orig_vmax = self.vmax();
        let (scale, cur) = peel_pos_const_mul(u, true);
        let base = strip_lossless_int_casts(cur);
        if matches!(base.op(), Op::Const(..)) || const_leaf(base).is_some() {
            return None;
        }
        if scale > 1 {
            let base_vmax = SInt::Symbolic(base.clone()).vmax()?;
            if orig_vmax != scale.checked_mul(base_vmax) {
                return Some((1, strip_lossless_int_casts(u).clone()));
            }
        }
        Some((scale, base.clone()))
    }

    fn sub_fallback(&self, rhs: &SInt) -> SInt {
        let (a, b) = self.arithmetic_pair(rhs);
        // A provably negative extent is the same caller bug as in the concrete arm.
        if let Some(diff) = affine_difference(&a, &b) {
            assert!(diff >= 0, "SInt subtraction underflow: {self} - {rhs} = {diff}");
            return SInt::Const(diff as usize);
        }
        SInt::Symbolic(a.try_sub(&b).unwrap())
    }

    /// Convert to UOp (const or passthrough). Panics on Infer.
    pub fn to_uop(&self, dtype: svod_dtype::DType) -> Arc<UOp> {
        match self {
            SInt::Const(v) => UOp::const_(dtype, crate::ConstValue::Int(*v as i64)),
            SInt::Symbolic(uop) => {
                if uop.dtype() != dtype {
                    uop.cast(dtype)
                } else {
                    uop.clone()
                }
            }
            SInt::Infer => panic!("cannot convert SInt::Infer to UOp — resolve -1 first"),
        }
    }

    /// Try to simplify symbolic expression to concrete value if possible.
    ///
    /// For const values, returns self. For symbolic, attempts to evaluate
    /// if it's a constant expression. No full symbolic simplification —
    /// that's deferred to the pipeline (matching Tinygrad).
    pub fn simplify(&self) -> Self {
        match self {
            SInt::Const(_) | SInt::Infer => self.clone(),
            SInt::Symbolic(uop) => {
                // A cast around a constant is representation-only; STACK lane
                // unification is one source of them.
                let mut node = uop;
                while let crate::Op::Cast(ops::Cast { src, .. }) = node.op() {
                    node = src;
                }
                match node.op() {
                    crate::Op::Const(const_hash) => match const_hash.0 {
                        crate::ConstValue::Int(v) if v >= 0 => SInt::Const(v as usize),
                        crate::ConstValue::UInt(v) => SInt::Const(v as usize),
                        _ => self.clone(),
                    },
                    _ => self.clone(),
                }
            }
        }
    }

    /// Ceiling division: ceildiv(a, b) = (a + b - 1) / b.
    /// Both operands must be positive. Panics on Infer.
    pub fn ceildiv(&self, rhs: &SInt) -> SInt {
        (self + rhs - 1usize) / rhs
    }

    /// Maximum of two SInt values. Panics on Infer.
    pub fn smax(&self, rhs: &SInt) -> SInt {
        match (self, rhs) {
            (SInt::Infer, _) | (_, SInt::Infer) => {
                panic!("smax on SInt::Infer — resolve -1 before computing")
            }
            (SInt::Const(a), SInt::Const(b)) => SInt::Const(*a.max(b)),
            _ => {
                if self == rhs {
                    return self.clone();
                }

                let (a, b) = self.arithmetic_pair(rhs);

                if symbolic_contains_max_term(&a, &b) {
                    return self.clone();
                }
                if symbolic_contains_max_term(&b, &a) {
                    return rhs.clone();
                }

                if let (Some(a_min), Some(a_max), Some(b_min), Some(b_max)) =
                    (const_to_i128(a.vmin()), const_to_i128(a.vmax()), const_to_i128(b.vmin()), const_to_i128(b.vmax()))
                {
                    if a_min >= b_max {
                        return self.clone();
                    }
                    if b_min >= a_max {
                        return rhs.clone();
                    }
                }

                SInt::Symbolic(a.try_max(&b).unwrap())
            }
        }
    }

    /// Minimum of two SInt values. Panics on Infer.
    /// Follows Tinygrad: `min(a, b) = -max(-a, -b)`.
    pub fn smin(&self, rhs: &SInt) -> SInt {
        match (self, rhs) {
            (SInt::Infer, _) | (_, SInt::Infer) => {
                panic!("smin on SInt::Infer — resolve -1 before computing")
            }
            (SInt::Const(a), SInt::Const(b)) => SInt::Const(*a.min(b)),
            _ => {
                let (a, b) = self.arithmetic_pair(rhs);
                // min(a, b) = -max(-a, -b)
                let neg_max = a.neg().try_max(&b.neg()).unwrap();
                SInt::Symbolic(neg_max.neg())
            }
        }
    }
}

// =========================================================================
// std::ops arithmetic
// =========================================================================

macro_rules! impl_sint_binop_forwards {
    ($trait:ident, $method:ident) => {
        impl std::ops::$trait for SInt {
            type Output = SInt;
            fn $method(self, rhs: SInt) -> SInt {
                (&self).$method(&rhs)
            }
        }
        impl std::ops::$trait<&SInt> for SInt {
            type Output = SInt;
            fn $method(self, rhs: &SInt) -> SInt {
                (&self).$method(rhs)
            }
        }
        impl std::ops::$trait<SInt> for &SInt {
            type Output = SInt;
            fn $method(self, rhs: SInt) -> SInt {
                self.$method(&rhs)
            }
        }
        impl std::ops::$trait<usize> for &SInt {
            type Output = SInt;
            fn $method(self, rhs: usize) -> SInt {
                self.$method(&SInt::Const(rhs))
            }
        }
        impl std::ops::$trait<usize> for SInt {
            type Output = SInt;
            fn $method(self, rhs: usize) -> SInt {
                (&self).$method(&SInt::Const(rhs))
            }
        }
        impl std::ops::$trait<SInt> for usize {
            type Output = SInt;
            fn $method(self, rhs: SInt) -> SInt {
                (&SInt::Const(self)).$method(&rhs)
            }
        }
        impl std::ops::$trait<&SInt> for usize {
            type Output = SInt;
            fn $method(self, rhs: &SInt) -> SInt {
                (&SInt::Const(self)).$method(rhs)
            }
        }
    };
}

macro_rules! impl_sint_binop {
    ($trait:ident, $method:ident, $concrete_op:tt, $uop_method:ident) => {
        impl std::ops::$trait for &SInt {
            type Output = SInt;
            fn $method(self, rhs: &SInt) -> SInt {
                match (self, rhs) {
                    (SInt::Infer, _) | (_, SInt::Infer) => {
                        panic!("arithmetic on SInt::Infer — resolve -1 before computing")
                    }
                    (SInt::Const(a), SInt::Const(b)) => SInt::Const(a $concrete_op b),
                    (_, SInt::Const(0)) => self.clone(),
                    (SInt::Const(0), _) => rhs.clone(),
                    _ => {
                        let (a, b) = self.arithmetic_pair(rhs);
                        SInt::Symbolic(a.$uop_method(&b).unwrap())
                    }
                }
            }
        }
        impl_sint_binop_forwards!($trait, $method);
    };
}

impl std::ops::Mul for &SInt {
    type Output = SInt;
    fn mul(self, rhs: &SInt) -> SInt {
        match (self, rhs) {
            (SInt::Infer, _) | (_, SInt::Infer) => {
                panic!("arithmetic on SInt::Infer — resolve -1 before computing")
            }
            (SInt::Const(a), SInt::Const(b)) => SInt::Const(a * b),
            (_, SInt::Const(0)) | (SInt::Const(0), _) => SInt::Const(0),
            (_, SInt::Const(1)) => self.clone(),
            (SInt::Const(1), _) => rhs.clone(),
            (SInt::Const(c), SInt::Symbolic(u)) | (SInt::Symbolic(u), SInt::Const(c)) => {
                let target_dtype = u.dtype();
                let (k, base) = peel_pos_const_mul(u, false);
                if k > 1
                    && let Some(total) = c.checked_mul(k)
                    && let Ok(total_i128) = i128::try_from(total)
                    && i64::try_from(total).is_ok()
                    && fits_in_dtype(total_i128, &target_dtype)
                {
                    let (a, b) = SInt::Symbolic(base.clone()).arithmetic_pair(&SInt::Const(total));
                    return SInt::Symbolic(a.try_mul(&b).unwrap());
                }
                let (a, b) = self.arithmetic_pair(rhs);
                SInt::Symbolic(a.try_mul(&b).unwrap())
            }
            _ => {
                let (a, b) = self.arithmetic_pair(rhs);
                SInt::Symbolic(a.try_mul(&b).unwrap())
            }
        }
    }
}
impl_sint_binop_forwards!(Mul, mul);

impl_sint_binop!(Div, div, /, try_div);

impl std::ops::Add for &SInt {
    type Output = SInt;
    fn add(self, rhs: &SInt) -> SInt {
        match (self, rhs) {
            (SInt::Infer, _) | (_, SInt::Infer) => {
                panic!("arithmetic on SInt::Infer — resolve -1 before computing")
            }
            (SInt::Const(a), SInt::Const(b)) => SInt::Const(a + b),
            (_, SInt::Const(0)) => self.clone(),
            (SInt::Const(0), _) => rhs.clone(),
            _ => {
                let (a, b) = self.arithmetic_pair(rhs);
                if let Some(sum) = affine_sum(&a, &b)
                    && let Ok(val) = usize::try_from(sum)
                {
                    return SInt::Const(val);
                }
                SInt::Symbolic(a.try_add(&b).unwrap())
            }
        }
    }
}
impl_sint_binop_forwards!(Add, add);

// Sub is implemented separately to guard against usize underflow.
// SInt represents non-negative dimension sizes; concrete a - b must have a >= b.
impl std::ops::Sub for &SInt {
    type Output = SInt;
    fn sub(self, rhs: &SInt) -> SInt {
        match (self, rhs) {
            (SInt::Infer, _) | (_, SInt::Infer) => {
                panic!("arithmetic on SInt::Infer — resolve -1 before computing")
            }
            (SInt::Const(a), SInt::Const(b)) => {
                assert!(a >= b, "SInt subtraction underflow: {a} - {b} would be negative");
                SInt::Const(a - b)
            }
            (_, SInt::Const(0)) => self.clone(),
            _ if self == rhs => SInt::Const(0),
            (SInt::Symbolic(sym), SInt::Const(c2)) => {
                let inner = strip_lossless_int_casts(sym);
                if let Op::Binary(BinaryOp::Add, lhs, rhs_add) = inner.op() {
                    let folded = if let Some(c1) = const_leaf(lhs) {
                        Some((rhs_add, c1))
                    } else {
                        const_leaf(rhs_add).map(|c1| (lhs, c1))
                    };
                    if let Some((x, c1_i128)) = folded
                        && let Ok(c1) = usize::try_from(c1_i128)
                        && c1 >= *c2
                        && can_fold_add_sub(inner, x, c1_i128, *c2)
                    {
                        if let Some(xv) = const_leaf(x) {
                            if let Some(val) = xv.checked_add((c1 - *c2) as i128).and_then(|v| usize::try_from(v).ok())
                            {
                                return SInt::Const(val);
                            }
                        } else {
                            let outer_dtype = sym.dtype();
                            let x_typed = if x.dtype() != outer_dtype { x.cast(outer_dtype) } else { x.clone() };
                            let base = SInt::from(x_typed);
                            return if c1 == *c2 { base } else { base + SInt::Const(c1 - *c2) };
                        }
                    }
                }
                self.sub_fallback(rhs)
            }
            _ => self.sub_fallback(rhs),
        }
    }
}
impl_sint_binop_forwards!(Sub, sub);

// =========================================================================
// Conversions
// =========================================================================

impl From<usize> for SInt {
    fn from(value: usize) -> Self {
        SInt::Const(value)
    }
}

impl From<isize> for SInt {
    /// Converts isize to SInt. `-1` becomes `SInt::Infer` (reshape inference placeholder).
    /// Panics on other negative values.
    fn from(value: isize) -> Self {
        if value == -1 {
            SInt::Infer
        } else {
            assert!(value >= 0, "negative dimension {value} is invalid (only -1 for inference is allowed)");
            SInt::Const(value as usize)
        }
    }
}

impl From<&isize> for SInt {
    fn from(value: &isize) -> Self {
        SInt::from(*value)
    }
}

impl From<i32> for SInt {
    fn from(value: i32) -> Self {
        if value == -1 {
            SInt::Infer
        } else {
            assert!(value >= 0, "negative dimension {value} is invalid (only -1 for inference is allowed)");
            SInt::Const(value as usize)
        }
    }
}

impl From<&i32> for SInt {
    fn from(value: &i32) -> Self {
        SInt::from(*value)
    }
}

impl From<i64> for SInt {
    fn from(value: i64) -> Self {
        if value == -1 {
            SInt::Infer
        } else {
            assert!(value >= 0, "negative dimension {value} is invalid (only -1 for inference is allowed)");
            SInt::Const(value as usize)
        }
    }
}

impl From<&i64> for SInt {
    fn from(value: &i64) -> Self {
        SInt::from(*value)
    }
}

impl From<&usize> for SInt {
    fn from(value: &usize) -> Self {
        SInt::Const(*value)
    }
}

impl From<&SInt> for SInt {
    fn from(value: &SInt) -> Self {
        value.clone()
    }
}

impl From<Arc<UOp>> for SInt {
    fn from(value: Arc<UOp>) -> Self {
        // Try to extract constant value if possible
        let sint = SInt::Symbolic(value);
        sint.simplify()
    }
}

impl From<&Arc<UOp>> for SInt {
    fn from(value: &Arc<UOp>) -> Self {
        SInt::from(value.clone())
    }
}

// =========================================================================
// Shrink range conversion
// =========================================================================

/// A shrink range that may be `None` (keep dim), concrete, or symbolic.
///
/// Intermediate representation used by [`IntoShrinkRange`]. isize values
/// are preserved for negative-index resolution at the tensor layer.
#[derive(Debug, Clone)]
pub enum ShrinkRange {
    /// Keep entire dimension (identity).
    None,
    /// Concrete range with possibly-negative indices (resolved by tensor layer).
    Isize(isize, isize),
    /// SInt range (concrete or symbolic, always non-negative).
    Sint(SInt, SInt),
}

/// Trait for types convertible to a shrink range specification.
pub trait IntoShrinkRange {
    fn into_shrink_range(self) -> ShrinkRange;
}

impl IntoShrinkRange for Option<(isize, isize)> {
    fn into_shrink_range(self) -> ShrinkRange {
        match self {
            Some((b, e)) => ShrinkRange::Isize(b, e),
            ::core::option::Option::None => ShrinkRange::None,
        }
    }
}

impl IntoShrinkRange for &Option<(isize, isize)> {
    fn into_shrink_range(self) -> ShrinkRange {
        (*self).into_shrink_range()
    }
}

impl IntoShrinkRange for (isize, isize) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Isize(self.0, self.1)
    }
}

impl IntoShrinkRange for &(isize, isize) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Isize(self.0, self.1)
    }
}

// (i32, i32) → concrete range (ONNX often uses i32)
impl IntoShrinkRange for (i32, i32) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Isize(self.0 as isize, self.1 as isize)
    }
}

impl IntoShrinkRange for &(i32, i32) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Isize(self.0 as isize, self.1 as isize)
    }
}

// (usize, usize) → concrete range
impl IntoShrinkRange for (usize, usize) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Sint(SInt::Const(self.0), SInt::Const(self.1))
    }
}

impl IntoShrinkRange for &(usize, usize) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Sint(SInt::Const(self.0), SInt::Const(self.1))
    }
}

impl IntoShrinkRange for Option<(SInt, SInt)> {
    fn into_shrink_range(self) -> ShrinkRange {
        match self {
            Some((b, e)) => ShrinkRange::Sint(b, e),
            ::core::option::Option::None => ShrinkRange::None,
        }
    }
}

impl IntoShrinkRange for &Option<(SInt, SInt)> {
    fn into_shrink_range(self) -> ShrinkRange {
        self.clone().into_shrink_range()
    }
}

impl IntoShrinkRange for (SInt, SInt) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Sint(self.0, self.1)
    }
}

impl IntoShrinkRange for &(SInt, SInt) {
    fn into_shrink_range(self) -> ShrinkRange {
        ShrinkRange::Sint(self.0.clone(), self.1.clone())
    }
}

// =========================================================================
// Utilities
// =========================================================================

/// Compute product of SInt values.
///
/// If all values are concrete, returns Const(product).
/// Otherwise, constructs symbolic multiplication UOp.
///
/// # Examples
///
/// ```rust
/// # use svod_ir::{SInt, sint_prod};
/// let dims = vec![SInt::from(2), SInt::from(3), SInt::from(4)];
/// let result = sint_prod(&dims);
/// assert_eq!(result.as_const(), Some(24));
/// ```
pub fn sint_prod(values: &[SInt]) -> SInt {
    values.iter().fold(SInt::Const(1), |acc, v| &acc * v)
}

/// Compute maximum of SInt values (symbolic-aware).
///
/// # Examples
///
/// ```rust
/// # use svod_ir::{SInt, sint_max};
/// let a = SInt::from(10);
/// let b = SInt::from(20);
/// let result = sint_max(&[a, b]);
/// assert_eq!(result.as_const(), Some(20));
/// ```
pub fn sint_max(values: &[SInt]) -> SInt {
    assert!(!values.is_empty(), "sint_max requires at least one value");
    values.iter().skip(1).fold(values[0].clone(), |acc, v| acc.smax(v))
}

/// Compute minimum of SInt values (symbolic-aware).
///
/// Note: Currently falls back to first element for symbolic cases since
/// UOp::try_min_op is not yet implemented.
///
/// # Examples
///
/// ```rust
/// # use svod_ir::{SInt, sint_min};
/// let a = SInt::from(10);
/// let b = SInt::from(20);
/// let result = sint_min(&[a, b]);
/// assert_eq!(result.as_const(), Some(10));
/// ```
pub fn sint_min(values: &[SInt]) -> SInt {
    assert!(!values.is_empty(), "sint_min requires at least one value");
    values.iter().skip(1).fold(values[0].clone(), |acc, v| acc.smin(v))
}
