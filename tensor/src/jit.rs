//! Support types for the `jit_wrapper!` macro: the input descriptor, the error
//! type, the live output-shape descriptor and the buffer helpers the generated
//! code calls.
//!
//! They live in `svod-tensor` (not in a model crate) so that any crate can host
//! a `jit_wrapper!` invocation with only `svod-tensor` in its dependency list —
//! the expansion refers to everything else through [`rt`].

use std::sync::Arc;

use snafu::Snafu;
use svod_dtype::DType;
use svod_dtype::ext::HasDType;
use svod_ir::{BinaryOp, ConstValue, Op, SInt, UOp, UnaryOp, ops};

use crate::{BoundVariable, Tensor};

/// Every path the `jit_wrapper!` expansion mentions, re-exported from one
/// place. An invoking crate needs `svod-tensor` and nothing else.
pub mod rt {
    pub use ndarray::ArrayViewD;
    pub use svod_device::{Buffer, BufferId, BufferSpec, HostWrite};
    pub use svod_dtype::ext::HasDType;
    pub use svod_ir::origin::OriginScope;
    pub use svod_runtime::{ExecutionPlan, KernelProfile, PreparedKernel, ProfileOptions};
}

/// Shape + dtype descriptor for a single JIT input. `jit_wrapper!`-generated
/// `prepare()` calls allocate zero-initialized placeholder buffers from it, so
/// callers pass shapes, not realized tensors.
#[derive(Clone, Debug)]
pub struct InputSpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// Allocate the input device-local (no host mapping). The host can still
    /// reach it through `copyin`/`copyout` (staged over the copy engine), and
    /// on-device `copy_from`/`copy_region_from` stays on-device — for
    /// recurrent state the host shouldn't observe per step. `state { .. }`
    /// slots are always allocated this way.
    pub device_local: bool,
}

impl InputSpec {
    pub fn new(shape: &[usize], dtype: DType) -> Self {
        Self { shape: shape.to_vec(), dtype, device_local: false }
    }

    pub fn f32(shape: &[usize]) -> Self {
        Self::new(shape, DType::Float32)
    }

    pub fn i32(shape: &[usize]) -> Self {
        Self::new(shape, DType::Int32)
    }

    pub fn i64(shape: &[usize]) -> Self {
        Self::new(shape, DType::Int64)
    }

    pub fn device_local(mut self) -> Self {
        self.device_local = true;
        self
    }

    /// Element count of the declared shape.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum JitError {
    #[snafu(display("JIT not prepared: call prepare() first"))]
    NotPrepared,

    #[snafu(display("input buffer not found: {name}"))]
    InputBufferNotFound { name: String },

    #[snafu(display("duplicate JIT input buffer: {name} aliases {duplicate_of} with {buffer_id:?}"))]
    DuplicateInputBuffer { name: &'static str, duplicate_of: &'static str, buffer_id: svod_device::BufferId },

    /// The plan buffer an input resolved to is not the buffer that was
    /// realized for it — cross-plan input aliasing (a concurrent prepare
    /// corrupted this input's graph identity).
    #[snafu(display("JIT input {name} resolved to a foreign plan buffer: expected {expected:?}, got {actual:?}"))]
    InputAliased { name: &'static str, expected: svod_device::BufferId, actual: svod_device::BufferId },

    /// Wraps the user-supplied error type returned by a `jit_wrapper!` build
    /// closure. Genuine `Box<dyn>` because the closure's `E` is arbitrary.
    #[snafu(display("{source}"))]
    Build { source: Box<dyn std::error::Error + Send + Sync> },

    #[snafu(display("{source}"), context(false))]
    Tensor {
        #[snafu(source(from(crate::error::Error, Box::new)))]
        source: Box<crate::error::Error>,
    },

    #[snafu(display("{source}"), context(false))]
    Device {
        #[snafu(source(from(svod_device::error::Error, Box::new)))]
        source: Box<svod_device::error::Error>,
    },

    // A multi-output `jit_wrapper!` declared `declared` outputs — its declared
    // output slots plus its state slots — but the compiled plan kept `actual`.
    // Means the scheduler fused or elided an output the `build` closure
    // returned; the positional accessors would be misaligned, so fail loud at
    // `prepare` instead. (A plain comment: snafu reads doc comments as format
    // strings, and braces in one would be parsed as arguments.)
    #[snafu(display("JIT output count mismatch: declared {declared} outputs, plan kept {actual}"))]
    OutputCountMismatch { declared: usize, actual: usize },

    /// A typed view/read asked for a dtype the buffer does not hold.
    #[snafu(display("JIT buffer dtype mismatch: view asked for {expected:?}, buffer holds {actual:?}"))]
    DtypeMismatch { expected: DType, actual: DType },

    /// A live output shape needs more elements than its buffer holds — the
    /// bound variable values exceed what the plan was compiled for.
    #[snafu(display("JIT output view of {requested} elements exceeds the {available}-element buffer"))]
    ViewOutOfBounds { requested: usize, available: usize },

    /// An output shape carried a `-1` (inferred) dimension, which has no live
    /// value to substitute.
    #[snafu(display("JIT output shape has an inferred (-1) dimension"))]
    InferredOutputDim,

    #[snafu(display("{source}"))]
    Runtime { source: svod_runtime::Error },
}

pub type Result<T> = std::result::Result<T, JitError>;

/// What every `jit_wrapper!` plan offers what feeds it: its declared inputs
/// by name, and the run. The macro implements it for every wrapper it
/// expands, so a pipeline writes one feed-and-run over `impl JitPlan` and
/// drives any model's plan, in this workspace or out of it. Inputs declared
/// as arrays are indexed rather than named, and stay off it.
pub trait JitPlan {
    /// The declared input `name`'s buffer: the next batch goes into it.
    fn input_mut(&mut self, name: &str) -> Result<&mut rt::Buffer>;

    /// A typed host view over the declared input `name`.
    fn input_host_write<T: rt::HasDType + Copy>(&mut self, name: &str) -> Result<rt::HostWrite<'_, T>>
    where
        Self: Sized;

    /// The plan, once.
    fn execute(&mut self) -> Result<()>;

    /// The plan, once, its kernels' profile in dispatch order.
    fn execute_profiled(&mut self) -> Result<Vec<rt::KernelProfile>>;
}

/// One dimension of a captured output shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    /// Compile-time constant extent.
    Const(usize),
    /// The extent is the JIT variable at `index`, backed by storage sized for
    /// `max`; the live value is the one last bound by
    /// `execute_bound`/`execute_with_vars`.
    Var { index: usize, max: usize },
    /// Compound symbolic extent expressed over the wrapper's JIT variables,
    /// backed by storage sized for `max`. Each entry in `vars` maps a
    /// referenced variable UOp (`Param`, `DefineVar`, or `Bind`) to its
    /// positional index in the binding slice passed to [`OutputShape::resolve`].
    Expr { expr: Arc<UOp>, vars: Vec<(Arc<UOp>, usize)>, max: usize },
}

/// Validated live and capacity shapes of a JIT output buffer: every axis holds
/// `live[i] <= capacity[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputLayout {
    live: Vec<usize>,
    capacity: Vec<usize>,
}

impl OutputLayout {
    /// Build a contiguous layout where live and capacity shapes are identical.
    pub fn contiguous(shape: &[usize]) -> Self {
        Self { live: shape.to_vec(), capacity: shape.to_vec() }
    }

    /// Build a layout after verifying every live extent fits inside its
    /// capacity extent.
    pub fn try_new(live: Vec<usize>, capacity: Vec<usize>) -> Result<Self> {
        debug_assert_eq!(live.len(), capacity.len());
        if live.iter().zip(&capacity).any(|(l, c)| l > c) {
            return Err(JitError::ViewOutOfBounds {
                requested: live.iter().product(),
                available: capacity.iter().product(),
            });
        }
        Ok(Self { live, capacity })
    }

    pub fn live(&self) -> &[usize] {
        &self.live
    }

    pub fn capacity(&self) -> &[usize] {
        &self.capacity
    }

    pub fn live_numel(&self) -> usize {
        self.live.iter().product()
    }

    pub fn capacity_numel(&self) -> usize {
        self.capacity.iter().product()
    }

    /// Row-major element strides of the underlying capacity-allocated buffer.
    pub fn capacity_strides(&self) -> Vec<usize> {
        let mut strides = vec![1usize; self.capacity.len()];
        let mut acc = 1usize;
        for i in (0..self.capacity.len()).rev() {
            strides[i] = acc;
            acc *= self.capacity[i];
        }
        strides
    }

    /// Whether the live hyperrectangle occupies a contiguous prefix `[0..live_numel)`
    /// of the capacity-strided buffer: true when empty or when every axis with
    /// `live[i] < capacity[i]` has outer live product `<= 1`.
    pub fn is_contiguous_prefix(&self) -> bool {
        if self.live_numel() == 0 {
            return true;
        }
        let mut outer = 1usize;
        for (&live, &cap) in self.live.iter().zip(&self.capacity) {
            if live < cap && outer > 1 {
                return false;
            }
            outer *= live;
        }
        true
    }

    /// Minimum number of leading elements in the capacity buffer covering every
    /// live coordinate (0 if `live_numel() == 0`).
    pub fn needed_capacity_elems(&self) -> usize {
        let live_numel = self.live_numel();
        if live_numel == 0 {
            return 0;
        }
        if self.is_contiguous_prefix() {
            return live_numel;
        }
        let strides = self.capacity_strides();
        let max_offset: usize = self.live.iter().zip(&strides).map(|(&l, &s)| (l - 1) * s).sum();
        max_offset + 1
    }
}

/// Collect every free variable UOp referenced inside `uop` for `Dim::Expr`
/// evaluation. Returns `false` if `uop` contains an unsupported op or a
/// variable not present in `resolve_var`.
fn collect_dim_vars(
    uop: &Arc<UOp>,
    resolve_var: &dyn Fn(&Arc<UOp>) -> Option<usize>,
    out: &mut Vec<(Arc<UOp>, usize)>,
) -> bool {
    let record = |var: &Arc<UOp>, idx: usize, out: &mut Vec<(Arc<UOp>, usize)>| {
        if !out.iter().any(|(existing, _)| existing == var) {
            out.push((var.clone(), idx));
        }
    };
    match uop.op() {
        Op::Const(_) => true,
        Op::DefineVar(_) | Op::Param(_) => {
            let Some(idx) = resolve_var(uop) else {
                return false;
            };
            record(uop, idx, out);
            true
        }
        Op::Bind(ops::Bind { var, .. }) => {
            if let Some(idx) = resolve_var(uop) {
                record(uop, idx, out);
                true
            } else {
                collect_dim_vars(var, resolve_var, out)
            }
        }
        Op::Cast(ops::Cast { src, .. }) => collect_dim_vars(src, resolve_var, out),
        Op::Unary(UnaryOp::Neg, src) => collect_dim_vars(src, resolve_var, out),
        Op::Binary(
            BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::FloorDiv
            | BinaryOp::CDiv
            | BinaryOp::FloorMod
            | BinaryOp::CMod
            | BinaryOp::Max,
            lhs,
            rhs,
        ) => collect_dim_vars(lhs, resolve_var, out) && collect_dim_vars(rhs, resolve_var, out),
        _ => false,
    }
}

/// Evaluate a symbolic dimension UOp against live variable bindings.
fn eval_dim_uop(uop: &Arc<UOp>, lookup: &dyn Fn(&Arc<UOp>) -> Option<i64>) -> Option<i64> {
    match uop.op() {
        Op::Const(cv) => match cv.0 {
            ConstValue::Int(v) => Some(v),
            ConstValue::UInt(v) => i64::try_from(v).ok(),
            ConstValue::Bool(v) => Some(i64::from(v)),
            ConstValue::Float(_) | ConstValue::Invalid => None,
        },
        Op::DefineVar(_) | Op::Param(_) => lookup(uop),
        Op::Bind(ops::Bind { var, .. }) => lookup(uop).or_else(|| eval_dim_uop(var, lookup)),
        Op::Cast(ops::Cast { src, .. }) => eval_dim_uop(src, lookup),
        Op::Unary(UnaryOp::Neg, src) => eval_dim_uop(src, lookup)?.checked_neg(),
        Op::Binary(op, lhs, rhs) => {
            let a = eval_dim_uop(lhs, lookup)?;
            let b = eval_dim_uop(rhs, lookup)?;
            match op {
                BinaryOp::Add => a.checked_add(b),
                BinaryOp::Sub => a.checked_sub(b),
                BinaryOp::Mul => a.checked_mul(b),
                BinaryOp::FloorDiv if b != 0 => {
                    let q = a.checked_div(b)?;
                    let r = a.checked_rem(b)?;
                    Some(if r != 0 && (a < 0) != (b < 0) { q - 1 } else { q })
                }
                BinaryOp::CDiv if b != 0 => a.checked_div(b),
                BinaryOp::FloorMod if b != 0 => {
                    let r = a.checked_rem(b)?;
                    Some(if r != 0 && (r < 0) != (b < 0) { r + b } else { r })
                }
                BinaryOp::CMod if b != 0 => a.checked_rem(b),
                BinaryOp::Max => Some(a.max(b)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The shape of one declared output, captured before the plan is compiled and
/// resolved against the live variable bindings afterwards.
///
/// A symbolic dimension that cannot be expressed purely over the wrapper's
/// declared variables degrades to its upper bound, which is what the buffer was
/// allocated for.
#[derive(Clone, Debug, Default)]
pub struct OutputShape {
    dims: Vec<Dim>,
    dtype: Option<DType>,
}

impl OutputShape {
    /// Capture `tensor`'s shape, resolving each symbolic dimension against
    /// `vars` (positional). Must run before `prepare_batch_with` rewrites the
    /// tensor onto its plan buffer.
    pub fn capture(tensor: &Tensor, vars: &[&BoundVariable]) -> Result<Self> {
        let var_sints: Vec<SInt> = vars.iter().map(|v| v.as_sint()).collect();
        let resolve_var =
            |uop: &Arc<UOp>| -> Option<usize> { vars.iter().position(|v| v.uop() == uop || v.variable().uop() == uop) };
        let dims = tensor
            .shape()?
            .iter()
            .map(|d| match d {
                SInt::Const(v) => Ok(Dim::Const(*v)),
                SInt::Infer => Err(JitError::InferredOutputDim),
                symbolic @ SInt::Symbolic(uop) => {
                    let max = crate::sint_vmax(symbolic);
                    if let Some(index) = var_sints.iter().position(|v| v == symbolic) {
                        return Ok(Dim::Var { index, max });
                    }
                    let mut expr_vars = Vec::new();
                    if collect_dim_vars(uop, &resolve_var, &mut expr_vars) {
                        Ok(Dim::Expr { expr: uop.clone(), vars: expr_vars, max })
                    } else {
                        Ok(Dim::Const(max))
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { dims, dtype: Some(tensor.dtype()) })
    }

    /// The live shape for the given positional variable values.
    pub fn resolve(&self, values: &[i64]) -> Vec<usize> {
        self.dims
            .iter()
            .map(|d| match d {
                Dim::Const(v) => *v,
                Dim::Var { index, .. } => values.get(*index).copied().unwrap_or(0).max(0) as usize,
                Dim::Expr { expr, vars, max } => {
                    let lookup = |uop: &Arc<UOp>| -> Option<i64> {
                        let (_, idx) = vars.iter().find(|(v, _)| v == uop)?;
                        values.get(*idx).copied()
                    };
                    eval_dim_uop(expr, &lookup).map_or(*max, |v| v.max(0) as usize)
                }
            })
            .collect()
    }

    /// The capacity shape the output buffer is laid out at (`vmax` on every
    /// symbolic dimension).
    pub fn capacity_shape(&self) -> Vec<usize> {
        self.dims
            .iter()
            .map(|d| match d {
                Dim::Const(v) => *v,
                Dim::Var { max, .. } | Dim::Expr { max, .. } => *max,
            })
            .collect()
    }

    /// Resolve both live and capacity extents against `values`, checking that
    /// every live extent fits within its allocated capacity.
    pub fn layout(&self, values: &[i64]) -> Result<OutputLayout> {
        OutputLayout::try_new(self.resolve(values), self.capacity_shape())
    }

    /// Element count of the live shape.
    pub fn numel(&self, values: &[i64]) -> usize {
        self.resolve(values).iter().product()
    }

    pub fn dims(&self) -> &[Dim] {
        &self.dims
    }

    pub fn dtype(&self) -> Option<&DType> {
        self.dtype.as_ref()
    }
}

/// Shrink `tensor`'s `axis` dimension to `0..var`, keeping the underlying
/// buffer allocated at `var`'s upper bound.
pub fn shrink_axis(tensor: &Tensor, axis: usize, var: &BoundVariable) -> Result<Tensor> {
    let rank = tensor.shape()?.len();
    let mut ranges: Vec<Option<(SInt, SInt)>> = vec![None; rank];
    if axis < rank {
        ranges[axis] = Some((SInt::Const(0), var.as_sint()));
    }
    Ok(tensor.try_shrink(ranges)?)
}

/// Shrink `tensor`'s leading dimension to the live batch value — what a
/// `batch_var b: (min, max)` declaration applies to every batched input after
/// realization. Rank-0 tensors pass through.
pub fn shrink_batch(tensor: &Tensor, b: &BoundVariable) -> Result<Tensor> {
    if tensor.shape()?.is_empty() {
        return Ok(tensor.clone());
    }
    shrink_axis(tensor, 0, b)
}

fn check_dtype<T: HasDType>(buffer: &rt::Buffer) -> Result<()> {
    let actual = buffer.dtype();
    snafu::ensure!(actual == T::DTYPE, DtypeMismatchSnafu { expected: T::DTYPE, actual });
    Ok(())
}

/// Typed read-only view over a buffer's live contiguous prefix, reshaped to
/// `shape`.
pub fn view<'a, T: HasDType>(buffer: &'a rt::Buffer, shape: &[usize]) -> Result<rt::ArrayViewD<'a, T>> {
    view_layout(buffer, &OutputLayout::contiguous(shape))
}

/// Typed read-only view over a capacity-strided output buffer, sliced to the
/// live extents in `layout`. Zero-copy: when a non-leading dim is smaller than
/// its capacity, the returned `ArrayViewD` carries capacity strides.
pub fn view_layout<'a, T: HasDType>(buffer: &'a rt::Buffer, layout: &OutputLayout) -> Result<rt::ArrayViewD<'a, T>> {
    use ndarray::ShapeBuilder;

    check_dtype::<T>(buffer)?;
    let full = buffer.as_array::<T>()?;
    let flat = full.to_slice().expect("buffer views are contiguous");
    let needed = layout.needed_capacity_elems();
    snafu::ensure!(needed <= flat.len(), ViewOutOfBoundsSnafu { requested: needed, available: flat.len() });
    let strides = layout.capacity_strides();
    let slice = &flat[..needed];
    Ok(rt::ArrayViewD::from_shape(ndarray::IxDyn(layout.live()).strides(ndarray::IxDyn(&strides)), slice)
        .expect("validated live layout fits capacity slice"))
}

/// Exclusive host write access to a host-visible input buffer as `[T]`
/// (see [`rt::HostWrite`]); it publishes its stores when dropped.
pub fn host_write<T: HasDType + Copy>(buffer: &mut rt::Buffer) -> Result<rt::HostWrite<'_, T>> {
    check_dtype::<T>(buffer)?;
    Ok(buffer.host_write::<T>()?)
}

/// Read a buffer's first `numel` elements to the host. Works for device-local
/// buffers (staged over the copy engine) where [`view`] cannot.
pub fn to_vec<T: HasDType + Default + Clone>(buffer: &rt::Buffer, numel: usize) -> Result<Vec<T>> {
    to_vec_layout(buffer, &OutputLayout::contiguous(&[numel]))
}

/// Read a capacity-strided output buffer's live elements to the host as a
/// packed `Vec<T>`. Takes a single prefix copy when the live region is a
/// contiguous prefix, and stages only up to the last live element before
/// compacting when non-leading dimensions are smaller than capacity.
pub fn to_vec_layout<T: HasDType + Default + Clone>(buffer: &rt::Buffer, layout: &OutputLayout) -> Result<Vec<T>> {
    check_dtype::<T>(buffer)?;
    let elem_bytes = T::DTYPE.bytes();
    let available = buffer.size() / elem_bytes;
    let needed = layout.needed_capacity_elems();
    snafu::ensure!(needed <= available, ViewOutOfBoundsSnafu { requested: needed, available });

    let live_numel = layout.live_numel();
    if live_numel == 0 {
        return Ok(Vec::new());
    }

    let copyout_elems = |count: usize| -> Result<Vec<T>> {
        let mut buf = vec![T::default(); count];
        let bytes = count * elem_bytes;
        // Safe: `buf` owns `count * size_of::<T>()` initialized bytes, and
        // `T::DTYPE.bytes() == size_of::<T>()` for every `HasDType` impl.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), bytes) };
        buffer.copyout_prefix(dst)?;
        Ok(buf)
    };

    if layout.is_contiguous_prefix() {
        return copyout_elems(live_numel);
    }

    let staged = copyout_elems(needed)?;
    let live = layout.live();
    let cap = layout.capacity();
    let strides = layout.capacity_strides();

    // Innermost axis with `live < cap` forms the contiguous copy chunk together
    // with all full trailing axes after it.
    let split = (0..live.len()).rev().find(|&i| live[i] < cap[i]).expect("strided layout has live < cap");
    let chunk: usize = live[split..].iter().product();
    let outer_dims = &live[..split];
    let outer_strides = &strides[..split];

    let mut out = Vec::with_capacity(live_numel);
    let mut coords = vec![0usize; outer_dims.len()];
    let mut offset = 0usize;
    loop {
        out.extend_from_slice(&staged[offset..offset + chunk]);
        let mut axis = outer_dims.len();
        while axis > 0 {
            axis -= 1;
            coords[axis] += 1;
            offset += outer_strides[axis];
            if coords[axis] < outer_dims[axis] {
                break;
            }
            offset -= coords[axis] * outer_strides[axis];
            coords[axis] = 0;
            if axis == 0 {
                return Ok(out);
            }
        }
        if outer_dims.is_empty() {
            return Ok(out);
        }
    }
}

/// Zero a state slot. No backend exposes a device-side fill, so this stages
/// host zeros through `copyin`.
pub fn zero_fill(buffer: &mut rt::Buffer) -> Result<()> {
    let zeros = vec![0u8; buffer.size()];
    Ok(buffer.copyin(&zeros)?)
}
