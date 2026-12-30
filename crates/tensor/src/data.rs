use bon::bon;
use snafu::ResultExt;
use std::sync::Arc;

use svod_device::{Buffer, registry};
use svod_dtype::DType;
use svod_dtype::ext::HasDType;
use svod_ir::{DeviceSpec, SInt, UOp, shape::Shape};

use crate::Tensor;
use crate::error::*;
use crate::tensor_registry;
use svod_dtype::default_device::default_device;

#[bon]
impl Tensor {
    /// Create tensor from slice on the active default device (CPU unless
    /// overridden via `set_default_device` or the `SVOD_DEVICE` env var).
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0]);
    /// ```
    pub fn from_slice<T: HasDType, C: AsRef<[T]>>(source: C) -> Self {
        let source = source.as_ref();
        Self::from_bytes_shaped(
            unsafe { std::slice::from_raw_parts(source.as_ptr() as *const u8, source.len() * T::DTYPE.bytes()) },
            &[source.len()],
            T::DTYPE,
            default_device(),
        )
    }

    /// Create tensor from slice with explicit device specification using builder pattern.
    #[builder]
    pub fn from_slice_with<T: HasDType, C: AsRef<[T]>>(
        source: C,
        #[builder(default = default_device())] device: DeviceSpec,
    ) -> Self {
        let source = source.as_ref();
        Self::from_bytes_shaped(
            unsafe { std::slice::from_raw_parts(source.as_ptr() as *const u8, source.len() * T::DTYPE.bytes()) },
            &[source.len()],
            T::DTYPE,
            device,
        )
    }
}

impl Tensor {
    /// Core: create a tensor from raw bytes with a known shape.
    ///
    /// Builds the buffer UOp with the target shape directly — no reshape,
    /// so the returned tensor retains its buffer for zero-copy `array_view`.
    /// Routes to whichever allocator the registry returns for `device`; for
    /// AMD this means data is mmapped through the host-visible VRAM aperture
    /// and the GPU sees the buffer directly.
    fn from_bytes_shaped(bytes: &[u8], shape: &[usize], dtype: DType, device: DeviceSpec) -> Self {
        Self::from_bytes_shaped_spec(bytes, shape, dtype, device, Default::default())
    }

    /// `from_bytes_shaped` with an explicit
    /// [`svod_device::BufferSpec`]. `cpu_access: false` keeps the buffer
    /// device-local (no host mapping): the init bytes and any later host
    /// access stage through the backend's copy engine (`copyin`/`copyout`),
    /// and device→device `copy_from` stays on-device. For state buffers the
    /// host shouldn't observe.
    pub fn from_bytes_shaped_spec(
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
        device: DeviceSpec,
        spec: svod_device::BufferSpec,
    ) -> Self {
        let numel: usize = shape.iter().product();
        let ir_shape = Shape::from_iter(shape.iter().map(|&d| SInt::Const(d)));

        let buffer_uop = UOp::new_buffer(device, numel, dtype.clone());

        let allocator = registry::registry().get(&device).unwrap_or_else(|e| {
            panic!(
                "Failed to get allocator for {device:?}: {e}\n\
                 Hint: set SVOD_DEVICE=CPU (or unset it) to fall back to the CPU backend."
            )
        });

        let mut buffer = Buffer::new(allocator, dtype.clone(), shape.to_vec(), spec);
        buffer.copyin(bytes).expect("Buffer write always successful");

        let buffer_arc = Arc::new(buffer);
        let uop = buffer_uop.try_reshape(&ir_shape).expect("shape matches element count");

        tensor_registry::first_bind(&buffer_uop, buffer_arc);
        Self::with_entry(tensor_registry::register_tensor(uop))
    }

    /// [`Tensor::empty_dynamic`] whose storage is of class `spec` on the
    /// default device, bound now and allocated when a plan first runs over
    /// it. With `cpu_access: false` it is device-local: the host reads it
    /// through `copyout` (`as_vec`), never a mapping (`array_view`).
    #[track_caller]
    pub fn empty_dynamic_spec(shape: &[SInt], dtype: DType, spec: svod_device::BufferSpec) -> Result<Self> {
        let numel: usize = shape.iter().map(crate::sint_vmax).product();
        if numel == 0 {
            return Ok(Self::empty_dynamic(shape, dtype));
        }
        let device = svod_dtype::default_device::default_device();
        let allocator = registry::registry().get(&device).context(DeviceSnafu)?;
        let buffer_uop = UOp::new_buffer(device, numel, dtype.clone());
        let uop = buffer_uop.try_reshape(&Shape::from_iter(shape.iter().cloned())).context(UOpSnafu)?;
        let buffer = Arc::new(Buffer::new(allocator, dtype, vec![numel], spec));
        tensor_registry::first_bind(&buffer_uop, buffer);
        Ok(Self::with_entry(tensor_registry::register_tensor(uop)))
    }

    /// Weight-loading constructor: weights with the same checkpoint
    /// provenance share ONE immutable device storage across model instances
    /// (see [`crate::weight_cache`]). The tensor still gets its own BUFFER
    /// UOp identity; sharing is at the storage level, so the planner and
    /// `replicate` treat it like any other pre-allocated read-only input.
    pub fn from_shared_weight(key: crate::weight_cache::WeightKey, bytes: &[u8]) -> Result<Self> {
        let numel: usize = key.shape.iter().product();
        let expected = numel * key.dtype.bytes();
        if bytes.len() != expected {
            return Err(ErrorKind::IrConstruction {
                details: format!("from_shared_weight: data length {} != expected {expected}", bytes.len()),
            }
            .into());
        }
        let ir_shape = Shape::from_iter(key.shape.iter().map(|&d| SInt::Const(d)));
        let (device, dtype) = (key.device, key.dtype.clone());
        let buffer_arc = crate::weight_cache::shared_weight_buffer(key, bytes);
        let buffer_uop = UOp::new_buffer(device, numel, dtype);
        let uop = buffer_uop.try_reshape(&ir_shape).expect("shape matches element count");
        tensor_registry::first_bind(&buffer_uop, buffer_arc);
        Ok(Self::with_entry(tensor_registry::register_tensor(uop)))
    }

    /// Create tensor from raw bytes with explicit dtype and shape.
    ///
    /// The bytes are interpreted as little-endian values of the given dtype.
    /// Length must equal `product(shape) * dtype.bytes()`.
    /// Used for types without a native Rust representation (Float16, BFloat16, FP8).
    pub fn from_raw_bytes(data: &[u8], shape: &[usize], dtype: DType) -> Result<Self> {
        let numel: usize = shape.iter().product();
        let expected_bytes = numel * dtype.bytes();
        if data.len() != expected_bytes {
            return Err(ErrorKind::IrConstruction {
                details: format!(
                    "from_raw_bytes: data length {} != expected {} ({} elements * {} bytes)",
                    data.len(),
                    expected_bytes,
                    numel,
                    dtype.bytes()
                ),
            }
            .into());
        }
        Ok(Self::from_bytes_shaped(data, shape, dtype, default_device()))
    }

    /// Create tensor from an ndarray (owned `Array` or `ArrayView`).
    ///
    /// When the array is already C-contiguous, uses the backing slice directly
    /// (no intermediate allocation). Falls back to `.iter().cloned().collect()`
    /// for Fortran-order or non-contiguous layouts.
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// # use ndarray::array;
    /// let t = Tensor::from_ndarray(&array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    /// let view = t.array_view::<f32>().unwrap();
    /// assert_eq!(view[[1, 2]], 6.0);
    /// ```
    pub fn from_ndarray<T, S, D>(array: &ndarray::ArrayBase<S, D>) -> Self
    where
        T: HasDType + Clone,
        S: ndarray::Data<Elem = T>,
        D: ndarray::Dimension,
    {
        let shape: Vec<usize> = array.shape().to_vec();
        if array.is_empty() {
            let t = Self::empty_zero(T::DTYPE);
            if shape.len() <= 1 {
                return t;
            }
            let isize_shape: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
            return t.try_reshape(&isize_shape).expect("empty reshape matches");
        }
        // Fast path: C-contiguous — use backing slice directly, no intermediate Vec
        if let Some(slice) = array.as_slice() {
            let bytes =
                unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * T::DTYPE.bytes()) };
            Self::from_bytes_shaped(bytes, &shape, T::DTYPE, default_device())
        } else {
            // Slow path: Fortran-order or non-contiguous — collect in logical order
            let data: Vec<T> = array.iter().cloned().collect();
            let bytes =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * T::DTYPE.bytes()) };
            Self::from_bytes_shaped(bytes, &shape, T::DTYPE, default_device())
        }
    }

    /// Get a handle to the underlying buffer.
    ///
    /// Returns `None` for lazy tensors that haven't been realized yet.
    /// Returns `Some(buffer)` for input tensors and realized tensors: the
    /// storage the graph's BUFFER node owns, as a handle of the caller's own.
    pub fn buffer(&self) -> Option<Buffer> {
        crate::tensor_registry::buffer_of(&self.uop().base())
    }

    /// Seal this tensor's underlying storage as immutable (one-way).
    ///
    /// Marks model weight tensors so host writes are rejected and pre-rangeify
    /// [`svod_device::GraphPlanner`] implementations can distinguish constant
    /// weights from dynamic inputs via
    /// [`svod_device::GraphPlanContext::is_immutable_buffer`].
    ///
    /// Returns `Err(ErrorKind::NoBuffer)` if the tensor has not been realized yet.
    pub fn mark_immutable(&self) -> Result<()> {
        let buffer = self.buffer().ok_or(ErrorKind::NoBuffer)?;
        buffer.mark_immutable();
        Ok(())
    }

    /// Read realized tensor data as an ndarray.
    ///
    /// The tensor must have a buffer (from `from_slice`, `realize()`, etc.).
    /// Returns error if the tensor has not been realized.
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0]);
    /// let result = t.as_ndarray::<f32>().unwrap();
    /// assert_eq!(result.shape(), &[3]);
    /// ```
    pub fn as_ndarray<T: HasDType + Default + Clone>(&self) -> Result<ndarray::ArrayD<T>> {
        use ndarray::{ArrayD, IxDyn};

        let uop = self.uop();
        let shape = uop.shape().context(UOpSnafu)?.ok_or(ErrorKind::NoShape)?;

        // Refuse symbolic shapes — matches Tinygrad: assert all_int(self.shape)
        snafu::ensure!(shape.iter().all(SInt::is_const), SymbolicShapeSnafu);
        let dims: Vec<usize> = shape.iter().filter_map(SInt::as_const).collect();

        let data = if dims.contains(&0) { vec![] } else { self.as_vec::<T>()? };
        ArrayD::from_shape_vec(IxDyn(&dims), data).context(NdarrayShapeSnafu).map_err(Into::into)
    }

    /// The tensor whose buffer holds exactly this tensor's logical elements,
    /// contiguously and in row-major order.
    ///
    /// A view (shrink, permute, pad, …) carries no buffer of its own and
    /// resolves to its *base's* buffer, which holds the base's elements — read
    /// directly it yields the wrong count in the wrong order. Anything that is
    /// not a buffer identity is therefore materialized through a contiguous
    /// copy. A tensor with nothing realized upstream is returned untouched so
    /// the caller still reports [`ErrorKind::NoBuffer`] rather than realizing a
    /// lazy graph behind the user's back.
    fn materialized(&self) -> Result<Self> {
        if self.uop().has_buffer_identity() || self.buffer().is_none() {
            return Ok(self.clone());
        }
        let copy = self.contiguous();
        copy.realize()?;
        Ok(copy)
    }

    /// Read realized tensor data as a flat `Vec<T>`.
    ///
    /// The tensor must have a buffer (from `from_slice`, `realize()`, etc.).
    /// Returns error if the tensor has not been realized.
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0]);
    /// let v = t.as_vec::<f32>().unwrap();
    /// assert_eq!(v, vec![1.0, 2.0, 3.0]);
    /// ```
    pub fn as_vec<T: HasDType + Default + Clone>(&self) -> Result<Vec<T>> {
        if let Ok(Some(shape)) = self.uop().shape() {
            // Refuse symbolic shapes — matches Tinygrad: assert all_int(self.shape)
            snafu::ensure!(shape.iter().all(SInt::is_const), SymbolicShapeSnafu);
            if shape.iter().any(|dim| dim.as_const() == Some(0)) {
                return Ok(vec![]);
            }
        }

        let source = self.materialized()?;
        let buffer = source.buffer().ok_or(ErrorKind::NoBuffer)?;

        if buffer.dtype() != T::DTYPE {
            return TypeMismatchSnafu { expected: T::DTYPE, actual: buffer.dtype() }.fail().map_err(Into::into);
        }

        // The logical element count — the backing allocation may be larger
        // (a `SLICE` alias, or a buffer sized to a symbolic dim's `vmax`).
        let count = source.numel().unwrap_or(buffer.size() / T::DTYPE.bytes());
        let mut data = vec![T::default(); count];
        buffer
            .copyout_prefix(unsafe {
                std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, count * T::DTYPE.bytes())
            })
            .context(DeviceSnafu)?;

        Ok(data)
    }

    /// Realize the graph if nothing behind this tensor has run yet.
    ///
    /// A tensor that already resolves to a buffer — realized, or a view of a
    /// realized base — is left alone, so a read never recompiles.
    fn realized_for_read(&self) -> Result<()> {
        if self.buffer().is_none() { self.realize() } else { Ok(()) }
    }

    /// Read this tensor as a flat `Vec<T>`, realizing it first if needed.
    ///
    /// The auto-realizing counterpart of [`as_vec`](Self::as_vec): use that one
    /// where triggering compilation would be wrong.
    ///
    /// # Examples
    /// ```
    /// # if cfg!(feature = "cpu") {
    /// # use svod_tensor::Tensor;
    /// let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0]);
    /// assert_eq!((&a + &a).unwrap().to_vec::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
    /// # }
    /// ```
    pub fn to_vec<T: HasDType + Default + Clone>(&self) -> Result<Vec<T>> {
        self.realized_for_read()?;
        self.as_vec()
    }

    /// Read this tensor as an ndarray, realizing it first if needed.
    ///
    /// The auto-realizing counterpart of [`as_ndarray`](Self::as_ndarray).
    ///
    /// # Examples
    /// ```
    /// # if cfg!(feature = "cpu") {
    /// # use svod_tensor::Tensor;
    /// # use ndarray::array;
    /// let a = Tensor::from_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]]);
    /// assert_eq!(a.matmul(&a).unwrap().to_ndarray::<f32>().unwrap(), array![[7.0f32, 10.0], [15.0, 22.0]].into_dyn());
    /// # }
    /// ```
    pub fn to_ndarray<T: HasDType + Default + Clone>(&self) -> Result<ndarray::ArrayD<T>> {
        self.realized_for_read()?;
        self.as_ndarray()
    }

    /// The single element of a one-element tensor, realizing it first if needed.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::ShapeMismatch`] unless the tensor holds exactly one element.
    ///
    /// # Examples
    /// ```
    /// # if cfg!(feature = "cpu") {
    /// # use svod_tensor::Tensor;
    /// let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0]);
    /// assert_eq!(a.sum(()).unwrap().item::<f32>().unwrap(), 6.0);
    /// # }
    /// ```
    pub fn item<T: HasDType + Default + Clone>(&self) -> Result<T> {
        let numel = self.numel()?;
        snafu::ensure!(
            numel == 1,
            ShapeMismatchSnafu { context: "item", expected: "1 element", actual: format!("{numel} elements") }
        );
        Ok(self.to_vec::<T>()?.pop().expect("a one-element tensor reads back exactly one element"))
    }

    /// Typed zero-copy view into the buffer, shaped by the tensor's logical
    /// shape when every dimension is concrete and by the storage's own shape
    /// otherwise, as a handle of the caller's own: it keeps the storage alive
    /// for as long as it lives, whatever happens to the tensor afterwards, and
    /// it indexes as the ndarray view it can also build ([`TensorView::view`]).
    /// Each index re-checks that the storage is readable — on a GPU, a wait
    /// per element — so a loop takes `view()` once.
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// # use ndarray::array;
    /// let t = Tensor::from_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]]);
    /// let view = t.array_view::<f32>().unwrap();
    /// assert_eq!(view[[0, 1]], 2.0);
    /// ```
    /// A view (shrink, permute, …) reads its base's buffer, whose contents are
    /// neither the right elements nor the right order, so only a buffer
    /// identity is viewable; use [`as_ndarray`](Self::as_ndarray) for anything
    /// else.
    pub fn array_view<T: HasDType>(&self) -> Result<TensorView<T>> {
        TensorView::new(self.storage()?, self.shape())
    }

    /// The storage behind a buffer identity: this tensor's own, or the one a
    /// plan bound to the identity when a placeholder's dependents were
    /// scheduled — as a handle the caller keeps. One snapshot of the graph
    /// for the check and the lookup: a concurrent rewrite between two reads
    /// would let them describe different graphs.
    fn storage(&self) -> Result<Arc<Buffer>> {
        let uop = self.uop();
        snafu::ensure!(uop.has_buffer_identity(), NoBufferSnafu);
        crate::tensor_registry::storage_of(&uop.base()).ok_or_else(|| ErrorKind::NoBuffer.into())
    }

    /// Run `f` under exclusive host write access to the tensor's buffer as a
    /// flat `[T]` (see [`svod_device::HostWrite`]), published when `f`
    /// returns. Same buffer-identity requirement as
    /// [`array_view`](Self::array_view): writing through a view would land the
    /// values at the wrong offsets in the base buffer.
    ///
    /// # Examples
    /// ```
    /// # use svod_tensor::Tensor;
    /// # use ndarray::array;
    /// let t = Tensor::from_ndarray(&array![[0.0f32, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    /// t.with_host_write::<f32, _>(|w| w.copy_at(5, &[42.0])).unwrap();
    /// assert_eq!(t.array_view::<f32>().unwrap()[[1, 2]], 42.0);
    /// ```
    pub fn with_host_write<T: HasDType + Copy, R>(
        &self,
        f: impl FnOnce(&mut svod_device::HostWrite<'_, T>) -> svod_device::Result<R>,
    ) -> Result<R> {
        // A fresh handle onto the shared storage: its writer flag, not the
        // borrow, keeps every other handle out while `f` runs.
        let mut buffer = (*self.storage()?).clone();
        buffer.with_host_write(f).context(DeviceSnafu).map_err(Into::into)
    }
}

/// A tensor's storage as a zero-copy host view under its logical shape, from
/// [`Tensor::array_view`]. The handle is the view's own: the device memory
/// stays mapped for as long as the view lives, whatever happens to the tensor
/// afterwards — a graph rewrite can release the node's reference at any time.
///
/// Construction validates with the one primitive every read goes through —
/// `Buffer::as_slice`, which requires a host-accessible storage of `T` and
/// fits the shape — so what constructs a view can always be read. Each read
/// re-checks what can change in between: that no host write is live and that
/// the device has finished writing.
#[derive(Clone, Debug)]
pub struct TensorView<T> {
    storage: Arc<Buffer>,
    shape: smallvec::SmallVec<[usize; 4]>,
    _t: std::marker::PhantomData<T>,
}

impl<T: HasDType> TensorView<T> {
    fn new(storage: Arc<Buffer>, logical: Result<Shape>) -> Result<Self> {
        // The tensor's logical shape when every dim is concrete; the storage's
        // own (flat) shape for a symbolic tensor.
        let shape = match logical {
            Ok(shape) if shape.iter().all(SInt::is_const) => {
                shape.iter().map(|dim| dim.as_const().expect("every dim is const")).collect()
            }
            _ => smallvec::SmallVec::from_slice(storage.shape()),
        };
        shaped_view::<T>(&storage, &shape)?;
        Ok(Self { storage, shape, _t: std::marker::PhantomData })
    }

    /// The storage as an ndarray under the view's shape.
    pub fn view(&self) -> Result<ndarray::ArrayViewD<'_, T>> {
        shaped_view::<T>(&self.storage, &self.shape)
    }

    /// The storage as one flat slice, in the view's row-major order.
    pub fn as_slice(&self) -> Result<&[T]> {
        self.storage.as_slice::<T>().context(DeviceSnafu).map_err(Into::into)
    }

    /// The logical shape the view is built under.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The storage handle the view keeps alive.
    pub fn buffer(&self) -> &Buffer {
        &self.storage
    }
}

fn shaped_view<'a, T: HasDType>(storage: &'a Buffer, shape: &[usize]) -> Result<ndarray::ArrayViewD<'a, T>> {
    ndarray::ArrayViewD::from_shape(ndarray::IxDyn(shape), storage.as_slice::<T>().context(DeviceSnafu)?)
        .context(NdarrayShapeSnafu)
        .map_err(Into::into)
}

/// Indexing as on the ndarray view, for as long as the view lives. Each index
/// re-fences the storage — on a GPU a wait per element, so a loop takes
/// [`TensorView::view`] once. An index out of bounds, a live host write or a
/// device fault panics with its reason.
impl<T: HasDType, I: ndarray::NdIndex<ndarray::IxDyn>> std::ops::Index<I> for TensorView<T> {
    type Output = T;

    fn index(&self, index: I) -> &T {
        let dim = ndarray::IxDyn(&self.shape);
        let offset = index
            .index_checked(&dim, &ndarray::Dimension::default_strides(&dim))
            .unwrap_or_else(|| panic!("index {index:?} out of bounds for a tensor of shape {dim:?}"));
        &self.as_slice().expect("the storage is readable")[offset as usize]
    }
}

/// Equality with an ndarray view of the same shape; a storage that cannot be
/// read right now compares unequal rather than failing.
impl<T: HasDType + PartialEq> PartialEq<ndarray::ArrayViewD<'_, T>> for TensorView<T> {
    fn eq(&self, other: &ndarray::ArrayViewD<'_, T>) -> bool {
        self.view().is_ok_and(|view| view == *other)
    }
}
