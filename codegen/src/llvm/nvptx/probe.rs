//! [`intrinsic_probe`]: one kernel calling every `@llvm.nvvm.*` intrinsic
//! svod writes for an arch, rendered by the builders themselves.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{AddrSpace, CudaArch, DType, ScalarDType};
use svod_ir::prelude::*;
use svod_ir::{TensorMap, TensorMapSwizzle, WmmaMetadata};

use crate::Renderer;
use crate::llvm::LlvmTextRenderer;
use crate::llvm::nvptx::ops::{
    clock64, div_approx, ex2_approx, globaltimer, red_add, shfl_bfly, shfl_down, shfl_idx, shfl_up, vote_any,
    warp_barrier,
};
use crate::llvm::nvptx::smem::{
    CpAsyncCache, bulk_store_wait, bulk_tensor_load, bulk_tensor_store, cp_async, cp_async_16, cp_async_16_zfill,
    cp_async_commit, cp_async_wait, cp_async_wait_all, cp_async_zfill, ldmatrix, mbarrier_arrive,
    mbarrier_arrive_expect, mbarrier_init, mbarrier_wait,
};
use crate::llvm::nvptx::wgmma;
use crate::llvm::nvptx::wmma::resolve_mma;

/// The probe kernel's name.
pub const PROBE_KERNEL: &str = "svod_nvvm_probe";

/// The NVPTX IR of a kernel calling every `@llvm.nvvm.*` intrinsic the
/// builders and the renderer write for `arch`: what a runtime compiles once
/// per clang to check that its LLVM still has each name and arity. Text the
/// builders render, so an intrinsic is probed by existing; the rest of the
/// NVPTX surface is inline asm pinned to the PTX ISA, which no LLVM
/// release renames — it rides along, that `ptxas` is asked too.
///
/// # Panics
/// Panics if the probe does not render: a builder regression (the unit
/// tests render it for every arch), never a toolchain condition.
pub fn intrinsic_probe(arch: CudaArch) -> String {
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink(arch)).into());
    Renderer::render(&LlvmTextRenderer::nvptx(arch), &linear, Some(PROBE_KERNEL)).expect("the NVVM probe renders").code
}

/// The `mma.sync` forms of [`resolve_mma`]: the input and accumulator dtypes,
/// the instruction depth and the registers a thread holds of A, of B and of C.
type MmaRow = (ScalarDType, ScalarDType, usize, usize, usize, usize);
const MMA_ROWS: [MmaRow; 9] = [
    (ScalarDType::Float16, ScalarDType::Float32, 8, 4, 2, 4),
    (ScalarDType::Float16, ScalarDType::Float16, 8, 4, 2, 4),
    (ScalarDType::Float16, ScalarDType::Float32, 16, 8, 4, 4),
    (ScalarDType::Float16, ScalarDType::Float16, 16, 8, 4, 4),
    (ScalarDType::BFloat16, ScalarDType::Float32, 16, 8, 4, 4),
    (ScalarDType::Float32, ScalarDType::Float32, 8, 4, 2, 4),
    (ScalarDType::Int8, ScalarDType::Int32, 32, 16, 8, 4),
    (ScalarDType::FP8E4M3, ScalarDType::Float32, 32, 16, 8, 4),
    (ScalarDType::FP8E5M2, ScalarDType::Float32, 32, 16, 8, 4),
];

/// The dtypes the sreg, float and warp statements keep their results in,
/// each a global PARAM of its own (slots 2 to 5); a product keeps its result
/// in a PARAM of its accumulator's dtype. A store per statement, so `-O3`
/// keeps every one.
const KEPT: [DType; 4] = [DType::Int32, DType::Int64, DType::Float32, DType::Bool];

/// The global PARAMs the probe takes: the bf16 storage the tensor map
/// describes, the map itself in slot 1, the kept dtypes and one PARAM per
/// `mma.sync` input dtype.
const PARAMS: usize = 10;

/// The slot of the global PARAM holding `dtype`.
fn slot_of(dtype: &DType) -> usize {
    if let Some(at) = KEPT.iter().position(|kept| kept == dtype) {
        return 2 + at;
    }
    match dtype.base() {
        ScalarDType::BFloat16 => 0,
        ScalarDType::Float16 => 6,
        ScalarDType::Int8 => 7,
        ScalarDType::FP8E4M3 => 8,
        ScalarDType::FP8E5M2 => 9,
        other => unreachable!("no PARAM for {other:?}"),
    }
}

/// A statement per intrinsic on operands of the shapes they take (a shared
/// tile, a barrier object, a tensor-map PARAM over a storage PARAM, a lane),
/// every result stored so `-O3` keeps it; gated by the SM that lowers it.
fn sink(arch: CudaArch) -> Arc<UOp> {
    let at =
        |buf: &Arc<UOp>, i: i64| UOp::index().buffer(buf.clone()).indices(vec![UOp::native_const(i)]).call().unwrap();
    let param = |dtype: &DType| UOp::param(slot_of(dtype), 64, dtype.clone(), None);
    let shared = |slot, count, dtype| UOp::buffer(slot, count, dtype, AddrSpace::Local, None);
    let (storage, tile, bars) = (param(&DType::BFloat16), shared(0, 256, DType::BFloat16), shared(1, 4, DType::UInt64));
    let (g, bar) = (at(&storage, 0), at(&bars, 0));
    let map = UOp::tensor_map_param(
        1,
        TensorMap::new(0, ScalarDType::BFloat16, [64, 32], [16, 16], TensorMapSwizzle::None).expect("a tensor map"),
    );
    let (zero, one) = (UOp::native_const(0i32), UOp::native_const(1i64));
    let f = UOp::load().index(at(&storage, 1)).call().cast(DType::Float32);
    let mut kept = [0i64; PARAMS];
    let mut keep = |dtype: &DType, value: Arc<UOp>| {
        let slot = slot_of(dtype);
        let i = kept[slot];
        kept[slot] += 1;
        at(&param(dtype), i).store(value)
    };
    let mut ops: Vec<Arc<UOp>> = vec![];
    for (axis, bound) in [("gidx0", 1), ("gidx1", 1), ("gidx2", 1), ("lidx0", 32), ("lidx1", 1), ("lidx2", 1)] {
        let read = UOp::special_dtype(UOp::native_const(bound), axis.to_string(), DType::Int32);
        ops.push(keep(&DType::Int32, read));
    }
    ops.push(keep(&DType::Float32, f.try_log2().expect("log2")));
    ops.push(keep(&DType::Float32, ex2_approx(&f)));
    ops.push(keep(&DType::Float32, div_approx(&f, &f)));
    ops.push(keep(&DType::Bool, vote_any(&f.try_cmplt(&f).expect("a compare"))));
    for shuffle in [shfl_idx as fn(&Arc<UOp>, &Arc<UOp>) -> Arc<UOp>, shfl_up, shfl_down, shfl_bfly] {
        ops.push(keep(&DType::Float32, shuffle(&f, &zero)));
    }
    ops.push(keep(&DType::Int64, globaltimer().cast(DType::Int64)));
    ops.push(keep(&DType::Int64, clock64()));
    ops.push(red_add(&g, &one));
    for (in_dt, acc_dt, k, a, b, c) in MMA_ROWS {
        if resolve_mma(arch, in_dt, acc_dt, (8, 16, k)).is_none() {
            continue;
        }
        let (in_dt, acc_dt) = (DType::Scalar(in_dt), DType::Scalar(acc_dt));
        let load = |dtype: &DType, lanes| UOp::load().index(at(&param(dtype), 2)).call().broadcast(lanes);
        let d = UOp::wmma(
            load(&in_dt, a),
            load(&in_dt, b),
            load(&acc_dt, c),
            WmmaMetadata {
                name: "WMMA_probe".to_string(),
                dims: (8, 16, k),
                dtype_in: in_dt,
                dtype_out: acc_dt.clone(),
                device: RendererDevice::CudaSm80,
                threads: 32,
                upcast_axes: None,
                reduce_axes: vec![],
            },
        );
        ops.push(keep(&acc_dt, d));
    }
    for (count, trans) in [(1, false), (2, false), (4, false), (1, true), (2, true), (4, true)] {
        for fragment in ldmatrix(&at(&tile, 0), count, trans, DType::Int32) {
            ops.push(keep(&DType::Int32, fragment));
        }
    }
    if arch.sm() >= 80 {
        let (dst, src, bytes) = (at(&tile, 0), at(&storage, 8), UOp::native_const(8i32));
        ops.push(cp_async_wait_all(smallvec![cp_async_wait(
            0,
            smallvec![cp_async_commit(smallvec![
                cp_async_16(&dst, &src),
                cp_async_16_zfill(&dst, &src, &zero),
                cp_async(&dst, &src, 16, CpAsyncCache::Ca),
                cp_async_zfill(&dst, &src, 16, &bytes, CpAsyncCache::Ca),
                cp_async(&dst, &src, 8, CpAsyncCache::Ca),
                cp_async(&dst, &src, 4, CpAsyncCache::Ca),
            ])],
        )]));
    }
    let last = ops.last().expect("a statement before the warp barrier").clone();
    ops.push(warp_barrier(&last));
    ops.push(UOp::noop().barrier(smallvec![]));
    if arch.major == 9 {
        ops.extend([
            mbarrier_init(&bar, 1),
            mbarrier_arrive_expect(&bar, 512),
            mbarrier_arrive(&bar),
            mbarrier_wait(&bar, &zero),
        ]);
        ops.push(bulk_tensor_load(&at(&tile, 0), &bar, &map, [&zero, &zero], &storage));
        ops.push(bulk_store_wait(&bulk_tensor_store(&at(&tile, 0), &map, [&zero, &zero], &at(&storage, 4))));
        ops.extend([wgmma::fence(), wgmma::commit(), wgmma::wait(0)]);
    }
    UOp::sink(ops)
}

#[cfg(test)]
#[path = "../../test/unit/llvm_nvptx_probe.rs"]
mod tests;
