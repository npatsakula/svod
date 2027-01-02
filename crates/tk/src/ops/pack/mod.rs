//! Pre-packed tile-panel preparation for dense linear contractions.
//!
//! Targets whose matrix units achieve higher throughput from pre-transposed or
//! pre-interleaved `(A, B)` panels advertise a [`PanelPackKind`] through
//! [`Target::panel_pack`](crate::atoms::Target::panel_pack). Keeping panel
//! preparation behind this module keeps [`crate::ops::linear`] and
//! [`crate::kernels::gemm`] target-agnostic and keeps runtime `Tensor` graph
//! building out of [`crate::lower::emit`].

mod arm_sme;
mod simd;

use svod_dtype::ScalarDType;
use svod_tensor::Tensor;

use crate::atoms::{Core, Device, PanelPackKind};
use crate::kernels::gemm::GemmSpec;
use crate::kernels::{Admitted, LiveRows};
use crate::tune::RawProgram;

/// Pre-pack `(a, b)` into target-native panel buffers for a `packed: true`
/// [`GemmCfg`](crate::kernels::gemm::GemmCfg) on `device`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_dense_pair(
    core: Core,
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    device: &Device,
) -> std::result::Result<(Tensor, Tensor), svod_tensor::error::Error> {
    let dtype = a.dtype().base();
    let acc_dtype = if dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
    let kind =
        device.target.panel_pack(core, dtype, acc_dtype).expect("packed GemmCfg requires a panel-packing target");
    match kind {
        PanelPackKind::ArmSme { svl_bytes } => {
            arm_sme::pack_sme_pair(a, b, m, n, k, bm, bn, halves_b, live, svl_bytes, device)
        }
        PanelPackKind::CpuSimd { .. } => simd::pack_simd_pair(a, b, m, n, k, bm, bn, halves_b, live, device),
    }
}

/// Build a scratch-benchable [`RawProgram`] for pre-packing `(A, B)` panels of
/// `spec` so the tuner measures `[pack, gemm_packed]` head-to-head against
/// unpacked `gemm` and SIMD candidates.
pub(crate) fn pack_dense_pair_raw(
    spec: &Admitted<GemmSpec>,
    dtype: ScalarDType,
    device: &Device,
) -> Option<RawProgram> {
    let cfg = spec.cfg();
    let acc_dtype = if dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
    let kind = device.target.panel_pack(cfg.core, dtype, acc_dtype)?;
    let [bm, bn, _] = cfg.tile;
    let halves_b = if spec.epilogue.gated { 2 } else { 1 };
    match kind {
        PanelPackKind::ArmSme { svl_bytes } => Some(arm_sme::pack_sme_pair_raw(
            dtype,
            spec.m,
            spec.n,
            spec.k,
            bm,
            bn,
            halves_b,
            spec.live.as_ref(),
            svl_bytes,
            device,
        )),
        PanelPackKind::CpuSimd { .. } => {
            Some(simd::pack_simd_pair_raw(dtype, spec.m, spec.n, spec.k, bm, bn, halves_b, spec.live.as_ref(), device))
        }
    }
}
