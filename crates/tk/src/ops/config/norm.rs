//! Row kernel configs: the rows a block of one-warp rows spans, for the
//! norms and the heads merge. They rank nothing: their kernels are one warp
//! a row and the tuner times the candidate list as given.

use crate::atoms::Target;
use crate::kernels::rows::NormCfg;

/// One warp per head row, the head split in halves a warp spreads over.
pub(crate) fn heads_candidates(d: usize) -> Vec<NormCfg> {
    if !(d.is_power_of_two() && (16..=256).contains(&d)) {
        return vec![];
    }
    ROW_WARPS.map(|br| NormCfg { br }).to_vec()
}

/// Target-aware [`heads_candidates`]: single-lane targets run one row per
/// block (`warps = 1`) vectorized over the head width.
pub(crate) fn heads_candidates_for(target: &Target, d: usize) -> Vec<NormCfg> {
    if target.is_single_lane() {
        return if d.is_power_of_two() && (16..=256).contains(&d) { vec![NormCfg { br: 1 }] } else { vec![] };
    }
    heads_candidates(d)
}

/// One warp per row, a multiple of 256 wide: a wave32 warp's 16-byte loads span
/// 256 columns, so on every target one warp holds a row in whole vectors, and
/// 2048 is 64 elements a lane.
pub fn norm_candidates(d: usize) -> Vec<NormCfg> {
    if !(d.is_multiple_of(256) && (256..=2048).contains(&d)) {
        return vec![];
    }
    ROW_WARPS.map(|br| NormCfg { br }).to_vec()
}

/// Target-aware [`norm_candidates`]: single-lane targets run one row per block
/// (`warps = 1`) vectorized across any width aligned to the target's native
/// vector lane count up to 8192.
pub(crate) fn norm_candidates_for(target: &Target, d: usize) -> Vec<NormCfg> {
    if target.is_single_lane() {
        let align = target.cpu_vec_lanes().unwrap_or(8).max(1) as usize;
        let min_d = align.max(16);
        return if d.is_multiple_of(align) && (min_d..=8192).contains(&d) { vec![NormCfg { br: 1 }] } else { vec![] };
    }
    norm_candidates(d)
}

/// Search bound: the rows (one warp each) of a row kernel's block.
const ROW_WARPS: [usize; 3] = [4, 8, 16];
