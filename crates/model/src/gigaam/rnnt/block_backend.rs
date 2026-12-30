//! Device-block RNN-T backend ([`svod_arch::rnnt::BatchBlockStep`]):
//! [`super::block::forward_block`] unrolled to a single graph-captured plan. The
//! five carried states are `state { .. }` slots, so they recycle in place inside
//! `execute()`; per block the host only reads back three small tapes + one flag.
//!
//! One backend per head. The encoder's frames reach it on the device: the
//! encoder plan's output buffer is copied into the projection plan, and the
//! projected rows into the lanes the decode reads.

use std::num::NonZeroUsize;

use snafu::ResultExt;
use svod_arch::rnnt::{BatchBlockStep, BlockTapes};

use crate::jit::{BuildSnafu, InputSpec};

use super::block::{BLOCK_STEPS, DECODE_WINDOW, RnntBlock};
use super::head::RnntHead;
use super::jit::{RnntBlockJit, RnntEncProjJit};
use super::joint::CLASS_ALIGN;

/// `W` is the WIND decode window (`super::block::forward_block`): a pure
/// performance knob, so the default is the tuned production value and tests
/// instantiate the other windows to pin that they decode identically.
pub struct RnntBlockBackend<const W: usize = DECODE_WINDOW> {
    jit: RnntBlockJit<W>,
    /// Per-batch encoder projection `[B, T, E] -> [B, T, J]`: one GEMM
    /// replaces the per-step row projection inside the block.
    proj: RnntEncProjJit,
    /// Decode lanes: the width of a wave one block runs over.
    lanes: usize,
    /// Encoder batch: the lanes one projection covers.
    batch: usize,
    max_t: usize,
    enc_hidden: usize,
    joint_hidden: usize,
    blank_id: usize,

    // Host-side tape staging (read once per block).
    tokens: Vec<i32>,
    emit: Vec<i32>,
    frames_tape: Vec<i32>,

    pub stats: BlockStats,
}

#[derive(Default, Clone, Debug)]
pub struct BlockStats {
    pub n_blocks: u64,
    /// Real (non-blank) emissions counted over the full `lanes * BLOCK_STEPS`
    /// tape, across all blocks — i.e. total emitted tokens (window-invariant).
    /// Compare against `n_blocks * lanes * BLOCK_STEPS` (tape slots) for the
    /// useful fraction; the per-lane step count `n_blocks * BLOCK_STEPS` is the
    /// separate lever a wider window cuts.
    pub steps_emitted: u64,
    /// Time inside `execute()` (graph submit; the block runs async).
    pub t_exec: std::time::Duration,
    /// Time reading back the tapes — includes the wait for the block's compute,
    /// since `execute()` does not block.
    pub t_read: std::time::Duration,
}

impl<const W: usize> RnntBlockBackend<W> {
    /// The backend of one head over `lanes` decode lanes and encoder batches of
    /// `batch` frames `[batch, max_t, d_model]`, `max_t` the encoder-frame capacity.
    pub fn from_head(
        mut head: RnntHead,
        max_symbols: NonZeroUsize,
        lanes: usize,
        batch: usize,
        max_t: usize,
    ) -> crate::jit::Result<Self> {
        // The block plan is the only consumer of the padded logits width; the
        // caller's head keeps the checkpoint shapes.
        head.joint.pad_classes(CLASS_ALIGN).boxed().context(BuildSnafu)?;
        let (pred_layers, pred_hidden) = (head.pred_rnn_layers, head.pred_hidden);
        let (joint_hidden, blank_id) = (head.joint_hidden, head.predictor.blank_id);
        let enc_hidden = head.joint.enc_w.dim_const(1).boxed().context(BuildSnafu)?;

        let config = svod_tensor::PrepareConfig::device_local();
        let (Some(batch_nz), Some(max_t_nz)) = (NonZeroUsize::new(batch), NonZeroUsize::new(max_t)) else {
            return Err(crate::jit::JitError::Build {
                source: Box::new(super::super::error::Error::EncoderConfig {
                    message: format!("batch ({batch}) and max_t ({max_t}) must be > 0"),
                }),
            });
        };
        let proj = RnntEncProjJit::builder(head.clone())
            .with_b_bound(batch_nz)
            .with_t_bound(max_t_nz)
            .prepare_with_config(InputSpec::f32(&[batch, max_t, enc_hidden]).device_local(), &config)?;

        // Inputs first, then the `state { .. }` slots (always device-local).
        let jit = RnntBlockJit::prepare_with_config(
            RnntBlock { head, max_symbols },
            InputSpec::f32(&[lanes, max_t, joint_hidden]).device_local(),
            InputSpec::i32(&[lanes, 1]),
            InputSpec::i64(&[lanes, 1]),
            InputSpec::i64(&[lanes, 1]),
            InputSpec::i32(&[lanes, 1]),
            InputSpec::f32(&[pred_layers, lanes, pred_hidden]),
            InputSpec::f32(&[pred_layers, lanes, pred_hidden]),
            &config,
        )?;

        Ok(Self {
            jit,
            proj,
            lanes,
            batch,
            max_t,
            enc_hidden,
            joint_hidden,
            blank_id,
            tokens: vec![0; lanes * BLOCK_STEPS],
            emit: vec![0; lanes * BLOCK_STEPS],
            frames_tape: vec![0; lanes * BLOCK_STEPS],
            stats: BlockStats::default(),
        })
    }

    /// Entry points of the block plan's kernels in dispatch order (structural
    /// test pins).
    #[cfg(test)]
    pub(crate) fn kernel_names(&self) -> Vec<String> {
        self.jit.prepared_kernels().iter().map(|k| k.kernel.entry_point.clone()).collect()
    }

    /// Project encoder frames `[active_batch, max_t, d_model]` from device buffer
    /// `frames` into decode lanes `lane..lane + active_batch`, running the
    /// projection with live time extent `live_t`.
    ///
    /// Requires `1 <= active_batch <= self.batch`, `1 <= live_t <= self.max_t`,
    /// and `lane + active_batch <= self.lanes`.
    pub fn bind_frames(
        &mut self,
        lane: usize,
        active_batch: usize,
        live_t: usize,
        frames: &svod_device::Buffer,
    ) -> crate::jit::Result<()> {
        let invalid = |message: String| crate::jit::JitError::Build {
            source: Box::new(super::super::error::Error::EncoderConfig { message }),
        };
        if active_batch == 0 || active_batch > self.batch {
            return Err(invalid(format!("bind_frames: active_batch ({active_batch}) must be in 1..={}", self.batch)));
        }
        if live_t == 0 || live_t > self.max_t {
            return Err(invalid(format!("bind_frames: live_t ({live_t}) must be in 1..={}", self.max_t)));
        }
        let end_lane = lane.checked_add(active_batch).filter(|&end| end <= self.lanes).ok_or_else(|| {
            invalid(format!(
                "bind_frames: lane ({lane}) + active_batch ({active_batch}) exceeds lanes ({})",
                self.lanes
            ))
        })?;
        debug_assert!(end_lane <= self.lanes);
        let in_row = self.max_t * self.enc_hidden * std::mem::size_of::<f32>();
        self.proj.enc_mut().copy_region_from(0, frames, 0, active_batch * in_row)?;
        self.proj.execute_bound(active_batch as i64, live_t as i64)?;
        // Projected rows -> the block's lanes, device->device (drains the projection).
        let out_row = self.max_t * self.joint_hidden * std::mem::size_of::<f32>();
        Ok(self.jit.enc_mut().copy_region_from(lane * out_row, self.proj.output(), 0, active_batch * out_row)?)
    }

    /// How many frames each lane of the next decode holds; 0 for a lane
    /// without one, which that lane's decode then skips.
    pub fn set_valid(&mut self, valid: &[usize]) -> crate::jit::Result<()> {
        let buf = self.jit.valid_mut();
        let needs_copyin = match buf.host_write::<i32>() {
            Ok(mut lanes) => {
                let slice = lanes.as_mut_slice();
                slice.fill(0);
                for (dst, &n) in slice.iter_mut().zip(valid) {
                    *dst = n as i32;
                }
                false
            }
            Err(svod_device::Error::NotCpuAccessible) => true,
            Err(err) => return Err(err.into()),
        };
        if needs_copyin {
            let mut host = vec![0i32; buf.size() / std::mem::size_of::<i32>()];
            for (dst, &n) in host.iter_mut().zip(valid) {
                *dst = n as i32;
            }
            buf.copyin(bytemuck::cast_slice(&host))?;
        }
        Ok(())
    }

    /// Encoder rows from the host, each `[enc_hidden]` wide and at most `max_t`
    /// long, as one batch of lanes from lane 0: uploaded, then as [`Self::bind_frames`].
    #[cfg(test)]
    pub(crate) fn bind_rows(&mut self, rows: &[Vec<f32>]) -> crate::jit::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let active_batch = rows.len();
        let row = self.max_t * self.enc_hidden;
        let mut staged = vec![0f32; active_batch * row];
        for (lane, frames) in rows.iter().enumerate() {
            staged[lane * row..lane * row + frames.len()].copy_from_slice(frames);
        }
        let live_t = rows.iter().map(|r| r.len() / self.enc_hidden).max().unwrap_or(1).max(1);
        self.proj.enc_mut().copyin_at(0, bytemuck::cast_slice(&staged))?;
        self.proj.execute_bound(active_batch as i64, live_t as i64)?;
        let projected = active_batch * self.max_t * self.joint_hidden * std::mem::size_of::<f32>();
        Ok(self.jit.enc_mut().copy_region_from(0, self.proj.output(), 0, projected)?)
    }
}

impl<const W: usize> BatchBlockStep for RnntBlockBackend<W> {
    type Error = crate::jit::JitError;

    // The trait's batch is a wave's lanes; `self.batch` is the encoder's.
    #[allow(clippy::misnamed_getters)]
    fn batch(&self) -> usize {
        self.lanes
    }

    fn block_steps(&self) -> usize {
        BLOCK_STEPS
    }

    fn run_block(&mut self) -> Result<BlockTapes<'_>, Self::Error> {
        let t0 = std::time::Instant::now();
        // `execute()` recycles the `time/prev/symbols/h/c` state slots in place,
        // so the next block reads updated state with no host-issued copy.
        self.jit.execute()?;
        let t1 = std::time::Instant::now();

        self.jit.tape().copyout_prefix(bytemuck::cast_slice_mut(&mut self.tokens))?;
        self.jit.emit().copyout_prefix(bytemuck::cast_slice_mut(&mut self.emit))?;
        self.jit.frame().copyout_prefix(bytemuck::cast_slice_mut(&mut self.frames_tape))?;
        let active_any = self.jit.active_any_to_vec::<i32>()?[0] != 0;
        let t2 = std::time::Instant::now();

        self.stats.n_blocks += 1;
        self.stats.steps_emitted += self.emit.iter().filter(|&&e| e != 0).count() as u64;
        self.stats.t_exec += t1 - t0;
        self.stats.t_read += t2 - t1;
        Ok(BlockTapes { tokens: &self.tokens, emit: &self.emit, frames: &self.frames_tape, active_any })
    }

    /// Cold start: zero every carried state, then seed `prev` with the blank id
    /// (the predictor's start-of-sequence token — the only slot whose reset
    /// value is not zero).
    fn reset(&mut self) -> Result<(), Self::Error> {
        self.jit.reset()?;
        let blanks: Vec<i64> = vec![self.blank_id as i64; self.lanes];
        self.jit.prev_mut().copyin(bytemuck::cast_slice(&blanks))?;
        Ok(())
    }
}
