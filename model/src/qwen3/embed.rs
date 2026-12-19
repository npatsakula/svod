//! Token rows → embeddings: pack rows into a single symbolic JIT plan and run it.
//!
//! Tokenization is the caller's: rows are the ids the reference tokenizer
//! produces, each ending in its end-of-text token. Rows are taken longest
//! first, `max_batch` plan rows at a time, into the smallest length bucket
//! (a multiple of [`SEQUENCE_TILE`], up to `max_len`) that holds the
//! longest of them; the shorter rows that follow fill the space left in each
//! plan row (first fit), so a batch of short texts costs what its tokens do,
//! not what `max_batch` full rows would. One symbolic plan is eagerly prepared
//! at construction at capacity `[max_batch, max_len]` / `[max_batch, max_slots]`,
//! and each batch executes only its live rows, live length, and live slots
//! (empty tail rows are trimmed).

use std::time::Instant;

use svod_runtime::{RunProfile, StageProfile};
use svod_tensor::PrepareConfig;

use crate::jit::InputSpec;

use super::embedder::Qwen3Embedding;
use super::error::Result;
use super::jit::Qwen3EmbeddingJit;
use super::model::SEQUENCE_TILE;

/// Tokens of row capacity per pooled slot: a plan row of `bucket` tokens holds
/// at most `bucket / SLOT_TOKENS` sequences.
const SLOT_TOKENS: usize = 16;

/// One plan execution: the packing bucket, the live sequence length and slot
/// count, and the live plan rows (empty tail rows removed), each the input rows
/// (indices into the caller's set) packed into it in order.
struct Batch {
    bucket: usize,
    live_len: usize,
    live_slots: usize,
    rows: Vec<Vec<usize>>,
}

/// Pack `lens` (every entry at least 1) into batches of at most `max_batch`
/// plan rows: longest first, each batch's bucket sized to its longest row, the
/// rest first-fit by tokens and by pooled slots. Empty trailing rows are
/// trimmed and the live length and slot counts recorded for symbolic execution.
fn pack(lens: &[usize], max_batch: usize) -> Vec<Batch> {
    let mut pending: Vec<usize> = (0..lens.len()).collect();
    pending.sort_by_key(|&i| std::cmp::Reverse(lens[i]));
    let mut batches = Vec::new();
    while let Some(&longest) = pending.first() {
        let bucket = lens[longest].next_multiple_of(SEQUENCE_TILE);
        let slots = (bucket / SLOT_TOKENS).max(1);
        let (mut fill, mut rows) = (vec![0usize; max_batch], vec![Vec::new(); max_batch]);
        pending.retain(|&i| {
            let row = (0..max_batch).find(|&r| fill[r] + lens[i] <= bucket && rows[r].len() < slots);
            match row {
                Some(r) => {
                    fill[r] += lens[i];
                    rows[r].push(i);
                    false
                }
                None => true,
            }
        });
        rows.retain(|r| !r.is_empty());
        let live_len = fill.iter().copied().max().unwrap_or(1).max(1);
        let live_slots = rows.iter().map(Vec::len).max().unwrap_or(1).max(1);
        batches.push(Batch { bucket, live_len, live_slots, rows });
    }
    batches
}

pub struct Qwen3Embedder {
    max_batch: usize,
    max_len: usize,
    pad_id: i32,
    plan: Qwen3EmbeddingJit,
}

impl Qwen3Embedder {
    /// Round `max_len` up to the [`SEQUENCE_TILE`] multiple [`Qwen3Embedder`]
    /// prepares its plan for.
    pub fn round_max_len(max_len: usize) -> usize {
        max_len.max(1).next_multiple_of(SEQUENCE_TILE)
    }

    /// Eagerly prepare the single symbolic plan at `(max_batch, max_len,
    /// max_slots)`. `max_len` is rounded up to a whole [`SEQUENCE_TILE`];
    /// longer rows are truncated to it.
    pub fn new(model: Qwen3Embedding, max_batch: usize, max_len: usize) -> Result<Self> {
        let max_batch = max_batch.max(1);
        let max_len = Self::round_max_len(max_len);
        let max_slots = (max_len / SLOT_TOKENS).max(1);
        let pad_id = model.model.config.pad_token_id as i32;
        let mut plan =
            Qwen3EmbeddingJit::new(model).with_b_bound(max_batch).with_l_bound(max_len).with_s_bound(max_slots);
        plan.prepare_with_config(
            InputSpec::i32(&[max_batch, max_len]),
            InputSpec::i32(&[max_batch, max_len]),
            InputSpec::i32(&[max_batch, max_len]),
            InputSpec::i32(&[max_batch, max_slots]),
            &PrepareConfig::device_local(),
        )?;
        Ok(Self { max_batch, max_len, pad_id, plan })
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    fn max_slots(&self) -> usize {
        (self.max_len / SLOT_TOKENS).max(1)
    }

    /// One unit-norm embedding per row, in input order.
    pub fn embed<R: AsRef<[u32]>>(&mut self, rows: &[R]) -> Result<Vec<Vec<f32>>> {
        self.run(rows, None)
    }

    /// [`embed`](Self::embed) with one profiled stage per batch.
    pub fn embed_profiled<R: AsRef<[u32]>>(&mut self, rows: &[R]) -> Result<(Vec<Vec<f32>>, RunProfile)> {
        let mut profile = RunProfile::default();
        let embeddings = self.run(rows, Some(&mut profile))?;
        Ok((embeddings, profile))
    }

    /// The length bucket of each plan execution [`embed`](Self::embed) makes
    /// for `rows`, in order. All batches share the single symbolic plan and
    /// execute at their live `(rows, len, slots)`.
    pub fn buckets<R: AsRef<[u32]>>(&self, rows: &[R]) -> Vec<usize> {
        pack(&self.lens(rows), self.max_batch).iter().map(|batch| batch.bucket).collect()
    }

    /// Execute the single symbolic plan once on padding at `live_rows = 1`,
    /// `live_len = len.clamp(1, max_len)`, `live_slots = 1`: prepare compiles
    /// and tunes, while the first execute captures the graph, makes the plan's
    /// context and leases queues. Returns the rounded packing bucket for `len`.
    pub fn warm_up(&mut self, len: usize) -> Result<usize> {
        let live_len = len.clamp(1, self.max_len);
        let bucket = live_len.next_multiple_of(SEQUENCE_TILE);
        self.execute(&[], &[], &Batch { bucket, live_len, live_slots: 1, rows: Vec::new() }, None)?;
        Ok(bucket)
    }

    /// Each row's token count as the plans see it: truncated to `max_len`, an
    /// empty row embedding as one pad token.
    fn lens<R: AsRef<[u32]>>(&self, rows: &[R]) -> Vec<usize> {
        rows.iter().map(|r| r.as_ref().len().clamp(1, self.max_len)).collect()
    }

    fn run<R: AsRef<[u32]>>(&mut self, rows: &[R], mut profile: Option<&mut RunProfile>) -> Result<Vec<Vec<f32>>> {
        let rows: Vec<&[u32]> = rows.iter().map(|r| &r.as_ref()[..r.as_ref().len().min(self.max_len)]).collect();
        let lens = self.lens(&rows);
        let mut out = vec![Vec::new(); rows.len()];
        for batch in pack(&lens, self.max_batch) {
            let live_rows = batch.rows.len();
            let live_slots = batch.live_slots;
            let flat = self.execute(&rows, &lens, &batch, profile.as_deref_mut())?;
            let dim = flat.len() / (live_rows * live_slots);
            for (r, packed) in batch.rows.iter().enumerate() {
                for (slot, &i) in packed.iter().enumerate() {
                    let at = (r * live_slots + slot) * dim;
                    out[i] = flat[at..at + dim].to_vec();
                }
            }
        }
        Ok(out)
    }

    /// Run `batch` (indices into `rows` and `lens`) through the prepared
    /// symbolic plan: the flat `[live_rows · live_slots, D]` embeddings.
    fn execute(
        &mut self,
        rows: &[&[u32]],
        lens: &[usize],
        batch: &Batch,
        profile: Option<&mut RunProfile>,
    ) -> Result<Vec<f32>> {
        let (max_len, pad_id) = (self.max_len, self.pad_id);
        let max_slots = self.max_slots();
        let live_rows = batch.rows.len().max(1);
        let live_len = batch.live_len.clamp(1, max_len);
        let live_slots = batch.live_slots.clamp(1, max_slots);
        let jit = &mut self.plan;
        // Padding: pad tokens at position 0, each its own segment (a token
        // always sees itself), pooled nowhere.
        let ids_len = live_rows * max_len;
        let pool_len = live_rows * max_slots;
        let mut ids = vec![pad_id; ids_len];
        let mut positions = vec![0i32; ids_len];
        let mut seg_start: Vec<i32> = (0..ids_len).map(|j| (j % max_len) as i32).collect();
        let mut pool_idx = vec![0i32; pool_len];
        for (r, packed) in batch.rows.iter().enumerate() {
            let row_base = r * max_len;
            let mut col = 0usize;
            for (slot, &i) in packed.iter().enumerate() {
                for (j, &id) in rows[i].iter().enumerate() {
                    ids[row_base + col + j] = id as i32;
                    positions[row_base + col + j] = j as i32;
                }
                seg_start[row_base + col..row_base + col + lens[i]].fill(col as i32);
                col += lens[i];
                pool_idx[r * max_slots + slot] = (col - 1) as i32;
            }
        }
        let write = |input: crate::jit::Result<crate::jit::rt::HostWrite<'_, i32>>, data: &[i32]| {
            input?.copy_at(0, data).map_err(crate::jit::JitError::from)
        };
        write(jit.input_ids_host_write::<i32>(), &ids)?;
        write(jit.positions_host_write::<i32>(), &positions)?;
        write(jit.seg_start_host_write::<i32>(), &seg_start)?;
        write(jit.pool_idx_host_write::<i32>(), &pool_idx)?;
        let started = Instant::now();
        match profile {
            Some(profile) => {
                let kernels = jit.execute_with_vars_profiled(&[
                    ("b", live_rows as i64),
                    ("l", live_len as i64),
                    ("s", live_slots as i64),
                ])?;
                let name = format!("embed[{live_rows}x{live_len}]");
                profile.stages.push(StageProfile::gpu(name, started.elapsed(), kernels));
            }
            None => jit.execute_bound(live_rows as i64, live_len as i64, live_slots as i64)?,
        }
        Ok(jit.embeddings_to_vec::<f32>()?)
    }
}
