use crate::qwen3::SEQUENCE_TILE as TILE;
use svod_dtype::DType;

use crate::qwen3::{Qwen3Config, Qwen3Embedder, Qwen3Embedding};

const EOS: u32 = 261;

fn tiny_cfg() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 300,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        intermediate_size: 64,
        max_position_embeddings: 2 * TILE,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        attention_bias: false,
        tie_word_embeddings: true,
        pad_token_id: EOS as usize,
        dtype: DType::Float32,
    }
}

fn embedder_of(model: &Qwen3Embedding, max_batch: usize, max_len: usize) -> Qwen3Embedder {
    Qwen3Embedder::new(model.clone(), max_batch, max_len).unwrap()
}

/// A row of `len` ids ending in the end-of-text token, distinct per `seed`.
fn row(seed: u32, len: usize) -> Vec<u32> {
    (0..len - 1).map(|i| (seed * 7 + i as u32 * 13) % 250).chain([EOS]).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Rows come back in input order, unit-normalized, and each one is the same
/// vector whether it is embedded alone or packed into a plan row next to
/// other rows — which every row of this set is: three rows in two plan rows.
#[test]
fn packing_preserves_order_and_rows() {
    let rows = [row(1, 7), row(2, 2), row(3, 12)];
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let batched = embedder_of(&model, 2, TILE).embed(&rows).unwrap();
    assert_eq!(batched.len(), 3);
    for (i, out) in batched.iter().enumerate() {
        assert_eq!(out.len(), 32);
        assert!((cosine(out, out) - 1.0).abs() < 1e-4, "unit norm for row {i}");
        let alone = &embedder_of(&model, 1, TILE).embed(&rows[i..=i]).unwrap()[0];
        let c = cosine(alone, out);
        assert!(c > 1.0 - 1e-4, "row {i} depends on its batch: cosine {c}");
    }
    assert!(cosine(&batched[0], &batched[1]) < 1.0 - 1e-3, "different rows, different vectors");
}

/// A row longer than the space left in every plan row waits for the next
/// batch; the batch's bucket is its longest row's, and a row's vector does
/// not depend on which batch it landed in.
#[test]
fn rows_that_do_not_fit_spill_to_the_next_batch() {
    let long = TILE - 10;
    let rows = [row(1, 20), row(2, long), row(3, long), row(4, long), row(5, 3)];
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let (out, profile) = embedder_of(&model, 2, TILE).embed_profiled(&rows).unwrap();
    // Three long rows and a 20-token one: two plan rows take two long rows and
    // the 3-token row, the third long row and the 20-token one wait.
    assert_eq!(profile.stages.len(), 2);
    assert_eq!(profile.stages[0].name, format!("embed[2x{}]", long + 3));
    assert_eq!(profile.stages[1].name, format!("embed[2x{long}]"));
    for (i, row) in rows.iter().enumerate() {
        let alone = &embedder_of(&model, 1, TILE).embed(&[row]).unwrap()[0];
        let c = cosine(alone, &out[i]);
        assert!(c > 1.0 - 1e-4, "row {i} depends on its batch: cosine {c}");
    }
}

/// An empty row embeds as a single pad token rather than failing or reading
/// another row's slot.
#[test]
fn empty_rows_embed_as_one_pad_token() {
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let mut e = embedder_of(&model, 2, TILE);
    let out = e.embed(&[Vec::new(), row(1, 5)]).unwrap();
    let pad = &e.embed(&[vec![EOS]]).unwrap()[0];
    assert!(cosine(&out[0], pad) > 1.0 - 1e-4);
    assert!(out[0].iter().all(|x| x.is_finite()));
}

#[test]
fn rows_longer_than_max_len_are_truncated() {
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let mut e = embedder_of(&model, 1, TILE);
    let long = row(5, 2 * TILE);
    let truncated = &e.embed(&[&long]).unwrap()[0];
    let prefix = &e.embed(&[&long[..TILE]]).unwrap()[0];
    assert!(cosine(truncated, prefix) > 1.0 - 1e-4);
}

/// Short rows pack into one plan row up to the pooled-slot limit
/// (`TILE / 16` per row), so `2 · TILE / 16 + 1` rows take two batches.
#[test]
fn profiled_run_records_one_stage_per_batch() {
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let rows: Vec<Vec<u32>> = (0..2 * TILE / 16 + 1).map(|i| row(i as u32, 2)).collect();
    let (out, profile) = embedder_of(&model, 2, TILE).embed_profiled(&rows).unwrap();
    assert_eq!(out.len(), rows.len());
    assert_eq!(profile.stages.len(), 2);
    assert_eq!(profile.stages[0].name, format!("embed[2x{}]", 2 * (TILE / 16)));
    assert_eq!(profile.stages[1].name, "embed[1x2]");
}

/// `buckets` names the packing bucket of every plan execution `embed` makes,
/// in order: a row past `max_len` counts truncated, an empty one as one token.
/// Each execution runs at its live `(rows, len, slots)` on the single plan.
#[test]
fn buckets_name_each_execution() {
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let mut e = embedder_of(&model, 1, 2 * TILE);
    let rows = [row(1, TILE + 5), row(2, TILE - 10), row(3, 20), row(4, 3 * TILE), Vec::new()];
    let buckets = e.buckets(&rows);
    assert_eq!(buckets, [2 * TILE, 2 * TILE, TILE]);
    let (_, profile) = e.embed_profiled(&rows).unwrap();
    let ran: Vec<&str> = profile.stages.iter().map(|s| s.name.as_str()).collect();
    let named = [format!("embed[1x{}]", 2 * TILE), format!("embed[1x{}]", 2 * TILE - 4), "embed[1x20]".to_string()];
    assert_eq!(ran, named);
}

#[test_case::test_case(0, TILE; "an empty length takes the smallest bucket")]
#[test_case::test_case(1, TILE; "one token")]
#[test_case::test_case(TILE, TILE; "a full tile stays")]
#[test_case::test_case(TILE + 1, 2 * TILE; "one past a tile rounds up")]
#[test_case::test_case(10 * TILE, 2 * TILE; "past max_len clamps")]
fn warm_up_returns_the_bucket(len: usize, bucket: usize) {
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    assert_eq!(embedder_of(&model, 1, 2 * TILE).warm_up(len).unwrap(), bucket);
}

/// A warmed-up plan embeds rows as a cold one does: the padding run leaves
/// nothing behind in the plan's buffers.
#[test]
fn warm_up_leaves_the_plan_clean() {
    let rows = [row(1, 7), row(2, 30)];
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let cold = embedder_of(&model, 2, TILE).embed(&rows).unwrap();
    let mut warm = embedder_of(&model, 2, TILE);
    assert_eq!(warm.warm_up(30).unwrap(), TILE);
    for (i, (a, b)) in cold.iter().zip(&warm.embed(&rows).unwrap()).enumerate() {
        let c = cosine(a, b);
        assert!(c > 1.0 - 1e-4, "row {i} differs after warm-up: cosine {c}");
    }
}

/// One symbolic plan serves mixed short/medium/long batches and tail batches
/// (`live_rows < max_batch`) with parity against eager `Qwen3Embedding::encode`.
#[test]
fn single_plan_matches_eager_across_mixed_and_tail_batches() {
    use svod_tensor::Tensor;

    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();
    let max_batch = 3;
    let max_len = 2 * TILE;
    let mut embedder = embedder_of(&model, max_batch, max_len);

    // Mixed sets: single short row (tail 1 < 3), medium batch (tail 2 < 3),
    // and a full multi-length batch that packs multiple rows per plan row.
    let sets: Vec<Vec<Vec<u32>>> = vec![
        vec![row(1, 5)],
        vec![row(2, 19), row(3, 3)],
        vec![row(4, TILE + 7), row(5, TILE - 4), row(6, 25), row(7, 9), row(8, 2), row(9, 13)],
        vec![row(10, 2 * TILE), row(11, 1)],
    ];

    for (set_idx, rows) in sets.iter().enumerate() {
        let got = embedder.embed(rows).unwrap();
        assert_eq!(got.len(), rows.len());
        for (i, r) in rows.iter().enumerate() {
            let ids = Tensor::from_slice(r.iter().map(|&id| id as i32).collect::<Vec<_>>())
                .try_reshape([1isize, r.len() as isize])
                .unwrap();
            let lengths = Tensor::from_slice([r.len() as i32]);
            let want_t = model.encode(&ids, &lengths).unwrap().contiguous();
            want_t.realize().unwrap();
            let want = want_t.as_vec::<f32>().unwrap();
            let max_diff = got[i].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let c = cosine(&got[i], &want);
            assert!(
                c > 1.0 - 1e-4 && max_diff < 1e-3,
                "set {set_idx} row {i} (len {}) mismatch: cosine {c}, max_diff {max_diff}",
                r.len()
            );
        }
    }
}

#[test]
fn new_rejects_invalid_capacity() {
    use crate::qwen3::Error;
    let model = Qwen3Embedding::empty(tiny_cfg()).unwrap();

    assert!(matches!(
        Qwen3Embedder::new(model.clone(), 0, TILE),
        Err(Error::EmptyCapacity { max_batch: 0, max_len: TILE })
    ));
    assert!(matches!(Qwen3Embedder::new(model.clone(), 1, 0), Err(Error::EmptyCapacity { max_batch: 1, max_len: 0 })));
    assert!(matches!(
        Qwen3Embedder::new(model.clone(), 1, 2 * TILE + 1),
        Err(Error::ContextLength { seq_len, max_position_embeddings })
            if seq_len == 3 * TILE && max_position_embeddings == 2 * TILE
    ));
}

proptest::proptest! {
    #[test]
    fn pack_invariants_hold(
        max_batch in 1usize..=8,
        max_len_raw in 1usize..=512,
        raw_lens in proptest::collection::vec(0usize..=512, 0..=40),
    ) {
        use crate::qwen3::{SLOT_TOKENS, pack};
        let max_len = Qwen3Embedder::round_max_len(max_len_raw);
        let lens: Vec<usize> = raw_lens.into_iter().map(|l| l.min(max_len_raw).clamp(1, max_len)).collect();
        let batches = pack(&lens, max_batch);

        if lens.is_empty() {
            proptest::prop_assert!(batches.is_empty());
            return Ok(());
        }

        let mut seen = vec![0usize; lens.len()];
        for batch in &batches {
            proptest::prop_assert!(batch.bucket >= 1);
            proptest::prop_assert_eq!(batch.bucket % TILE, 0);
            proptest::prop_assert!(!batch.rows.is_empty() && batch.rows.len() <= max_batch);

            let max_slots = (batch.bucket / SLOT_TOKENS).max(1);
            let mut max_fill = 0usize;
            let mut max_row_slots = 0usize;
            for r in &batch.rows {
                proptest::prop_assert!(!r.is_empty());
                proptest::prop_assert!(r.len() <= max_slots);
                let mut fill = 0usize;
                for &idx in r {
                    seen[idx] += 1;
                    fill += lens[idx];
                    let pool_idx = fill - 1;
                    proptest::prop_assert!(pool_idx < batch.live_len);
                }
                proptest::prop_assert!(fill <= batch.bucket);
                max_fill = max_fill.max(fill);
                max_row_slots = max_row_slots.max(r.len());
            }
            proptest::prop_assert_eq!(batch.live_len, max_fill);
            proptest::prop_assert_eq!(batch.live_slots, max_row_slots);
        }
        proptest::prop_assert!(seen.into_iter().all(|c| c == 1));
    }
}
