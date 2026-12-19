//! The encoder as one symbolic JIT plan, `GigaAmEncoderJit`: rebinding across
//! live `(b, t_q)` pairs without recompiling, frames that match the eager
//! encoding's, and batch isolation holding through it.

use super::*;
use crate::gigaam::subsampled_len;

/// How far a JIT's frames may drift from the eager encoding's, or one lane
/// arrangement's from another's.
///
/// Measured on the CPU: 0.0 for the same lanes in the same slots, 6e-8 with
/// the lanes swapped — a batch extent's offset in a kernel's tiling
/// reassociates a reduction. The bound is the eager encoder's: a leak moves a
/// frame by the output's own scale.
const JIT_DRIFT: f32 = 1e-4;

/// The mel frames the JIT is prepared for: a power of two, past the signals.
const CAPACITY: usize = 128;

/// The prepared JIT's frames are the eager encoding's — frame-major, in f32
/// whatever the encoder computes in — over the valid frames, and finite past
/// a length.
#[test]
fn the_jits_frames_are_the_eager_encodings() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let rows = [lane(&signal_of(0, n_mels), n_mels, 0, CAPACITY), lane(&signal_of(1, n_mels), n_mels, 0, CAPACITY)];
    let lengths = [SIGNALS[0], SIGNALS[1]];
    let eager = encode(&model, &rows, &lengths, CAPACITY);

    let mut jit = prepared_encoder_jit(&model, 2, CAPACITY);
    let frames = run_encoder_jit(&mut jit, model.time_quantum(), &rows, &lengths);
    for (slot, (&len, lane)) in lengths.iter().zip(&frames).enumerate() {
        let valid = config.d_model * subsampled_len(3, len);
        let drift = max_abs_delta(&lane[..valid], &eager[slot][..valid]);
        assert!(
            drift <= JIT_DRIFT,
            "lane of {len} mel frames in slot {slot}: the JIT's frames drifted from the eager ones by {drift}"
        );
        assert!(lane.iter().all(|value| value.is_finite()), "slot {slot}: a non-finite frame past the length");
    }
}

/// Through the JIT, as through the eager encoder: a lane's frames are the
/// same alone and beside another, whichever slot it sits in; a lane without
/// frames leaves its neighbour's alone; and what a lane's mel holds past its
/// length never reaches its valid frames.
#[test]
fn batch_isolation_holds_through_the_jit() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let (lengths, rows): (Vec<usize>, Vec<Vec<f32>>) =
        (0..SIGNALS.len()).map(|which| (SIGNALS[which], lane(&signal_of(which, n_mels), n_mels, 0, CAPACITY))).unzip();
    let mut jit = prepared_encoder_jit(&model, 2, CAPACITY);
    let quantum = model.time_quantum();
    let alone: Vec<Vec<f32>> = (0..rows.len())
        .map(|which| run_encoder_jit(&mut jit, quantum, &[rows[which].clone()], &[lengths[which]]).remove(0))
        .collect();
    let valid = |which: usize| config.d_model * subsampled_len(3, lengths[which]);
    let assert_same = |what: &str, which: usize, lane: &[f32]| {
        let drift = max_abs_delta(&lane[..valid(which)], &alone[which][..valid(which)]);
        assert!(drift <= JIT_DRIFT, "{what}: {drift}");
    };

    for (slots, arrangement) in [
        ([0, 1], "a long and a short lane"),
        ([1, 0], "a short and a long lane"),
        ([2, 0], "nine frames beside a long lane"),
        ([1, 2], "the two short lanes"),
    ] {
        let batch = run_encoder_jit(
            &mut jit,
            quantum,
            &[rows[slots[0]].clone(), rows[slots[1]].clone()],
            &[lengths[slots[0]], lengths[slots[1]]],
        );
        for (slot, which) in slots.into_iter().enumerate() {
            assert_same(
                &format!("{arrangement}, lane of {} mel frames in slot {slot}", lengths[which]),
                which,
                &batch[slot],
            );
        }
    }
    for (what, idle) in [
        ("zeros", vec![0.0; n_mels * CAPACITY]),
        ("a signal", rows[1].clone()),
        ("a large constant", vec![1.0e3; n_mels * CAPACITY]),
    ] {
        let batch = run_encoder_jit(&mut jit, quantum, &[rows[0].clone(), idle], &[lengths[0], 0]);
        assert_same(&format!("a lane without frames, holding {what}, beside a long one"), 0, &batch[0]);
        assert!(batch[1].iter().all(|value| value.is_finite()), "a lane without frames: a non-finite frame");
    }
    // The short lane's valid frames, then another signal where its padding is.
    let padded = short_lane_padded(n_mels, CAPACITY, Padding::Signal);
    let batch = run_encoder_jit(&mut jit, quantum, &[rows[0].clone(), padded], &[lengths[0], lengths[1]]);
    assert_same("a lane whose padding holds another signal", 1, &batch[1]);
}

/// One prepared `GigaAmEncoderJit` rebinds across `(b, t_q)` pairs without
/// recompiling, matches eager output at every pair, and preserves the live shape.
#[test]
fn the_symbolic_jit_rebinds_batch_and_time_quanta() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let quantum = config.time_quantum();
    let mut jit = prepared_encoder_jit(&model, 2, CAPACITY);
    let rows = [lane(&signal_of(0, n_mels), n_mels, 0, CAPACITY), lane(&signal_of(1, n_mels), n_mels, 0, CAPACITY)];
    let lengths = [SIGNALS[0], SIGNALS[1]];

    for &(live_b, live_t_q) in &[(1usize, 5usize), (2, 10), (1, CAPACITY / quantum), (2, CAPACITY / quantum)] {
        let live_mel = live_t_q * quantum;
        let live_sub = subsampled_len(3, live_mel);
        let mut staged = vec![0.0f32; 2 * n_mels * CAPACITY];
        let mut live_lens = Vec::with_capacity(live_b);
        let mut eager_rows = Vec::with_capacity(live_b);
        for slot in 0..live_b {
            staged[slot * n_mels * CAPACITY..][..n_mels * CAPACITY].copy_from_slice(&rows[slot]);
            live_lens.push(lengths[slot].min(live_mel));
            eager_rows.push(rows[slot].clone());
        }
        jit.mel_mut().copyin(bytemuck::cast_slice(&staged)).expect("copy mel");
        let mut lens_slot = jit.lengths_host_write::<i32>().expect("lengths slot");
        lens_slot.as_mut_slice().fill(0);
        for (dst, &len) in lens_slot.as_mut_slice().iter_mut().zip(&live_lens) {
            *dst = len as i32;
        }
        drop(lens_slot);

        jit.execute_bound(live_b as i64, live_t_q as i64).expect("execute_bound");
        let shape = jit.frames_shape().expect("frames shape");
        assert_eq!(shape, vec![live_b, live_sub, config.d_model], "live shape for (b={live_b}, t_q={live_t_q})");

        let out = jit.frames_to_vec::<f32>().expect("frames");
        let eager = encode(&model, &eager_rows, &live_lens, CAPACITY);
        for (slot, &len) in live_lens.iter().enumerate() {
            let valid = config.d_model * subsampled_len(3, len);
            let got = &out[slot * live_sub * config.d_model..][..valid];
            let drift = max_abs_delta(got, &eager[slot][..valid]);
            assert!(drift <= JIT_DRIFT, "(b={live_b}, t_q={live_t_q}) slot {slot}: drift {drift}");
        }
    }
}

/// An f16 encoder's JIT still outputs f32 frames: they are its own eager
/// frames to the bit, and the f32 encoder's within the f16 drift.
#[test]
fn an_f16_encoder_jit_outputs_f32_frames() {
    let config = test_config();
    let n_mels = config.n_mels;
    let sd = random_state_dict(&config);
    let (full, half) = (from_state_dict(&sd, &config, DType::Float32), from_state_dict(&sd, &config, DType::Float16));
    let (rows, lengths) = (
        [lane(&signal_of(0, n_mels), n_mels, 0, CAPACITY), lane(&signal_of(1, n_mels), n_mels, 0, CAPACITY)],
        [SIGNALS[0], SIGNALS[1]],
    );

    let mut jit = prepared_encoder_jit(&half, 2, CAPACITY);
    let frames = run_encoder_jit(&mut jit, half.time_quantum(), &rows, &lengths);
    assert_eq!(jit.frames().dtype(), DType::Float32);
    let eager = encode(&half, &rows, &lengths, CAPACITY);
    for (lane, want) in frames.iter().zip(&eager) {
        assert_eq!(lane, want, "the f16 JIT's frames are not its eager frames");
    }
    let full = encode(&full, &rows, &lengths, CAPACITY);
    let (mut max_drift, mut sum, mut count) = (0f32, 0f32, 0usize);
    for ((lane, want), &len) in frames.iter().zip(&full).zip(&lengths) {
        for (&a, &b) in
            lane[..config.d_model * subsampled_len(3, len)].iter().zip(&want[..config.d_model * subsampled_len(3, len)])
        {
            let drift = (a - b).abs();
            max_drift = max_drift.max(drift);
            sum += drift;
            count += 1;
        }
    }
    // The f16 bounds are `zapformer`'s; measured here at their fixture's.
    assert!(
        max_drift <= 3e-2 && sum / count as f32 <= 3e-3,
        "f16 JIT vs f32 eager: max {max_drift}, mean {}",
        sum / count as f32
    );
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(6))]

    /// Symbolic `GigaAmEncoderJit` rebinding parity across random `(live_b, live_t_q)`
    /// and per-lane valid lengths with poisoned tail values past each lane's length.
    #[test]
    fn symbolic_jit_rebinds_with_poisoned_tails(
        live_b in 1usize..=2,
        live_t_q in 1usize..=(CAPACITY / test_config().time_quantum()),
        len0_frac in 0u32..=100,
        len1_frac in 0u32..=100,
    ) {
        let config = test_config();
        let model = random_model(&config);
        let n_mels = config.n_mels;
        let quantum = config.time_quantum();
        let live_mel = live_t_q * quantum;
        let live_sub = subsampled_len(3, live_mel);
        let fracs = [len0_frac, len1_frac];
        let mut jit = prepared_encoder_jit(&model, 2, CAPACITY);

        let mut staged = vec![0.0f32; 2 * n_mels * CAPACITY];
        let mut live_lens = Vec::with_capacity(live_b);
        let mut eager_rows = Vec::with_capacity(live_b);
        for (slot, &frac) in fracs.iter().take(live_b).enumerate() {
            let len = (live_mel * frac as usize) / 100;
            let mut row = lane(&signal_of(slot, n_mels), n_mels, 0, CAPACITY);
            // Poison tail past `len` across all mel bins.
            for bin in 0..n_mels {
                for t in len..CAPACITY {
                    row[bin * CAPACITY + t] = 1.0e3;
                }
            }
            staged[slot * n_mels * CAPACITY..][..n_mels * CAPACITY].copy_from_slice(&row);
            live_lens.push(len);
            eager_rows.push(row);
        }

        jit.mel_mut().copyin(bytemuck::cast_slice(&staged)).expect("copy mel");
        let mut lens_slot = jit.lengths_host_write::<i32>().expect("lengths slot");
        lens_slot.as_mut_slice().fill(0);
        for (dst, &len) in lens_slot.as_mut_slice().iter_mut().zip(&live_lens) {
            *dst = len as i32;
        }
        drop(lens_slot);

        jit.execute_bound(live_b as i64, live_t_q as i64).expect("execute_bound");
        let shape = jit.frames_shape().expect("frames shape");
        proptest::prop_assert_eq!(shape, vec![live_b, live_sub, config.d_model]);

        let out = jit.frames_to_vec::<f32>().expect("frames");
        let eager = encode(&model, &eager_rows, &live_lens, CAPACITY);
        for (slot, &len) in live_lens.iter().enumerate() {
            let valid = config.d_model * subsampled_len(3, len);
            let got = &out[slot * live_sub * config.d_model..][..valid];
            let drift = max_abs_delta(got, &eager[slot][..valid]);
            proptest::prop_assert!(
                drift <= JIT_DRIFT,
                "(b={live_b}, t_q={live_t_q}, len={len}) slot {slot}: drift {drift}"
            );
        }
    }
}
