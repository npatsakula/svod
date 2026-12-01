//! The encoder as one JIT plan, `GigaAmEncoderJit`: a constant shape with no
//! symbolic variable left, frames that are the eager encoding's, and batch
//! isolation holding through it.

use svod_tensor::PrepareConfig;

use super::*;
use crate::gigaam::{GigaAmEncoderJit, subsampled_len};
use crate::jit::InputSpec;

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

/// The encoder frames a prepared JIT yields a lane.
const JIT_FRAMES: usize = CAPACITY / 4;

/// The encoder JIT of `model`, prepared for two lanes of [`CAPACITY`] mel
/// frames, its output device-local.
fn prepared(model: &GigaAm) -> GigaAmEncoderJit {
    let mut jit = GigaAmEncoderJit::new(model.clone());
    jit.prepare_with_config(
        InputSpec::f32(&[2, model.config.n_mels, CAPACITY]).device_local(),
        InputSpec::i32(&[2]),
        &PrepareConfig::device_local(),
    )
    .expect("prepare");
    jit
}

/// Run `jit` over the lanes `rows` — `[n_mels, CAPACITY]` each, at most two,
/// the slots past them empty and counted as no frames — and read its frames
/// per lane, `[frame * d_model + channel]`.
fn run(jit: &mut GigaAmEncoderJit, config: &GigaAmConfig, rows: &[Vec<f32>], lengths: &[usize]) -> Vec<Vec<f32>> {
    let (n_mels, d) = (config.n_mels, config.d_model);
    assert!(rows.len() <= 2 && rows.len() == lengths.len());
    let mut mel = vec![0.0; 2 * n_mels * CAPACITY];
    for (slot, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), n_mels * CAPACITY, "a lane's rows are padded to the capacity");
        mel[slot * n_mels * CAPACITY..][..n_mels * CAPACITY].copy_from_slice(row);
    }
    jit.mel_mut().expect("the mel slot").copyin(bytemuck::cast_slice(&mel)).expect("copy the mel in");
    let mut lengths_slot = jit.lengths_host_write::<i32>().expect("the lengths slot");
    lengths_slot.as_mut_slice().fill(0);
    for (dst, &len) in lengths_slot.as_mut_slice().iter_mut().zip(lengths) {
        *dst = len as i32;
    }
    drop(lengths_slot);
    jit.execute().expect("execute");

    let frames = jit.frames_to_vec::<f32>().expect("read the frames");
    assert_eq!(jit.frames_shape().expect("the frames' shape"), vec![2, JIT_FRAMES, d]);
    assert_eq!(frames.len(), 2 * JIT_FRAMES * d);
    (0..2).map(|slot| frames[slot * JIT_FRAMES * d..][..JIT_FRAMES * d].to_vec()).collect()
}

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

    let mut jit = prepared(&model);
    let frames = run(&mut jit, &config, &rows, &lengths);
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
#[ignore = "heavy: a JIT prepare and nine executions"]
fn batch_isolation_holds_through_the_jit() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let (lengths, rows): (Vec<usize>, Vec<Vec<f32>>) =
        (0..SIGNALS.len()).map(|which| (SIGNALS[which], lane(&signal_of(which, n_mels), n_mels, 0, CAPACITY))).unzip();
    let mut jit = prepared(&model);
    let alone: Vec<Vec<f32>> = (0..rows.len())
        .map(|which| run(&mut jit, &config, &[rows[which].clone()], &[lengths[which]]).remove(0))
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
        let batch = run(
            &mut jit,
            &config,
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
        let batch = run(&mut jit, &config, &[rows[0].clone(), idle], &[lengths[0], 0]);
        assert_same(&format!("a lane without frames, holding {what}, beside a long one"), 0, &batch[0]);
        assert!(batch[1].iter().all(|value| value.is_finite()), "a lane without frames: a non-finite frame");
    }
    // The short lane's valid frames, then another signal where its padding is.
    let mut padded = rows[1].clone();
    let other = signal(9, n_mels, CAPACITY);
    for (mel, row) in padded.chunks_mut(CAPACITY).enumerate() {
        row[lengths[1]..].copy_from_slice(&other[mel * CAPACITY + lengths[1]..][..CAPACITY - lengths[1]]);
    }
    let batch = run(&mut jit, &config, &[rows[0].clone(), padded], &[lengths[0], lengths[1]]);
    assert_same("a lane whose padding holds another signal", 1, &batch[1]);
}

/// The constant-shape JIT carries no symbolic `b` or `t`: every shape is
/// fixed by the realized input buffers, so each kernel is fully specialized —
/// which lets the schedule heuristics pick their tilings and a graph capture
/// collapse the dispatch to one doorbell.
#[test]
#[ignore = "heavy: a JIT prepare"]
fn the_const_shape_jit_has_no_symbolic_vars() {
    let model = random_model(&test_config());
    let mut jit = prepared(&model);
    let kernels = jit.prepared_kernels().expect("the kernels");
    assert!(!kernels.is_empty(), "no kernel for the const-shape encoder");
    for kernel in &kernels {
        // `core_id` is the host's parallel-launch index, bound per core at
        // dispatch; no shape is left to bind.
        assert!(
            kernel.kernel.var_names.iter().all(|name| name == "core_id"),
            "a const-shape kernel still carries a symbolic var: {:?}",
            kernel.kernel.var_names
        );
    }
    // Nothing to bind: a plain replay executes the whole graph.
    jit.execute().expect("execute");
}

/// An f16 encoder's JIT still outputs f32 frames: they are its own eager
/// frames to the bit, and the f32 encoder's within the f16 drift.
#[test]
#[ignore = "heavy: a JIT prepare"]
fn an_f16_encoder_jit_outputs_f32_frames() {
    let config = test_config();
    let n_mels = config.n_mels;
    let sd = random_state_dict(&config);
    let (full, half) = (from_state_dict(&sd, &config, DType::Float32), from_state_dict(&sd, &config, DType::Float16));
    let (rows, lengths) = (
        [lane(&signal_of(0, n_mels), n_mels, 0, CAPACITY), lane(&signal_of(1, n_mels), n_mels, 0, CAPACITY)],
        [SIGNALS[0], SIGNALS[1]],
    );

    let mut jit = prepared(&half);
    let frames = run(&mut jit, &config, &rows, &lengths);
    assert_eq!(jit.frames().expect("the frames").dtype(), DType::Float32);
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
