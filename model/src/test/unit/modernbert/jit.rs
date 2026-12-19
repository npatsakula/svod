use std::num::NonZeroUsize;

use svod_dtype::DType;
use svod_macros::jit_wrapper;
use svod_tensor::{PrepareConfig, Tensor};

use crate::encoder_head::PoolingMode;
use crate::jit::InputSpec;
use crate::modernbert::{ModernBert, ModernBertConfig, ModernBertJit};

/// Tiny config (2 layers, hidden 32) so the CPU JIT graph compiles in seconds.
fn tiny_cfg() -> ModernBertConfig {
    ModernBertConfig {
        vocab_size: 64,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_position_embeddings: 128,
        layer_norm_eps: 1e-5,
        global_rope_theta: 10_000.0,
        local_rope_theta: 10_000.0,
        local_attention: 16,
        global_attn_every_n_layers: 3,
        pad_token_id: 0,
        tie_word_embeddings: true,
        decoder_bias: true,
        dtype: DType::Float32,
        max_batch_size: 4,
        num_labels: 3,
        classifier_pooling: PoolingMode::Cls,
        classifier_bias: false,
        norm_bias: false,
        id2label: vec![],
    }
}

/// The JIT wrapper must thread `attention_mask` through to the encoder. This
/// is the regression guard for the dropped-mask bug: an all-attend forward
/// (every mask entry 1) must differ from a masked forward (last half of the
/// sequence masked out). If the mask were hardcoded to `None` in the wrapper,
/// both runs would be byte-identical.
#[test]
#[ignore = "heavy: 2-layer ModernBERT JIT graph compile through the CPU backend"]
fn jit_mask_changes_output() {
    let cfg = tiny_cfg();
    let seq_len = 8usize;
    let mut jit = ModernBertJit::builder(ModernBert::empty(cfg.clone()))
        .with_l_fixed(NonZeroUsize::new(seq_len).unwrap())
        .prepare(InputSpec::i64(&[cfg.max_batch_size, seq_len]), InputSpec::i64(&[cfg.max_batch_size, seq_len]))
        .expect("prepare");

    let ids: Vec<i64> = (1..=(cfg.max_batch_size * seq_len) as i64).collect();

    // Run A: all tokens attended (mask all ones).
    let out_all = run(&mut jit, &ids, &vec![1i64; cfg.max_batch_size * seq_len], cfg.max_batch_size, seq_len);
    // Run B: last half of each sequence masked out.
    let mask_half: Vec<i64> = (0..cfg.max_batch_size)
        .flat_map(|_| {
            let mut row = vec![1i64; seq_len];
            for m in &mut row[seq_len / 2..] {
                *m = 0;
            }
            row
        })
        .collect();
    let out_half = run(&mut jit, &ids, &mask_half, cfg.max_batch_size, seq_len);

    assert_ne!(out_all, out_half, "mask had no effect on JIT output — wrapper dropped it?");
}

/// One compiled plan serves multiple batch sizes: prepare at `max_batch_size`
/// and rebind `b` to 1, 2, … at execute time. This is the JIT batch-rebind
/// contract — only possible because `Tensor::embedding` now carries the
/// symbolic batch dim through (it previously required concrete index shapes).
#[test]
#[ignore = "heavy: 2-layer ModernBERT JIT graph compile through the CPU backend"]
fn jit_rebinds_batch_without_reprepare() {
    let cfg = tiny_cfg();
    let max_batch = cfg.max_batch_size;
    let seq_len = 5usize;
    let mut jit = ModernBertJit::builder(ModernBert::empty(cfg.clone()))
        .with_l_fixed(NonZeroUsize::new(seq_len).unwrap())
        .prepare(InputSpec::i64(&[max_batch, seq_len]), InputSpec::i64(&[max_batch, seq_len]))
        .expect("prepare");

    // Prep full-batch buffers; only the first `b` rows are live per execute.
    let ids: Vec<i64> = (1..=(max_batch * seq_len) as i64).collect();
    let mask = vec![1i64; max_batch * seq_len];

    // The output buffer stays sized for `max_batch` (the plan bakes the upper
    // bound), but the declared output's live shape follows `b`, so the read-back
    // is exactly the `(b, L, D)` rows the plan computed.
    let d = cfg.hidden_size;
    for b in [1, 2, max_batch] {
        let out = run(&mut jit, &ids, &mask, b, seq_len);
        assert_eq!(jit.hidden_shape().expect("live shape"), vec![b, seq_len, d], "live shape must follow b={b}");
        assert_eq!(out.len(), b * seq_len * d);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite output for b={b}");
    }
}

/// Write inputs and execute with batch rebindable to `b` and sequence length `l`. Returns the live
/// `(b, l, D)` output (only `b` rows read back).
fn run(jit: &mut ModernBertJit, ids: &[i64], mask: &[i64], b: usize, l: usize) -> Vec<f32> {
    jit.input_ids_host_write::<i64>().expect("input_ids guard").copy_from(ids).expect("input_ids");
    jit.attention_mask_host_write::<i64>().expect("attention_mask guard").copy_from(mask).expect("attention_mask");
    jit.execute_bound(b as i64, l as i64).expect("execute");
    jit.hidden_to_vec::<f32>().expect("output read")
}

jit_wrapper! {
    LenJit(ModernBert) {
        input_ids: Tensor,
        attention_mask: Tensor,
        batch_var b: (1, 4),
        vars { l: (4, 16) },
        outputs { hidden }
        build(input_ids, attention_mask, l) {
            let r = [None, Some((0usize.into(), l.as_sint()))];
            let ids = input_ids.try_shrink(r.clone())?;
            let mask = attention_mask.try_shrink(r)?;
            model.forward(&ids, Some(&mask))
        }
    }
}

jit_wrapper! {
    StaticBatchLenJit(ModernBert) {
        input_ids: Tensor,
        attention_mask: Tensor,
        vars { l: (4, 16) },
        outputs { hidden }
        build(input_ids, attention_mask, l) {
            let r = [None, Some((0usize.into(), l.as_sint()))];
            let ids = input_ids.try_shrink(r.clone())?;
            let mask = attention_mask.try_shrink(r)?;
            model.forward(&ids, Some(&mask))
        }
    }
}

jit_wrapper! {
    TkLenJit(ModernBert) {
        input_ids: Tensor,
        attention_mask: Tensor,
        batch_var b: (1, 4),
        vars { l: (16, 64) },
        outputs { hidden }
        build(input_ids, attention_mask, l) {
            let r = [None, Some((0usize.into(), l.as_sint()))];
            let ids = input_ids.try_shrink(r.clone())?;
            let mask = attention_mask.try_shrink(r)?;
            Ok::<_, crate::modernbert::Error>(model.forward(&ids, Some(&mask))?.cast(DType::Float32))
        }
    }
}

/// Issue #249 reproduction: prepare once at capacity `[4, 16]` with both
/// `batch_var b` and `vars { l }`, then rebind across `(b, l)` pairs and verify
/// `hidden_shape()`, `hidden_view()`, and `hidden_to_vec()` match eager
/// `ModernBert::forward` across both global (layer 0) and local sliding-window
/// (layer 1) encoder layers.
#[test]
fn jit_rebinds_batch_and_sequence_length() {
    let mut cfg = tiny_cfg();
    cfg.local_attention = 8;
    let model = ModernBert::empty(cfg.clone());
    let (b_cap, l_cap, d) = (4usize, 16usize, cfg.hidden_size);
    let mut jit = LenJit::prepare_with_config(
        model.clone(),
        InputSpec::i64(&[b_cap, l_cap]),
        InputSpec::i64(&[b_cap, l_cap]),
        &PrepareConfig::default(),
    )
    .expect("prepare");

    let ids_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| ((i * 7 + 3) % cfg.vocab_size) as i64).collect();
    let mask_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| if (i % l_cap) + 1 == 5 { 0 } else { 1 }).collect();

    for (b_live, l_live) in [(3usize, 10usize), (1, 5), (4, 16), (2, 7)] {
        jit.input_ids_host_write::<i64>().unwrap().copy_from(&ids_cap).unwrap();
        jit.attention_mask_host_write::<i64>().unwrap().copy_from(&mask_cap).unwrap();
        jit.execute_bound(b_live as i64, l_live as i64).expect("execute_bound");

        assert_eq!(jit.hidden_shape().unwrap(), vec![b_live, l_live, d]);
        let got_vec = jit.hidden_to_vec::<f32>().unwrap();
        let got_view: Vec<f32> = jit.hidden_view::<f32>().unwrap().iter().copied().collect();
        assert_eq!(got_vec.len(), b_live * l_live * d);
        assert_eq!(got_vec, got_view, "view and to_vec must agree for ({b_live}, {l_live})");

        let mut ids_live = Vec::with_capacity(b_live * l_live);
        let mut mask_live = Vec::with_capacity(b_live * l_live);
        for row in 0..b_live {
            ids_live.extend_from_slice(&ids_cap[row * l_cap..row * l_cap + l_live]);
            mask_live.extend_from_slice(&mask_cap[row * l_cap..row * l_cap + l_live]);
        }
        let ids_t = Tensor::from_slice(&ids_live).try_reshape([b_live, l_live]).unwrap();
        let mask_t = Tensor::from_slice(&mask_live).try_reshape([b_live, l_live]).unwrap();
        let want_t = model.forward(&ids_t, Some(&mask_t)).unwrap();
        want_t.realize().unwrap();
        let want = want_t.as_vec::<f32>().unwrap();
        let worst = got_vec.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "({b_live}, {l_live}): max abs diff {worst}");
    }
}

/// Static multi-batch `[2, 16]` with only `vars { l: (4, 16) }`: verifies
/// capacity-strided readback and non-leading symbolic execution without a
/// `batch_var`.
#[test]
fn jit_rebinds_sequence_length_with_static_batch() {
    let mut cfg = tiny_cfg();
    cfg.local_attention = 8;
    let model = ModernBert::empty(cfg.clone());
    let (b, l_cap, d) = (2usize, 16usize, cfg.hidden_size);
    let mut jit = StaticBatchLenJit::prepare_with_config(
        model.clone(),
        InputSpec::i64(&[b, l_cap]),
        InputSpec::i64(&[b, l_cap]),
        &PrepareConfig::default(),
    )
    .expect("prepare");

    let ids_cap: Vec<i64> = (0..b * l_cap).map(|i| ((i * 5 + 1) % cfg.vocab_size) as i64).collect();
    let mask_cap = vec![1i64; b * l_cap];

    for l_live in [5usize, 11, 16] {
        jit.input_ids_host_write::<i64>().unwrap().copy_from(&ids_cap).unwrap();
        jit.attention_mask_host_write::<i64>().unwrap().copy_from(&mask_cap).unwrap();
        jit.execute_bound(l_live as i64).expect("execute_bound");

        assert_eq!(jit.hidden_shape().unwrap(), vec![b, l_live, d]);
        let got = jit.hidden_to_vec::<f32>().unwrap();

        let mut ids_live = Vec::with_capacity(b * l_live);
        let mut mask_live = Vec::with_capacity(b * l_live);
        for row in 0..b {
            ids_live.extend_from_slice(&ids_cap[row * l_cap..row * l_cap + l_live]);
            mask_live.extend_from_slice(&mask_cap[row * l_cap..row * l_cap + l_live]);
        }
        let ids_t = Tensor::from_slice(&ids_live).try_reshape([b, l_live]).unwrap();
        let mask_t = Tensor::from_slice(&mask_live).try_reshape([b, l_live]).unwrap();
        let want_t = model.forward(&ids_t, Some(&mask_t)).unwrap();
        want_t.realize().unwrap();
        let want = want_t.as_vec::<f32>().unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "static batch ({b}, {l_live}): max abs diff {worst}");
    }
}

/// Issue #249 full `bf16` + `svod-tk` verification: prepares once at `[4, 64]`
/// with `batch_var b: (1, 4)` and `vars { l: (16, 64) }`. On a `svod-tk` GPU
/// device, asserts every encoder layer's norm/linear/attention runs as a `tk`
/// kernel and matches eager `ModernBert::forward` at `(3, 20)` and `(1, 16)`.
#[test]
#[ignore = "GPU/bf16: run with SVOD_DEVICE=CUDA:0 or AMD:0 to verify svod-tk kernels end-to-end"]
fn jit_rebinds_batch_and_sequence_length_bf16_tk() {
    let device = svod_dtype::default_device::default_device();
    if !svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has no svod-tk kernels");
        return;
    }
    let cfg = ModernBertConfig {
        vocab_size: 128,
        hidden_size: 256,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 512,
        max_position_embeddings: 128,
        layer_norm_eps: 1e-5,
        global_rope_theta: 10_000.0,
        local_rope_theta: 10_000.0,
        local_attention: 16,
        global_attn_every_n_layers: 3,
        pad_token_id: 0,
        tie_word_embeddings: true,
        decoder_bias: true,
        dtype: DType::BFloat16,
        max_batch_size: 4,
        num_labels: 3,
        classifier_pooling: PoolingMode::Cls,
        classifier_bias: false,
        norm_bias: false,
        id2label: vec![],
    };
    let model = ModernBert::empty(cfg.clone());
    let (b_cap, l_cap, d) = (4usize, 64usize, cfg.hidden_size);
    let mut jit = TkLenJit::prepare_with_config(
        model.clone(),
        InputSpec::i64(&[b_cap, l_cap]),
        InputSpec::i64(&[b_cap, l_cap]),
        &PrepareConfig::default(),
    )
    .expect("prepare");

    let ids_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| ((i * 11 + 3) % cfg.vocab_size) as i64).collect();
    let mask_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| if (i % l_cap) + 2 >= 20 { 0 } else { 1 }).collect();

    for (b_live, l_live) in [(3usize, 20usize), (1, 16), (4, 64)] {
        jit.input_ids_host_write::<i64>().unwrap().copy_from(&ids_cap).unwrap();
        jit.attention_mask_host_write::<i64>().unwrap().copy_from(&mask_cap).unwrap();
        let profile = jit.execute_with_vars_profiled(&[("b", b_live as i64), ("l", l_live as i64)]).expect("execute");
        let names: Vec<&str> = profile.iter().map(|k| k.kernel.entry_point.as_str()).collect();
        assert!(names.iter().any(|n| n.contains("layer_norm")), "expected tk layer_norm in {names:?}");
        assert!(names.iter().any(|n| n.contains("gemm")), "expected tk gemm in {names:?}");
        assert!(
            names.iter().any(|n| n.contains("flash_attention_packed")),
            "expected tk flash_attention_packed in {names:?}"
        );

        assert_eq!(jit.hidden_shape().unwrap(), vec![b_live, l_live, d]);
        let got = jit.hidden_to_vec::<f32>().unwrap();
        assert_eq!(got.len(), b_live * l_live * d);

        let mut ids_live = Vec::with_capacity(b_live * l_live);
        let mut mask_live = Vec::with_capacity(b_live * l_live);
        for row in 0..b_live {
            ids_live.extend_from_slice(&ids_cap[row * l_cap..row * l_cap + l_live]);
            mask_live.extend_from_slice(&mask_cap[row * l_cap..row * l_cap + l_live]);
        }
        let ids_t = Tensor::from_slice(&ids_live).try_reshape([b_live, l_live]).unwrap();
        let mask_t = Tensor::from_slice(&mask_live).try_reshape([b_live, l_live]).unwrap();
        let want_t = model.forward(&ids_t, Some(&mask_t)).unwrap().cast(DType::Float32);
        want_t.realize().unwrap();
        let want = want_t.as_vec::<f32>().unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 5e-2, "bf16 tk ({b_live}, {l_live}): max abs diff {worst}");
    }
}

#[test]
fn symbolic_bl_ignores_poisoned_tail_positions() {
    use proptest::prelude::*;
    use proptest::test_runner::{Config, TestRunner};

    let mut cfg = tiny_cfg();
    cfg.local_attention = 8;
    let model = ModernBert::empty(cfg.clone());
    let (b_cap, l_cap, d) = (4usize, 16usize, cfg.hidden_size);
    let jit = LenJit::prepare_with_config(
        model.clone(),
        InputSpec::i64(&[b_cap, l_cap]),
        InputSpec::i64(&[b_cap, l_cap]),
        &PrepareConfig::default(),
    )
    .expect("prepare");

    let vocab = cfg.vocab_size as i64;
    let strat = (
        1usize..=b_cap,
        4usize..=l_cap,
        proptest::collection::vec(1i64..vocab, b_cap * l_cap),
        proptest::collection::vec(1i64..vocab, b_cap * l_cap),
        proptest::collection::vec(0i64..=1i64, b_cap * l_cap),
    );

    let jit = std::cell::RefCell::new(jit);
    let mut runner = TestRunner::new(Config::with_cases(8));
    runner
        .run(&strat, |(b_live, l_live, live_src, poison_src, mask_src)| {
            let mut ids_cap = poison_src;
            let mut mask_cap = vec![1i64; b_cap * l_cap];
            for row in 0..b_live {
                let base = row * l_cap;
                ids_cap[base..base + l_live].copy_from_slice(&live_src[base..base + l_live]);
                mask_cap[base..base + l_live].copy_from_slice(&mask_src[base..base + l_live]);
                // Guarantee at least one attended token per live row so softmax is defined.
                mask_cap[base] = 1;
            }

            let mut jit = jit.borrow_mut();
            jit.input_ids_host_write::<i64>().unwrap().copy_from(&ids_cap).unwrap();
            jit.attention_mask_host_write::<i64>().unwrap().copy_from(&mask_cap).unwrap();
            jit.execute_bound(b_live as i64, l_live as i64).expect("execute_bound");
            let got = jit.hidden_to_vec::<f32>().unwrap();
            prop_assert_eq!(got.len(), b_live * l_live * d);

            let mut ids_live = Vec::with_capacity(b_live * l_live);
            let mut mask_live = Vec::with_capacity(b_live * l_live);
            for row in 0..b_live {
                let base = row * l_cap;
                ids_live.extend_from_slice(&ids_cap[base..base + l_live]);
                mask_live.extend_from_slice(&mask_cap[base..base + l_live]);
            }
            let ids_t = Tensor::from_slice(&ids_live).try_reshape([b_live, l_live]).unwrap();
            let mask_t = Tensor::from_slice(&mask_live).try_reshape([b_live, l_live]).unwrap();
            let want_t = model.forward(&ids_t, Some(&mask_t)).unwrap();
            want_t.realize().unwrap();
            let want = want_t.as_vec::<f32>().unwrap();
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            prop_assert!(worst < 1e-4, "poisoned ({b_live}, {l_live}): max abs diff {worst}");
            Ok(())
        })
        .unwrap();
}
