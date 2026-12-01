//! GigaAM v4: the Zapformer encoder under two heads (`e2e`, `raw`), with and
//! without language conditioning, on random weights and the CPU backend.
//!
//! - `config` — `config.json` parsing.
//! - `convolution` — the encoder's convolution against PyTorch's definition of it.
//! - `zapformer` — the encoder.
//! - `model` — the state-dict contract, the loaders, the dtype policy, module scopes.
//! - `language` — tags and conditioning.
//! - `remap` — checkpoint keys.
//! - `rnnt` — the block decode.
//! - `transcribe` — the transcriber.
//! - `batch` — the encoder JIT.
//! - `parity` — the real checkpoints against the PyTorch goldens.

mod batch;
mod config;
mod convolution;
mod language;
mod model;
mod parity;
mod remap;
mod rnnt;
mod transcribe;
mod zapformer;

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use svod_arch::ctc::{CtcDecoder, GreedyDecoder};
use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::Module as _;

use crate::gigaam::{
    Activation, Checkpoint, FrontendConfig, GigaAm, GigaAmConfig, GigaAmTranscriber, HeadName, HeadsConfig,
    LanguageConfig, LoadOpts, StackConfig, Tokenizers, TransducerConfig, ZapformerConfig,
};
use crate::state::StateDict;

use super::max_abs_delta;

/// Whether this process computes on a device rather than the host. The f16 tests
/// are the device ones: their goldens are PyTorch's f16 on CUDA, and they hold
/// svod's f16 to a multiple of PyTorch's own f16 drift, on whatever device
/// computes it.
pub(super) fn on_a_device() -> bool {
    !matches!(svod_dtype::default_device::default_device(), svod_dtype::DeviceSpec::Cpu)
}

/// Pins the threading contract a serving pipeline relies on: each built
/// transcriber and VAD splitter moves to a per-device worker thread.
#[test]
fn pipeline_parts_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<GigaAm>();
    assert_send::<GigaAmTranscriber>();
    assert_send::<svod_arch::pipelines::audio::VadSplitter<crate::firered_vad::FireRedVadProbs>>();
}

// ---------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------

const RAW_CTC_LETTERS: &str = "абвгд";
const E2E_CTC_LETTERS: &str = "абвгдежзиклмнопрст";

fn char_vocabulary(letters: &str) -> Vec<String> {
    std::iter::once(" ".to_string()).chain(letters.chars().map(|c| c.to_string())).collect()
}

/// A tiny CTC model: every block of the encoder, at a size the CPU backend
/// compiles in seconds. The heads are char-wise with a leading space, as the
/// checkpoints' are, and spell different alphabets, as the checkpoints' do.
pub(super) fn test_config() -> GigaAmConfig {
    let stack = |downsample, layers, conv_kernel| StackConfig {
        downsample,
        dim: 32,
        layers,
        heads: 2,
        head_dim: 16,
        ffn_multiple: 4,
        conv_kernel,
    };
    GigaAmConfig {
        sample_rate: 16000,
        n_mels: 64,
        n_fft: 320,
        hop_length: 160,
        win_length: 320,
        mel_center: false,
        subsampling_factor: 4,
        d_model: 32,
        encoder: ZapformerConfig {
            embed_dim: 32,
            frontend: FrontendConfig { channels: [4, 8, 16], causal: true },
            stacks: vec![stack(1, 2, 5), stack(2, 1, 0), stack(1, 2, 5)],
            activation: Activation::Silu,
            max_seq_len: 64,
        },
        heads: HeadsConfig::Ctc {
            e2e: CtcDecoder::Greedy(GreedyDecoder::new(char_vocabulary(E2E_CTC_LETTERS))),
            raw: CtcDecoder::Greedy(GreedyDecoder::new(char_vocabulary(RAW_CTC_LETTERS))),
        },
        language: None,
        max_mel_frames: 256,
        max_encoder_frames: 64,
        max_batch_size: 2,
    }
}

/// The same encoder under two RNN-T heads. `e2e` spells words with
/// SentencePiece pieces and `raw` with characters and spaces, as the
/// checkpoints' heads do; `raw`'s predictor has two LSTM layers, so the
/// stacked-layer path runs next to the single-layer one.
pub(super) fn rnnt_test_config() -> GigaAmConfig {
    let transducer = |pieces: [&str; 4], layers| TransducerConfig {
        pred_hidden: 8,
        pred_rnn_layers: layers,
        joint_hidden: 8,
        num_classes: pieces.len() + 1,
        max_symbols_per_step: 3,
        vocabulary: pieces.map(String::from).to_vec(),
        tokenizer: None,
    };
    GigaAmConfig {
        heads: HeadsConfig::Rnnt {
            e2e: transducer(["▁а", "▁б", "в", "г"], 1),
            raw: transducer(["д", "е", " ", "ж"], 2),
        },
        ..test_config()
    }
}

/// The Multilingual checkpoints' shape in miniature: Swish with a kernel-3
/// convolution in the downsampling stack, RNN-T heads, FiLM on the layers of
/// global index 1 and 3 (the second of the first stack, the first of the
/// last), and a late fusion.
pub(super) fn multilingual_test_config() -> GigaAmConfig {
    GigaAmConfig {
        encoder: ZapformerConfig {
            stacks: vec![
                StackConfig {
                    downsample: 1,
                    dim: 32,
                    layers: 2,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 4,
                    conv_kernel: 5,
                },
                StackConfig {
                    downsample: 2,
                    dim: 32,
                    layers: 1,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 3,
                    conv_kernel: 3,
                },
                StackConfig {
                    downsample: 1,
                    dim: 32,
                    layers: 2,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 4,
                    conv_kernel: 5,
                },
            ],
            activation: Activation::Swish,
            ..test_config().encoder
        },
        language: Some(LanguageConfig {
            languages: ["ru", "en", "kk", "ky", "uz"].map(String::from).to_vec(),
            default_tag: "auto".into(),
            num_slots: 8,
            embedding_dim: 16,
            film_layers: vec![1, 3],
            fusion_hidden: Some(16),
        }),
        ..rnnt_test_config()
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// Seed of the deterministic weights.
const SEED: u64 = 0x5eed_0000_0000_0001;

/// Per-tensor deterministic stream, seeded from the tensor's own key (FNV-1a).
///
/// Deliberately not `Tensor::uniform`: that draws from a process-global
/// generator which `manual_seed` does not fully reset, and a `StateDict` is a
/// `HashMap` whose iteration order varies per run. Keying the stream off the
/// name makes every weight a pure function of its key, so the bounds
/// these tests measure are the same on every run, and a fixture that decodes
/// something keeps doing so.
fn key_stream(key: &str, seed: u64) -> u64 {
    key.bytes().fold(0xcbf2_9ce4_8422_2325 ^ seed, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// splitmix64, mapped to `[-1, 1)`.
fn next_signed_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1u64 << 53) as f64).mul_add(2.0, -1.0)
}

/// The weight whose fan-in a bias takes (`…bias` → `…weight`, `b_ih` →
/// `w_ih`, `enc_b` → `enc_w`).
fn weight_of(key: &str) -> Option<String> {
    let (path, last) = key.rsplit_once('.')?;
    let weight = match last {
        "bias" => "weight".to_string(),
        _ if last.starts_with('b') => format!("w{}", &last[1..]),
        _ if last.ends_with("_b") => format!("{}_w", &last[..last.len() - 2]),
        _ => return None,
    };
    Some(format!("{path}.{weight}"))
}

/// The keys a fresh model gives its own value, not a weight drawn at random:
/// the scalars a stack and the output norm keep on the host, and the rotary
/// tables it derives as the reference does (a checkpoint's own are loaded over
/// them). They stay at the fresh model's values.
pub(super) fn is_model_derived(key: &str) -> bool {
    key.ends_with("input_scale")
        || key.ends_with("residual_scales")
        || key.starts_with("encoder.out_norm.")
        || key.starts_with("encoder.rope.")
}

/// A fresh model of `config`'s state, straight from `with_random_weights`:
/// for what the keys and shapes are, where the values do not matter.
pub(super) fn fresh_state(config: &GigaAmConfig) -> StateDict {
    GigaAm::with_random_weights(config.clone()).expect("a config of the model's shape").state_dict("")
}

/// The mean encoded frame of a few utterances of different lengths: what the
/// encoder says when it says nothing in particular.
fn mean_frame(config: &GigaAmConfig, sd: &StateDict) -> Vec<f32> {
    let model = from_state_dict(sd, config, DType::Float32);
    let (d, n_mels) = (config.d_model, config.n_mels);
    let mut mean = vec![0.0; d];
    let mut frames = 0;
    for (len, seed) in [(160, 11), (100, 12), (60, 13), (32, 14), (160, 15), (60, 16)] {
        let encoded =
            model.encode(&mel_tensor(&[signal(seed, n_mels, len)], n_mels, len), &lens(&[len])).expect("encode");
        for frame in lanes(&encoded).remove(0).chunks_exact(d) {
            for (sum, &value) in mean.iter_mut().zip(frame) {
                *sum += value;
            }
            frames += 1;
        }
    }
    mean.iter_mut().for_each(|sum| *sum /= frames as f32);
    mean
}

/// The head weights a decoded frame passes through: a CTC head's `weight`, an
/// RNN-T joint's `enc_w`.
fn is_frame_projection(key: &str) -> bool {
    (key.starts_with("heads.") && key.ends_with(".weight") && !key.contains("predictor"))
        || key.ends_with("joint.enc_w")
}

/// The head biases no frame passes through, which reach the classes directly:
/// a CTC head's `bias`, an RNN-T joint's `out_b`.
fn is_output_bias(key: &str) -> bool {
    (key.starts_with("heads.") && key.ends_with(".bias") && !key.contains("predictor")) || key.ends_with("joint.out_b")
}

/// A checkpoint's worth of weights over a model's own keys: every weight and
/// bias uniform in `±1 / √fan_in` (PyTorch's initialization), the scalars and
/// the rotary tables as a fresh model has them. A model built from it goes
/// through the production loader, not a test-only shortcut.
pub(super) fn random_state_dict(config: &GigaAmConfig) -> StateDict {
    static SHELF: LazyLock<Mutex<HashMap<String, StateDict>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    memoized(&SHELF, format!("{config:?}"), || draw_state_dict(config))
}

fn draw_state_dict(config: &GigaAmConfig) -> StateDict {
    let template = fresh_state(config);
    template
        .iter()
        .map(|(key, tensor)| {
            let dims = tensor.dims().expect("a freshly built model has concrete dims");
            let value = if is_model_derived(key) {
                tensor.clone()
            } else {
                let weight_fan_in = || {
                    weight_of(key)
                        .and_then(|weight| template.get(&weight))
                        .map(|weight| weight.dims().expect("concrete dims").iter().skip(1).product::<usize>())
                };
                let fan_in = weight_fan_in().unwrap_or_else(|| dims.iter().skip(1).product()).max(1);
                let bound = (fan_in as f64).powf(-0.5);
                let mut state = key_stream(key, SEED);
                let values: Vec<f32> = (0..dims.iter().product::<usize>())
                    .map(|_| (bound * next_signed_unit(&mut state)) as f32)
                    .collect();
                Tensor::from_slice(values)
                    .try_reshape(dims.iter().map(|&d| d as isize))
                    .expect("weight reshape")
                    .contiguous()
            };
            (key.clone(), value)
        })
        .collect()
}

/// A fixture drawn once per key and shared: a state dict's tensors and a
/// model's weights are handles, so a clone costs nothing. Nothing writes into
/// them; a test that corrupts a state dict or retags a model does so on its
/// own clone. The debug rendering of a config tells the fixtures apart.
fn memoized<T: Clone>(shelf: &'static Mutex<HashMap<String, T>>, key: String, draw: impl FnOnce() -> T) -> T {
    let mut shelf = shelf.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    shelf.entry(key).or_insert_with(draw).clone()
}

/// What a head's tensor is drawn in, for a decode to be read through the head.
fn head_bound(key: &str) -> f64 {
    if is_output_bias(key) {
        return 0.1;
    }
    match key.rsplit('.').next().expect("a leaf") {
        "enc_b" | "pred_b" => 0.15,
        "pred_w" => 0.3,
        _ => 1.0,
    }
}

/// As [`random_state_dict`], with heads a decode can be read through.
///
/// A head at fan-in scale decodes one token repeated. An encoded frame is
/// mostly its mean over utterances (63 % of its energy, on these weights), so
/// the classes whose weights read that mean win every argmax, and a decode is
/// one token at every frame or none. So the frame projections are drawn at
/// unit scale and centered on the mean frame, to read how a frame departs from
/// it. The rest of an RNN-T joint is drawn smaller, for the frame's term to
/// outvote the predictor's feedback — which, as large, repeats a token until
/// the cap — and the biases that reach the classes smaller still, with
/// `blank_bias` added to the blank's.
///
/// Measured on two ragged lanes, the fixture the decode tests use: at
/// `blank_bias` 0 both heads spell every token, and every lane has blank
/// frames and capped ones, the smallest winning margin 1.9e-3; at 0.5 every
/// lane has a blank run of 4 frames and one lane of each head a run of 10 or
/// more, beside capped frames, the margin 2.0e-4.
pub(super) fn decoding_state_dict(config: &GigaAmConfig, blank_bias: f32) -> StateDict {
    static SHELF: LazyLock<Mutex<HashMap<String, StateDict>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    memoized(&SHELF, format!("decoding {blank_bias}: {config:?}"), || draw_decoding_state_dict(config, blank_bias))
}

fn draw_decoding_state_dict(config: &GigaAmConfig, blank_bias: f32) -> StateDict {
    let mut sd = random_state_dict(config);
    let mean = mean_frame(config, &sd);
    let mean_square: f32 = mean.iter().map(|value| value * value).sum();
    let classes = |head| match &config.heads {
        HeadsConfig::Ctc { .. } => config.heads.decoder(head).map(|decoder| decoder.total_vocab()),
        HeadsConfig::Rnnt { .. } => config.heads.transducer(head).map(|transducer| transducer.num_classes),
    };
    for (key, tensor) in sd.iter_mut() {
        if !key.starts_with("heads.") {
            continue;
        }
        let head = if key.starts_with("heads.e2e.") { HeadName::E2e } else { HeadName::Raw };
        let dims = tensor.dims().expect("concrete dims");
        let bound = head_bound(key);
        let mut state = key_stream(key, SEED);
        let mut values: Vec<f32> =
            (0..dims.iter().product::<usize>()).map(|_| (bound * next_signed_unit(&mut state)) as f32).collect();
        if is_frame_projection(key) {
            for row in values.chunks_exact_mut(dims[1]) {
                let along = row.iter().zip(&mean).map(|(weight, m)| weight * m).sum::<f32>();
                for (weight, m) in row.iter_mut().zip(&mean) {
                    *weight -= along * m / mean_square;
                }
            }
        }
        if is_output_bias(key) {
            values[classes(head).expect("a head of the config's kind") - 1] += blank_bias;
        }
        *tensor = Tensor::from_slice(values)
            .try_reshape(dims.iter().map(|&d| d as isize))
            .expect("weight reshape")
            .contiguous();
    }
    sd
}

/// A model of `config`'s shape on the deterministic weights, computing in f32.
pub(super) fn random_model(config: &GigaAmConfig) -> GigaAm {
    static SHELF: LazyLock<Mutex<HashMap<String, GigaAm>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    memoized(&SHELF, format!("{config:?}"), || from_state_dict(&random_state_dict(config), config, DType::Float32))
}

/// As [`random_model`], from [`decoding_state_dict`].
pub(super) fn decoding_model(config: &GigaAmConfig, blank_bias: f32) -> GigaAm {
    static SHELF: LazyLock<Mutex<HashMap<String, GigaAm>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    memoized(&SHELF, format!("decoding {blank_bias}: {config:?}"), || {
        from_state_dict(&decoding_state_dict(config, blank_bias), config, DType::Float32)
    })
}

/// The model `sd` builds at `config`'s shape, its encoder computing in `dtype`.
pub(super) fn from_state_dict(sd: &StateDict, config: &GigaAmConfig, dtype: DType) -> GigaAm {
    let checkpoint = Checkpoint::StateDict { dict: sd, config: config.clone(), tokenizers: Tokenizers::default() };
    GigaAm::load(checkpoint, LoadOpts::builder().encoder_dtype(dtype).build()).expect("the deterministic weights load")
}

/// The CTC model on heads a decode can be read through.
pub(super) fn ctc_decoding_model() -> GigaAm {
    decoding_model(&test_config(), 0.0)
}

/// The RNN-T model on heads a decode can be read through: dense with tokens,
/// or sparse with long blank runs.
pub(super) fn rnnt_decoding_model(sparse: bool) -> GigaAm {
    decoding_model(&rnnt_test_config(), if sparse { 0.5 } else { 0.0 })
}

// ---------------------------------------------------------------------------
// Inputs and outputs
// ---------------------------------------------------------------------------

/// A deterministic, speech-like log-mel signal of `frames` frames,
/// `[n_mels, frames]` channel-major: noise in about `[-14, -2]` — where a
/// clamp leaves real log-mels — smoothed along time so neighbouring frames
/// correlate, as a spectrogram's do. White noise would average out in the
/// attention and the convolution's mean, leaving those paths untested.
pub(super) fn signal(seed: u64, n_mels: usize, frames: usize) -> Vec<f32> {
    (0..n_mels)
        .flat_map(|mel| {
            let mut state = key_stream(&format!("signal:{seed}:{n_mels}:{frames}:{mel}"), seed);
            let mut smoothed = 0f64;
            (0..frames).map(move |_| {
                smoothed = 0.75 * smoothed + 0.25 * next_signed_unit(&mut state);
                (10.0 * smoothed - 8.0) as f32
            })
        })
        .collect()
}

/// The classes of the test model's heads: the CTC vocabularies' pieces and
/// the blank; the RNN-T heads'.
pub(super) const E2E_CLASSES: usize = 20;
pub(super) const RAW_CLASSES: usize = 7;
pub(super) const RNNT_CLASSES: usize = 5;
pub(super) const RNNT_HIDDEN: usize = 8;

/// The mel frames of the three signals the batch tests encode: long, short,
/// shorter.
pub(super) const SIGNALS: [usize; 3] = [100, 60, 37];

/// Signal `which` of [`SIGNALS`].
pub(super) fn signal_of(which: usize, n_mels: usize) -> Vec<f32> {
    signal(2 + which as u64, n_mels, SIGNALS[which])
}

/// The encoded lanes `[lane][frame * d_model + channel]` of mel rows padded
/// to `frames` mel frames.
pub(super) fn encode(model: &GigaAm, rows: &[Vec<f32>], lengths: &[usize], frames: usize) -> Vec<Vec<f32>> {
    lanes(&model.encode(&mel_tensor(rows, model.config.n_mels, frames), &lens(lengths)).expect("encode"))
}

/// A lane's `[n_mels, count]` rows for a batch padded to `count` frames: the
/// signal's frames `[first, first + count)`, zero past its end.
pub(super) fn lane(signal: &[f32], n_mels: usize, first: usize, count: usize) -> Vec<f32> {
    let frames = signal.len() / n_mels;
    let mut out = vec![0.0; n_mels * count];
    for mel in 0..n_mels {
        for t in 0..count {
            if first + t < frames {
                out[mel * count + t] = signal[mel * frames + first + t];
            }
        }
    }
    out
}

/// `[lanes, n_mels, frames]` from per-lane `[n_mels, frames]` rows.
pub(super) fn mel_tensor(lanes: &[Vec<f32>], n_mels: usize, frames: usize) -> Tensor {
    let data: Vec<f32> = lanes.iter().flatten().copied().collect();
    Tensor::from_slice(data).try_reshape([lanes.len() as isize, n_mels as isize, frames as isize]).expect("mel")
}

/// A realized `[B]` i32 tensor of lane lengths.
pub(super) fn lens(values: &[usize]) -> Tensor {
    let t = Tensor::from_slice(values.iter().map(|&v| v as i32).collect::<Vec<_>>());
    t.realize().expect("realize lengths");
    t
}

/// An encoded `[B, d_model, T]` as `[lane][frame * d_model + channel]`: each
/// lane flat and frame-major, the frames a head reads.
pub(super) fn lanes(out: &Tensor) -> Vec<Vec<f32>> {
    let (b, d, t) =
        (out.dim_const(0).expect("batch"), out.dim_const(1).expect("width"), out.dim_const(2).expect("frames"));
    let flat = out.cast(DType::Float32).to_vec::<f32>().expect("read the encoding");
    (0..b)
        .map(|lane| {
            let mut frames = vec![0.0; d * t];
            for (channel, row) in flat[lane * d * t..][..d * t].chunks_exact(t).enumerate() {
                for (frame, &value) in row.iter().enumerate() {
                    frames[frame * d + channel] = value;
                }
            }
            frames
        })
        .collect()
}
