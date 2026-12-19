//! GigaAM's RNN-T: the predictor's gather embedding, the joint's padded class
//! axis, and the device-resident block decode — against an eager label loop
//! run on the same head.

use svod_arch::rnnt::{BatchBlockStep, BatchLabelStep, BlockTapes, LaneDecode, RnntDecoder, RnntOpts, TokenEmission};
use svod_tensor::Tensor;
use test_case::test_case;

use super::*;
use crate::gigaam::rnnt::{
    RnntBlockBackend, RnntHead,
    block::DECODE_WINDOW,
    joint::{CLASS_ALIGN, RnntJoint},
    predictor::RnntPredictor,
};

/// `[b, 1]` i64 token ids: the extremes (0, blank) plus a deterministic
/// spread over the vocab.
fn token_ids(b: usize, num_classes: usize) -> Tensor {
    let ids: Vec<i64> = (0..b)
        .map(|i| match i {
            0 => 0,
            1 => num_classes as i64 - 1,
            _ => ((i * 7919) % num_classes) as i64,
        })
        .collect();
    Tensor::from_slice(&ids).try_reshape([b as isize, 1]).expect("ids [b, 1]")
}

/// A deterministic `[-0.5, 0.5)` f32 tensor of `shape`, so logits and
/// activations have both signs.
fn centered(shape: &[usize]) -> Tensor {
    let values = uniform(&format!("centered {shape:?}"), shape.iter().product());
    Tensor::from_slice(values.iter().map(|value| 0.5 * value).collect::<Vec<_>>())
        .try_reshape(shape.iter().map(|&d| d as isize))
        .expect("the shape")
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().expect("read f32")
}

// ─── Predictor: gather embedding ──────────────────────────────────────────

/// `forward_parts` embeds `prev` with a row gather; it must match the one-hot
/// `Tensor::embedding` reference fed through the same LSTM stack, for ids
/// that include row 0 and the blank row.
#[test_case(1, 8, 16, 1; "single lane")]
#[test_case(4, 33, 16, 1; "unaligned vocab")]
#[test_case(6, 1025, 32, 2; "gigaam vocab, two layers")]
fn predictor_gather_embedding_matches_one_hot(b: usize, num_classes: usize, p: usize, layers: usize) {
    let predictor = RnntPredictor::empty(p, layers, num_classes);
    let ids = token_ids(b, num_classes);
    let (h, c) = (centered(&[layers, b, p]), centered(&[layers, b, p]));

    let (g, new_h, new_c) = predictor.forward_parts(&ids, &h, &c).expect("forward_parts");

    let emb = predictor.embed.embedding(&ids).expect("embedding").try_squeeze(Some(1)).expect("[b, p]");
    let (top, ref_h, ref_c) = predictor.lstm.step_stacked(&emb, &h, &c).expect("reference lstm");
    let flat =
        |s: Tensor| s.try_permute(&[1, 0, 2]).unwrap().try_reshape([b as isize, 1, (layers * p) as isize]).unwrap();

    assert_eq!(g.dims().unwrap(), vec![b, 1, p]);
    for (what, (got, want)) in [("g", (&g, &top)), ("h", (&new_h, &flat(ref_h))), ("c", (&new_c, &flat(ref_c)))] {
        let drift = max_abs_delta(&f32s(got), &f32s(want));
        assert!(drift <= 1e-6, "{what}: the gather embedding's {what} is {drift} from the one-hot reference's");
    }
}

// ─── Joint: padded class axis ─────────────────────────────────────────────

/// Padding the output projection to a multiple of `CLASS_ALIGN` must not
/// change any argmax (the padded logits are `-1e30`), keep every index below
/// the real class count, and leave `forward`'s log-probs at the real width.
#[test_case(8, 1; "already aligned")]
#[test_case(33, 4; "unaligned, window")]
#[test_case(1025, 4; "gigaam vocab")]
fn padded_joint_argmax_matches_unpadded(num_classes: usize, w: usize) {
    const B: usize = 6;
    let (enc_hidden, pred_hidden, joint_hidden) = (16, 16, 32);
    let joint = RnntJoint::empty(enc_hidden, pred_hidden, joint_hidden, num_classes);
    let mut padded = joint.clone();
    padded.pad_classes(CLASS_ALIGN).expect("pad");
    let width = num_classes.div_ceil(CLASS_ALIGN) * CLASS_ALIGN;
    assert_eq!(padded.out_w.dims().unwrap(), vec![width, joint_hidden]);
    assert_eq!(padded.out_b.dims().unwrap(), vec![width]);
    assert_eq!(padded.num_classes, num_classes);
    padded.pad_classes(CLASS_ALIGN).expect("pad again");
    assert_eq!(padded.out_w.dims().unwrap(), vec![width, joint_hidden], "pad_classes must be idempotent");

    let enc_proj = centered(&[B, w, joint_hidden]);
    let g = centered(&[B, 1, pred_hidden]);
    let plain = joint.argmax_preproj(&enc_proj, &g).expect("argmax").to_vec::<i32>().expect("ids");
    let via_pad = padded.argmax_preproj(&enc_proj, &g).expect("padded argmax").to_vec::<i32>().expect("ids");
    assert_eq!(plain.len(), B * w);
    assert!(via_pad.iter().all(|&t| (t as usize) < num_classes), "padded class leaked into the argmax: {via_pad:?}");
    assert_eq!(via_pad, plain);

    let enc = centered(&[B, w, enc_hidden]);
    let logp = joint.forward(&enc, &g).expect("log-probs");
    let logp_pad = padded.forward(&enc, &g).expect("padded log-probs");
    assert_eq!(logp_pad.dims().unwrap(), vec![B, w, num_classes]);
    let drift = max_abs_delta(&f32s(&logp_pad), &f32s(&logp));
    assert!(drift <= 1e-5, "log_softmax: the padded joint's log-probs are not the plain joint's ({drift})");
}

// ─── Fixtures ─────────────────────────────────────────────────────────────

pub(super) fn head(model: &GigaAm, name: HeadName) -> RnntHead {
    model.heads.rnnt(name).expect("RNN-T heads").clone()
}

pub(super) fn decoder(model: &GigaAm, name: HeadName) -> RnntDecoder {
    let transducer = model.config.heads.transducer(name).expect("an RNN-T head's transducer");
    RnntDecoder::new(
        transducer.vocabulary().expect("resolved vocab").clone(),
        RnntOpts { max_symbols_per_step: transducer.max_symbols_per_step },
    )
}

/// Two lanes through the encoder JIT, as the transcriber hands them to a
/// head's block backend: the plan, whose output buffer `bind_frames` takes,
/// and the same frames read back to the host, `[lane][frame * d_model + channel]`.
struct Staged {
    jit: GigaAmEncoderJit,
    rows: Vec<Vec<f32>>,
    /// The lanes' encoder-frame counts.
    valid: [usize; 2],
    /// Padded encoder-frame capacity of `jit`.
    cap_t_sub: usize,
}

fn staged(model: &GigaAm, mel_frames: [usize; 2]) -> Staged {
    let n_mels = model.config.n_mels;
    let quantum = model.time_quantum();
    let cap = mel_frames[0].max(mel_frames[1]).max(1).div_ceil(quantum) * quantum;
    let signals = [signal(2, n_mels, mel_frames[0]), signal(3, n_mels, mel_frames[1])];
    let rows = [lane(&signals[0], n_mels, 0, cap), lane(&signals[1], n_mels, 0, cap)];
    let valid = [subsampled_len(3, mel_frames[0]), subsampled_len(3, mel_frames[1])];
    let cap_t_sub = subsampled_len(3, cap);

    let mut jit = prepared_encoder_jit(model, 2, cap);
    let rows = run_encoder_jit(&mut jit, &rows, &mel_frames);
    Staged { jit, rows, valid, cap_t_sub }
}

/// The RNN-T model on heads a decode can be read through — dense with
/// tokens, or sparse with long blank runs — and the fixture's two lanes
/// staged for it.
fn decoding_fixture(sparse: bool) -> (GigaAm, Staged) {
    let model = rnnt_decoding_model(sparse);
    let staged = staged(&model, [SIGNALS[0], SIGNALS[1]]);
    (model, staged)
}

/// One head's block backend over the staged lanes, bound as the transcriber
/// binds them: the encoder plan's output, projected on the device.
fn backend<const W: usize>(staged: &Staged, head: RnntHead, max_symbols: NonZeroUsize) -> RnntBlockBackend<W> {
    let mut backend =
        RnntBlockBackend::from_head(head, max_symbols, 2, 2, staged.cap_t_sub).expect("the block backend");
    backend
        .bind_frames(0, 2, staged.cap_t_sub, staged.jit.frames().expect("the encoder's frames"))
        .expect("bind the frames");
    backend.set_valid(&staged.valid).expect("the lanes' frame counts");
    backend
}

type LaneDecodes = Vec<LaneDecode>;

fn decode_with<const W: usize>(
    dec: &RnntDecoder,
    staged: &Staged,
    head: &RnntHead,
    max_symbols: NonZeroUsize,
) -> LaneDecodes {
    dec.decode_batch_blocks(&staged.valid, &mut backend::<W>(staged, head.clone(), max_symbols))
        .expect("the block decode")
}

/// The block decode's structure on a class count the kernels' axes do not
/// align with: it reduces over the padded class axis only, and its tape never
/// carries a padded class.
#[test]
#[ignore = "heavy: an encoder JIT and the block JIT (16 steps of predictor and joint), ~3 s in release"]
fn the_block_plan_reduces_over_padded_classes_only() {
    const CLASSES: usize = 17;
    const PADDED: usize = CLASSES.div_ceil(CLASS_ALIGN) * CLASS_ALIGN;
    let mut config = rnnt_test_config();
    let HeadsConfig::Rnnt { e2e, .. } = &mut config.heads else { panic!("an RNN-T config") };
    e2e.num_classes = CLASSES;
    e2e.vocab = VocabSource::Resolved((0..CLASSES - 1).map(|piece| piece.to_string()).collect::<Vec<_>>().into());
    e2e.max_symbols_per_step = NonZeroUsize::new(3).unwrap();
    let model = decoding_model(&config, 0.0);
    let staged = staged(&model, [SIGNALS[0], SIGNALS[1]]);
    let mut backend: RnntBlockBackend =
        backend::<DECODE_WINDOW>(&staged, head(&model, HeadName::E2e), NonZeroUsize::new(3).unwrap());

    let names = backend.kernel_names().expect("kernel names");
    let with_dim = |d: usize| names.iter().filter(|n| n.split('_').any(|dim| dim == d.to_string())).collect::<Vec<_>>();
    // The argmax is what must not see the raw axis: reducing over 17 would be
    // ragged. Kernel names spell the loop dims the optimizer *chose*, so they
    // describe one device's tiling: on a host the class axis survives as a
    // literal and the narrow to 17 stays a view, a GPU splits the padded width
    // into factors and materializes the narrow. The property the names stand
    // in for is the tape check below, which runs everywhere.
    if Tensor::empty(&[1], DType::Float32).device() == svod_dtype::DeviceSpec::Cpu {
        assert!(with_dim(CLASSES).is_empty(), "kernels over the raw class axis {CLASSES}: {:?}", with_dim(CLASSES));
        assert!(!with_dim(PADDED).is_empty(), "no kernel over the padded class axis {PADDED}: {names:?}");
    }

    let mut emitted = 0;
    let mut blocks = 0;
    while {
        let tapes = backend.run_block().expect("a block");
        blocks += 1;
        assert!(tapes.tokens.iter().all(|&t| (t as usize) < CLASSES), "padded class in tape: {:?}", tapes.tokens);
        emitted += tapes.emit.iter().filter(|&&e| e != 0).count();
        assert!(blocks < 64, "the wave never finished");
        tapes.active_any
    } {}
    assert!(emitted > 0, "nothing was emitted; the leak check saw no real token");
}

// ─── The eager reference ──────────────────────────────────────────────────

/// The label loop's backend on host tensors: the head's predictor and joint
/// evaluated frame by frame, exactly as [`RnntDecoder::decode_batch_labels`]
/// drives them, with no JIT. It also keeps the smallest margin the joint's
/// best class had over the second, across every decision.
pub(super) struct EagerLabels {
    pub(super) head: RnntHead,
    rows: Vec<Vec<f32>>,
    enc_hidden: usize,
    g: Tensor,
    h: Tensor,
    c: Tensor,
    tentative: (Tensor, Tensor),
    /// The smallest lead the joint's best class had over the second.
    pub(super) min_margin: f32,
}

impl EagerLabels {
    pub(super) fn new(head: RnntHead, rows: Vec<Vec<f32>>) -> Self {
        let (layers, lanes, p) = (head.pred_rnn_layers, rows.len(), head.pred_hidden);
        let enc_hidden = head.joint.enc_w.dim_const(1).expect("the encoder width");
        let zeros = || Tensor::zeros(&[layers, lanes, p], DType::Float32);
        Self {
            head,
            rows,
            enc_hidden,
            g: Tensor::from_slice(vec![0.0; lanes * p]),
            h: zeros(),
            c: zeros(),
            tentative: (Tensor::from_slice(vec![0.0; lanes]), Tensor::from_slice(vec![0.0; lanes])),
            min_margin: f32::MAX,
        }
    }

    /// The joint's argmax of lane `lane`'s frame `frame` against the tentative `g`.
    fn argmax(&mut self, lane: usize, frame: usize) -> usize {
        let enc = Tensor::from_slice(&self.rows[lane][frame * self.enc_hidden..][..self.enc_hidden])
            .try_reshape([1, 1, self.enc_hidden as isize])
            .expect("[1, 1, E]");
        let g = self.g.narrow(0, lane, 1).expect("a lane's g");
        let enc_proj = self.head.joint.project_encoder(&enc).expect("the joint's encoder projection");
        let argmax = self.head.joint.argmax_preproj(&enc_proj, &g).expect("the argmax").to_vec::<i32>().expect("ids")[0]
            as usize;
        // The margin, from the raw logits.
        let pred_proj = g
            .linear()
            .weight(&self.head.joint.pred_w)
            .bias(&self.head.joint.pred_b)
            .call()
            .expect("the predictor projection");
        let hidden = enc_proj.try_add(&pred_proj).expect("sum").relu().expect("ReLU");
        let mut logits = hidden
            .linear()
            .weight(&self.head.joint.out_w)
            .bias(&self.head.joint.out_b)
            .call()
            .expect("the logits")
            .to_vec::<f32>()
            .expect("read");
        logits.sort_by(|a, b| b.total_cmp(a));
        self.min_margin = self.min_margin.min(logits[0] - logits[1]);
        argmax
    }
}

impl BatchLabelStep for EagerLabels {
    type Error = crate::gigaam::Error;

    fn batch(&self) -> usize {
        self.rows.len()
    }

    fn predict(&mut self, prev: &[usize]) -> Result<(), Self::Error> {
        let lanes = self.rows.len();
        let ids = Tensor::from_slice(prev.iter().map(|&p| p as i64).collect::<Vec<_>>())
            .try_reshape([lanes as isize, 1])
            .expect("[B, 1]");
        let (g, h, c) = self.head.predictor.forward_parts(&ids, &self.h, &self.c)?;
        self.g = g;
        self.tentative = (h, c);
        Ok(())
    }

    fn commit(&mut self, lanes: &[bool]) {
        let (layers, count, p) = (self.head.pred_rnn_layers, self.rows.len(), self.head.pred_hidden);
        let (tentative_h, tentative_c) =
            (&self.tentative.0.to_vec::<f32>().expect("read"), &self.tentative.1.to_vec::<f32>().expect("read"));
        let (mut h, mut c) = (self.h.to_vec::<f32>().expect("read"), self.c.to_vec::<f32>().expect("read"));
        for (lane, &emitted) in lanes.iter().enumerate() {
            if emitted {
                // The states come back batch-major `[B, 1, L·P]` and are kept `[L, B, P]`.
                for layer in 0..layers {
                    for i in 0..p {
                        h[(layer * count + lane) * p + i] = tentative_h[(lane * layers + layer) * p + i];
                        c[(layer * count + lane) * p + i] = tentative_c[(lane * layers + layer) * p + i];
                    }
                }
            }
        }
        let shape = [layers as isize, count as isize, p as isize];
        self.h = Tensor::from_slice(h).try_reshape(shape).expect("[L, B, P]");
        self.c = Tensor::from_slice(c).try_reshape(shape).expect("[L, B, P]");
    }

    fn joint(&mut self, t: &[usize], active: &[bool], out: &mut [usize]) -> Result<(), Self::Error> {
        for lane in 0..self.rows.len() {
            if active[lane] {
                out[lane] = self.argmax(lane, t[lane]);
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        let (layers, lanes, p) = (self.head.pred_rnn_layers, self.rows.len(), self.head.pred_hidden);
        self.h = Tensor::zeros(&[layers, lanes, p], DType::Float32);
        self.c = Tensor::zeros(&[layers, lanes, p], DType::Float32);
    }
}

// ─── The block decode ─────────────────────────────────────────────────────

/// What a decode spells: per class, how many emissions; and per frame, how
/// many it got — none of them the blank's.
struct Profile {
    counts: Vec<usize>,
    per_frame: Vec<usize>,
}

impl Profile {
    fn of(classes: usize, emissions: &[TokenEmission], frames: usize) -> Self {
        let mut counts = vec![0; classes];
        let mut per_frame = vec![0; frames];
        for emission in emissions {
            counts[emission.token_id] += 1;
            per_frame[emission.frame] += 1;
        }
        Self { counts, per_frame }
    }

    fn blank_frames(&self) -> usize {
        self.per_frame.iter().filter(|&&n| n == 0).count()
    }

    fn capped_frames(&self, cap: usize) -> usize {
        self.per_frame.iter().filter(|&&n| n == cap).count()
    }
}

/// The longest run of `value` in `values`.
fn longest_run(values: &[usize], value: usize) -> usize {
    let (mut run, mut longest) = (0, 0);
    for &v in values {
        run = if v == value { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    longest
}

/// The window is a pure performance knob: every `W` decodes the same frames
/// to the same tokens at the same frames — and so does an eager label loop
/// over the same head.
///
/// The fixtures must have something to tell windows and states apart, which
/// is asserted rather than assumed. The dense one spells every token of both
/// heads and has, in every lane, blank frames and capped ones. The sparse one
/// has in every lane a blank run of 4 frames, and in one lane of every head a
/// run of 8, which a wider window skips in a step; it still caps frames and
/// spells two tokens a head. And every decision is clear of a tie by more
/// than the float noise a projection kernel and a host loop differ by.
#[test_case(false; "dense with tokens")]
#[test_case(true; "sparse, long blank runs")]
#[ignore = "heavy: an encoder JIT and eight block JITs per case (four windows, two heads), ~9-12 s in release per case"]
fn the_block_decode_is_window_invariant_and_matches_the_eager_loop(sparse: bool) {
    /// Measured: 1.9e-3 dense, 2.0e-4 sparse — the float noise is 1e-6.
    const MARGIN: f32 = 1e-4;
    let (model, staged) = decoding_fixture(sparse);
    let cap = NonZeroUsize::new(3).unwrap();
    for name in HeadName::ALL {
        let (dec, head) = (decoder(&model, name), head(&model, name));
        let mut eager = EagerLabels::new(head.clone(), staged.rows.clone());
        let reference = dec.decode_batch_labels(&staged.valid, &mut eager).expect("the eager label loop");
        assert!(eager.min_margin > MARGIN, "{name}: a decision {} from a tie", eager.min_margin);

        let classes = dec.vocabulary().len() + 1;
        let profiles: Vec<Profile> =
            reference.iter().zip(staged.valid).map(|(lane, frames)| Profile::of(classes, &lane.1, frames)).collect();
        let counts: Vec<usize> =
            (0..classes).map(|class| profiles.iter().map(|profile| profile.counts[class]).sum()).collect();
        assert!(
            profiles.iter().all(|profile| profile.capped_frames(cap.get()) > 0),
            "{name}: a lane without a capped frame"
        );
        if sparse {
            assert!(
                profiles.iter().all(|profile| longest_run(&profile.per_frame, 0) >= 4),
                "{name}: a lane without a blank run of 4 frames: {:?}",
                profiles.iter().map(|profile| longest_run(&profile.per_frame, 0)).collect::<Vec<_>>()
            );
            assert!(
                profiles.iter().any(|profile| longest_run(&profile.per_frame, 0) >= 8),
                "{name}: no lane with a blank run of 8 frames for a wide window to skip"
            );
            assert!(
                counts[..classes - 1].iter().filter(|&&n| n > 0).count() >= 2,
                "{name}: fewer than two tokens spelled: {counts:?}"
            );
        } else {
            assert!(counts[..classes - 1].iter().all(|&n| n > 0), "{name}: a token never spelled: {counts:?}");
            assert!(profiles.iter().all(|profile| profile.blank_frames() > 0), "{name}: a lane without a blank frame");
        }

        for (w, decoded) in [
            (1usize, decode_with::<1>(&dec, &staged, &head, cap)),
            (2, decode_with::<2>(&dec, &staged, &head, cap)),
            (DECODE_WINDOW, decode_with::<DECODE_WINDOW>(&dec, &staged, &head, cap)),
            (8, decode_with::<8>(&dec, &staged, &head, cap)),
        ] {
            assert_eq!(decoded, reference, "{name}, W={w}: the block decode is not the eager loop's");
        }
    }
}

/// A frame emits at most `max_symbols_per_step` tokens: a joint that never
/// gives the blank makes every frame emit exactly that many — the eager loop
/// agrees — for any cap and any window.
#[test_case(10, DECODE_WINDOW; "the default ten a frame, W=4")]
#[test_case(1, 1; "one a frame, W=1")]
#[test_case(3, DECODE_WINDOW; "three a frame, W=4")]
#[test_case(2, 8; "two a frame, W=8")]
#[ignore = "heavy: an encoder JIT and a block JIT per case, 3-5 s in release per case"]
fn max_symbols_per_step_caps_a_frame(max_symbols: usize, w: usize) {
    let max_symbols_nz = NonZeroUsize::new(max_symbols).unwrap();
    let (model, staged) = decoding_fixture(false);
    let mut head = RnntHead::empty(model.config.d_model, RNNT_HIDDEN, 1, RNNT_HIDDEN, RNNT_CLASSES);
    // Class 0 wins every argmax, the blank's included: the frames do not matter.
    head.joint.out_b = Tensor::from_slice(
        (0..RNNT_CLASSES).map(|class| if class == 0 { 1.0e6 } else { -1.0e6 }).collect::<Vec<f32>>(),
    );
    head.predictor.prepare_for_inference().expect("the blank row");
    let dec = RnntDecoder::new(
        (0..RNNT_CLASSES - 1).map(|piece| piece.to_string()).collect::<Vec<_>>(),
        RnntOpts { max_symbols_per_step: max_symbols_nz },
    );

    let decoded = match w {
        1 => decode_with::<1>(&dec, &staged, &head, max_symbols_nz),
        DECODE_WINDOW => decode_with::<DECODE_WINDOW>(&dec, &staged, &head, max_symbols_nz),
        _ => decode_with::<8>(&dec, &staged, &head, max_symbols_nz),
    };
    let mut eager = EagerLabels::new(head, staged.rows.clone());
    assert_eq!(decoded, dec.decode_batch_labels(&staged.valid, &mut eager).expect("the eager label loop"));
    for (lane, (text, emissions)) in decoded.iter().enumerate() {
        let frames = staged.valid[lane];
        let expected: Vec<TokenEmission> =
            (0..frames * max_symbols).map(|i| TokenEmission { token_id: 0, frame: i / max_symbols }).collect();
        assert_eq!(emissions, &expected, "lane {lane}: a frame did not emit exactly {max_symbols}");
        assert_eq!(text.chars().count(), frames * max_symbols, "lane {lane}: the text is not its emissions");
    }
}

/// The block JIT carries its state in `state { .. }` slots: a wave of many
/// blocks terminates — the frame cursor really advances across blocks — and
/// `reset()` returns it to the cold start, so a second wave replays the first
/// tape for tape.
#[test]
#[ignore = "heavy: an encoder JIT at the config's frame bound and a block JIT over three waves, ~2 s in release"]
fn the_block_state_recycles_across_blocks_and_resets() {
    let config = rnnt_test_config();
    let (frames, shorter) = (config.max_encoder_frames, config.max_encoder_frames - 5);
    let model = rnnt_decoding_model(false);
    let staged = staged(&model, [4 * frames, 4 * shorter]);
    assert_eq!(staged.valid, [frames, shorter]);
    let mut backend = backend::<DECODE_WINDOW>(&staged, head(&model, HeadName::E2e), NonZeroUsize::new(3).unwrap());

    let wave = |backend: &mut RnntBlockBackend| -> Vec<(Vec<i32>, Vec<i32>, Vec<i32>)> {
        backend.reset().expect("reset");
        let mut blocks = Vec::new();
        while {
            let BlockTapes { tokens, emit, frames, active_any } = backend.run_block().expect("a block");
            blocks.push((tokens.to_vec(), emit.to_vec(), frames.to_vec()));
            assert!(blocks.len() < 64, "the wave never finished: the frame cursor is not carried across blocks");
            active_any
        } {}
        blocks
    };
    let first = wave(&mut backend);
    assert!(first.len() > 1, "a single-block wave: nothing crossed a block boundary");
    assert!(first.iter().any(|(_, emit, _)| emit.iter().any(|&e| e != 0)), "nothing was emitted");
    assert_eq!(first, wave(&mut backend), "reset did not restore the cold-start decode state");
}

/// A lane without frames decodes to nothing, beside a lane that decodes as it
/// does alone; and the decoder's own reset makes the next decode over both
/// lanes the eager loop's.
#[test]
#[ignore = "heavy: an encoder JIT and a block JIT, ~5 s in release"]
fn a_lane_without_frames_decodes_to_nothing() {
    let (model, staged) = decoding_fixture(false);
    let dec = decoder(&model, HeadName::Raw);
    let mut eager = EagerLabels::new(head(&model, HeadName::Raw), staged.rows.clone());
    let reference = dec.decode_batch_labels(&staged.valid, &mut eager).expect("the eager label loop");
    assert!(!reference[0].1.is_empty() && !reference[1].1.is_empty(), "the fixture decodes nothing");

    let mut backend = backend::<DECODE_WINDOW>(&staged, head(&model, HeadName::Raw), NonZeroUsize::new(3).unwrap());
    backend.set_valid(&[staged.valid[0], 0]).expect("the lanes' frame counts");
    let decoded = dec.decode_batch_blocks(&[staged.valid[0], 0], &mut backend).expect("the block decode");
    assert_eq!(decoded[1], (String::new(), Vec::new()), "a lane without frames decoded something");
    assert_eq!(decoded[0], reference[0], "a lane beside one without frames decoded otherwise than alone");

    backend.set_valid(&staged.valid).expect("the lanes' frame counts");
    assert_eq!(
        dec.decode_batch_blocks(&staged.valid, &mut backend).expect("the block decode"),
        reference,
        "a decode did not start from cold"
    );
}

/// The host staging `bind_rows` is the device staging `bind_frames` with the
/// frames read back: a decode over rows staged from the host is a decode over
/// the encoder plan's own output.
#[test]
#[ignore = "heavy: an encoder JIT and two block JITs, ~3 s in release"]
fn bind_rows_stages_every_lane() {
    let (model, staged) = decoding_fixture(false);
    for name in HeadName::ALL {
        let (dec, head) = (decoder(&model, name), head(&model, name));
        let from_device = dec
            .decode_batch_blocks(
                &staged.valid,
                &mut backend::<DECODE_WINDOW>(&staged, head.clone(), NonZeroUsize::new(3).unwrap()),
            )
            .expect("the block decode");
        let mut from_host: RnntBlockBackend =
            RnntBlockBackend::from_head(head, NonZeroUsize::new(3).unwrap(), 2, 2, staged.cap_t_sub)
                .expect("the block backend");
        from_host.bind_rows(&staged.rows).expect("stage the rows");
        from_host.set_valid(&staged.valid).expect("the lanes' frame counts");
        let from_host = dec.decode_batch_blocks(&staged.valid, &mut from_host).expect("the block decode");
        assert_eq!(
            from_host, from_device,
            "{name}: rows staged from the host decode otherwise than the encoder's frames"
        );
    }
}
