//! Every op against its own graph fallback on the device, on awkward
//! shapes; gated as every device test is ([`super::device_target`]).

mod cpu;

use svod_dtype::{DType, ScalarDType, default_device::default_device};
use svod_ir::{Op, SInt, ops};
use svod_tensor::{BoundVariable, Tensor, Variable};
use test_case::test_case;

use crate::ops::{self as tk, Act, Attn, Cache, Chunk, Conv, KeyMask, Linear, Qkv, Rotary};

/// `test` on a device with tk tables, with tuning off on its thread so it
/// does not measure every shape it touches (the untuned pick runs).
pub(super) fn untuned(test: impl FnOnce()) {
    if super::device_planner().is_some() {
        crate::tune::scoped(false, test);
    }
}

/// A realized `shape` tensor of `dtype` with values in `scale·[-1, 1)`.
pub(super) fn rand(shape: &[usize], seed: u64, scale: f32, dtype: DType) -> Tensor {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let data: Vec<f32> = (0..shape.iter().product()).map(|_| super::lcg(&mut s) as f32 * scale).collect();
    let t = Tensor::from_slice(&data).cast(dtype).try_reshape(shape.iter().map(|&d| d as isize).collect::<Vec<_>>());
    let t = t.unwrap().contiguous();
    t.realize().unwrap();
    t
}

/// `t` on the host; a dim bound to a variable reads at its bound value.
fn values(t: &Tensor) -> Vec<f64> {
    let shape = t.shape().unwrap();
    if shape.iter().all(SInt::is_const) {
        return t.cast(DType::Float32).to_vec::<f32>().unwrap().into_iter().map(f64::from).collect();
    }
    let live = |d: &SInt| match d {
        SInt::Const(v) => *v,
        SInt::Symbolic(u) => match u.op() {
            Op::Bind(ops::Bind { value, .. }) => match value.op() {
                Op::Const(c) => c.0.try_int().unwrap() as usize,
                other => panic!("bound to {other:?}"),
            },
            other => panic!("unbound dim {other:?}"),
        },
        SInt::Infer => unreachable!(),
    };
    let row: usize = shape[1..].iter().map(live).product();
    rebound(t, live(&shape[0]), row)
}

/// The first `batch` rows of `row` elements of `t`'s plan executed with the
/// batch variable `b` bound to `batch`.
fn rebound(t: &Tensor, batch: usize, row: usize) -> Vec<f64> {
    Rebound::new(&[t]).run(&[("b", batch as i64)], (batch, row, row)).remove(0)
}

/// The prepared plans of `outs` (f32 and contiguous), whose variables each
/// run binds anew. A realized symbolic dim is laid out at its bound, as
/// Tinygrad's: a `[N, k]` output's rows are `k`'s bound apart.
pub(super) struct Rebound(Vec<svod_runtime::ExecutionPlan>);

impl Rebound {
    pub(super) fn new(outs: &[&Tensor]) -> Self {
        Self(outs.iter().map(|t| t.cast(DType::Float32).contiguous().prepare().unwrap()).collect())
    }

    /// Every output's first `rows` rows of `cols` values, `stride` apart,
    /// under `vars`.
    pub(super) fn run(&mut self, vars: &[(&str, i64)], (rows, cols, stride): (usize, usize, usize)) -> Vec<Vec<f64>> {
        self.0
            .iter_mut()
            .map(|plan| {
                plan.execute_with_vars(vars).unwrap();
                let mut bytes = vec![0u8; rows * stride * 4];
                plan.output_buffer().unwrap().copyout_prefix(&mut bytes).unwrap();
                let values: Vec<f64> =
                    bytes.chunks(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap()))).collect();
                (0..rows).flat_map(|i| values[i * stride..][..cols].to_vec()).collect()
            })
            .collect()
    }
}

/// The graph kernel named `name` is in `t`'s graph.
pub(super) fn assert_kernel(t: &Tensor, name: &str) {
    let calls: Vec<String> = t
        .uop()
        .toposort()
        .iter()
        .filter_map(|u| match u.op() {
            Op::Call(ops::Call { info, .. }) => info.name.clone(),
            _ => None,
        })
        .collect();
    assert!(calls.iter().any(|n| n == name), "no {name} kernel among {calls:?}");
}

/// The tensors the first `name` kernel `t` depends on binds.
fn kernel_args(t: &Tensor, name: &str) -> usize {
    let call = t.uop().toposort().into_iter().find_map(|u| match u.op() {
        Op::Call(ops::Call { info, args, .. }) if info.name.as_deref() == Some(name) => Some(args.len()),
        _ => None,
    });
    call.unwrap_or_else(|| panic!("no {name} kernel"))
}

/// [`assert_rel_close`](super::assert_rel_close) of two tensors' values.
fn assert_tensors_close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    assert_values_close(what, &values(got), &values(want), tol);
}

fn assert_values_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    let worst = super::assert_rel_close(what, got, want, tol);
    eprintln!("{what}: max abs diff {worst:.3e} over {} elements", got.len());
}

/// `t`'s dim 0 shrunk to a bound variable, the way the JIT `batch_var` hands
/// batched inputs to the model.
pub(super) fn bound(t: &Tensor, var: &BoundVariable) -> Tensor {
    let mut ranges: Vec<Option<(SInt, SInt)>> = vec![None; t.shape().unwrap().len()];
    ranges[0] = Some((SInt::Const(0), var.as_sint()));
    t.try_shrink(ranges).unwrap()
}

/// `cap` batches, the variable `b` bound to the first `live`.
fn batch(cap: usize, live: usize) -> BoundVariable {
    Variable::new("b", 1, cap as i64).bind(live as i64).unwrap()
}

/// `y`, an op's output over inputs batched under `var`: its dim 0 the
/// variable, the `kernel` in its graph where named, and its live batches
/// `want`'s within `tol`.
fn assert_batched(what: &str, y: &Tensor, var: &BoundVariable, kernel: Option<&str>, want: &Tensor, tol: f64) {
    assert_eq!(y.shape().unwrap()[0], var.as_sint(), "{what}");
    if let Some(name) = kernel {
        assert_kernel(y, name);
    }
    assert_tensors_close(what, y, want, tol);
}

/// `t`'s first `n` rows.
fn first(t: &Tensor, n: usize) -> Tensor {
    let mut ranges: Vec<Option<(isize, isize)>> = vec![None; t.shape().unwrap().len()];
    ranges[0] = Some((0, n as isize));
    t.try_shrink(ranges).unwrap().contiguous()
}

// ---- linear ------------------------------------------------------------------

/// The graph over f32 copies of the operands: the kernel rounds once, at the
/// store, so it is held to the unrounded epilogue.
fn linear_reference(x: &Tensor, w: &Tensor, opts: Linear) -> Tensor {
    let f32 = |t: &Tensor| t.cast(DType::Float32);
    let (bias, residual) = (opts.bias.map(f32), opts.residual.map(f32));
    let tables = opts.rope.map(|r| (f32(r.cos), f32(r.sin), r.norm.map(|(w, eps)| (f32(w), eps))));
    let rope = opts.rope.zip(tables.as_ref()).map(|(r, (cos, sin, norm))| Rotary {
        cos,
        sin,
        norm: norm.as_ref().map(|(w, eps)| (w, *eps)),
        ..r
    });
    let opts = Linear { bias: bias.as_ref(), residual: residual.as_ref(), rope, ..opts };
    tk::linear::graph(&f32(x), &f32(w), opts).unwrap()
}

/// The GEMM kernel's `[lead.., n]` output over `[lead.., k]` rows: a bias,
/// each activation, gated (the weight's rows two halves, `2·n`), a residual
/// and its scale, in bf16 and f16.
#[test_case(&[37], 96, 64, Act::Gelu, true, false, true, None, DType::BFloat16; "m37 n96 bias gelu residual")]
#[test_case(&[3, 50], 64, 96, Act::None, false, false, true, None, DType::BFloat16; "two lead dims, residual")]
#[test_case(&[300], 200, 48, Act::Silu, true, false, false, None, DType::BFloat16; "bk 16, silu")]
#[test_case(&[2048], 512, 512, Act::None, false, false, false, None, DType::BFloat16; "large plain")]
#[test_case(&[3, 50], 64, 96, Act::None, true, false, true, Some(0.5), DType::BFloat16; "half-step residual")]
#[test_case(&[37], 96, 64, Act::Silu, false, false, false, Some(-2.0), DType::BFloat16; "scaled silu")]
#[test_case(&[77], 96, 128, Act::Silu, true, true, false, None, DType::BFloat16; "swiglu with bias")]
#[test_case(&[77], 96, 128, Act::Gelu, false, true, false, None, DType::BFloat16; "geglu")]
#[test_case(&[45], 64, 64, Act::None, false, false, false, None, DType::Float16; "f16")]
#[allow(clippy::too_many_arguments)]
fn linear_matches_the_graph(
    lead: &[usize],
    n: usize,
    k: usize,
    act: Act,
    bias: bool,
    gated: bool,
    residual: bool,
    scale: Option<f32>,
    dtype: DType,
) {
    untuned(|| {
        let rows = if gated { 2 * n } else { n };
        let x = rand(&[lead, &[k]].concat(), 1, 1.0, dtype.clone());
        let w = rand(&[rows, k], 2, 0.5, dtype.clone());
        let b = rand(&[rows], 3, 1.0, dtype.clone());
        let r = rand(&[lead, &[n]].concat(), 4, 2.0, dtype);
        let opts = Linear {
            bias: bias.then_some(&b),
            act,
            gated,
            residual: residual.then_some(&r),
            scale,
            rope: None,
            into: None,
        };
        let y = tk::linear(&x, &w, opts).unwrap();
        let dims: Vec<SInt> = lead.iter().chain([&n]).map(|&d| SInt::Const(d)).collect();
        assert_eq!(y.shape().unwrap().to_vec(), dims);
        assert_kernel(&y, "gemm");
        assert_tensors_close("linear", &y, &linear_reference(&x, &w, opts), 2e-2);
    });
}

/// An op records what it ran as a value ([`tk::chosen`]): the kernel
/// family with the pick's config, or why the graph ran instead.
#[test]
fn an_op_records_what_it_ran() {
    untuned(|| {
        let (x, w) = (rand(&[37, 64], 1, 1.0, DType::BFloat16), rand(&[96, 64], 2, 0.5, DType::BFloat16));
        tk::linear(&x, &w, Linear::default()).unwrap();
        let Some(tk::Chosen::Kernel { op, family, cfg }) = tk::chosen() else { panic!("no record") };
        assert_eq!((op, family), ("linear", "gemm"));
        assert!(cfg.starts_with("GemmCfg { tile: ["), "the pick's text: {cfg}");

        // f32 keeps the graph, and the record says why.
        let (x, w) = (rand(&[37, 64], 1, 1.0, DType::Float32), rand(&[96, 64], 2, 0.5, DType::Float32));
        tk::linear(&x, &w, Linear::default()).unwrap();
        assert_eq!(tk::chosen(), Some(tk::Chosen::Graph { op: "linear", why: tk::shape::Fallback::Dtype }));
    });
}

/// Operands that are lazy views (a transpose, a reshape) are materialized
/// for the kernel.
#[test]
fn linear_takes_lazy_views() {
    untuned(|| {
        let xt = rand(&[64, 40], 8, 1.0, DType::BFloat16);
        let x = xt.try_transpose(0, 1).unwrap().try_reshape([4, 10, 64]).unwrap();
        let w = rand(&[2, 32, 64], 9, 0.5, DType::BFloat16).try_reshape([64, 64]).unwrap();
        let y = tk::linear(&x, &w, Linear::default()).unwrap();
        assert_kernel(&y, "gemm");
        assert_tensors_close("linear of views", &y, &tk::linear::graph(&x, &w, Linear::default()).unwrap(), 2e-2);
    });
}

/// A kernel's output lives where the scheduler keeps graph intermediates:
/// device-local on a backend that tells it apart (no host mapping, so a GPU
/// write never faults in managed pages), read back through `copyout`.
#[test]
fn kernel_outputs_are_device_local() {
    untuned(|| {
        let local = svod_device::registry::registry().get(&default_device()).unwrap().supports_device_local();
        let (x, w) = (rand(&[96, 64], 10, 1.0, DType::BFloat16), rand(&[64, 64], 11, 0.5, DType::BFloat16));
        let y = tk::linear(&x, &w, Linear::default()).unwrap();
        assert_kernel(&y, "gemm");
        y.realize().unwrap();
        assert_eq!(y.buffer().unwrap().as_host_bytes().is_err(), local, "host-mapped: {}", !local);
        assert_tensors_close(
            "linear read through copyout",
            &y,
            &tk::linear::graph(&x, &w, Linear::default()).unwrap(),
            2e-2,
        );
    });
}

/// A batch bound below its capacity: one GEMM over the live batches only,
/// the output shrunk to the live dim.
#[test]
fn linear_under_a_batch_variable() {
    untuned(|| {
        let (cap, live, rows, n, k) = (4, 3, 37, 64, 64);
        let x = rand(&[cap, rows, k], 10, 1.0, DType::BFloat16);
        let r = rand(&[cap, rows, n], 11, 1.0, DType::BFloat16);
        let w = rand(&[2 * n, k], 12, 0.5, DType::BFloat16);
        let b = rand(&[2 * n], 13, 1.0, DType::BFloat16);
        let var = batch(cap, live);
        let [xb, rb] = [&x, &r].map(|t| bound(t, &var));
        let opts = Linear {
            bias: Some(&b),
            act: Act::Silu,
            gated: true,
            residual: Some(&rb),
            scale: Some(0.5),
            rope: None,
            into: None,
        };
        let y = tk::linear(&xb, &w, opts).unwrap();
        let [xs, rs] = [&x, &r].map(|t| first(t, live));
        let want = linear_reference(&xs, &w, Linear { residual: Some(&rs), ..opts });
        assert_batched("batched linear", &y, &var, Some("gemm"), &want, 2e-2);
        // The same plan serves a smaller batch.
        let [xs, rs] = [&x, &r].map(|t| first(t, 1));
        let want = values(&linear_reference(&xs, &w, Linear { residual: Some(&rs), ..opts }));
        assert_values_close("rebound linear", &rebound(&y, 1, rows * n), &want, 2e-2);
    });
}

/// A fused projection's first heads turn in the GEMM's store, its values
/// after them stored as they are: against the graph's rotation of the f32
/// product, on rows no tile divides and under a bias; tables off the stream
/// dtype leave the turn to the graph, after a plain kernel. `args`: the
/// tensors the kernel binds, the tables among them where it turns. `normed`
/// heads are RMS-normalized before the turn (Qwen3's), `by_token` tables
/// hold a row per token of every batch.
#[test_case(&[2, 37], [4, 2, 64], false, DType::BFloat16, [false, false], 5; "grouped heads, partial rows")]
#[test_case(&[1, 100], [12, 12, 64], true, DType::BFloat16, [false, false], 6; "ModernBERT's heads under a bias")]
#[test_case(&[3, 16], [2, 1, 128], false, DType::BFloat16, [false, false], 5; "d 128")]
#[test_case(&[2, 37], [4, 2, 64], false, DType::Float32, [false, false], 3; "f32 tables")]
#[test_case(&[2, 37], [4, 2, 64], false, DType::BFloat16, [true, false], 6; "normed heads")]
#[test_case(&[3, 70], [16, 8, 128], false, DType::BFloat16, [true, true], 6; "Qwen3's heads, tables by token")]
#[test_case(&[2, 37], [4, 2, 64], true, DType::BFloat16, [false, true], 6; "tables by token under a bias")]
#[test_case(&[2, 37], [4, 2, 64], false, DType::Float32, [true, false], 3; "normed heads under f32 tables")]
fn turned_linear_matches_the_graph(
    lead: &[usize],
    [h, h_kv, d]: [usize; 3],
    bias: bool,
    tables: DType,
    [normed, by_token]: [bool; 2],
    args: usize,
) {
    untuned(|| {
        let (k, n) = (128, (h + 2 * h_kv) * d);
        let x = rand(&[lead, &[k]].concat(), 40, 1.0, DType::BFloat16);
        let w = rand(&[n, k], 41, 0.3, DType::BFloat16);
        let b = rand(&[n], 42, 1.0, DType::BFloat16);
        // By token, batch `b`'s token `t` sits at position `b·T + t`.
        let (cos, sin) = match by_token {
            true => {
                let (cos, sin) = rope_tables(1, lead[0] * lead[1], d, tables);
                let rows = |x: Tensor| x.try_reshape([lead[0], lead[1], 1, d / 2]).unwrap();
                (rows(cos), rows(sin))
            }
            false => rope_tables(1, lead[1], d, tables),
        };
        let weight = rand(&[(h + h_kv) * d], 45, 1.0, DType::BFloat16);
        let norm = normed.then_some((&weight, 1e-6));
        let rope = Rotary { cos: &cos, sin: &sin, heads: h + h_kv, head_dim: d, norm };
        let opts = Linear { bias: bias.then_some(&b), rope: Some(rope), ..Linear::default() };
        let y = tk::linear(&x, &w, opts).unwrap();
        assert_eq!(kernel_args(&y, "gemm"), args, "the tensors the GEMM binds");
        assert_tensors_close("turned linear", &y, &linear_reference(&x, &w, opts), 2e-2);
    });
}

/// The turn under a batch bound below its capacity: every batch's rows at
/// the table's positions, the same flattened plan rebound to one batch.
#[test]
fn turned_linear_under_a_batch_variable() {
    untuned(|| {
        let (cap, live, t, [h, h_kv, d], k) = (4, 3, 37, [4, 2, 64], 128);
        let n = (h + 2 * h_kv) * d;
        let x = rand(&[cap, t, k], 43, 1.0, DType::BFloat16);
        let w = rand(&[n, k], 44, 0.3, DType::BFloat16);
        let (cos, sin) = rope_tables(1, t, d, DType::BFloat16);
        let var = batch(cap, live);
        let xb = bound(&x, &var);
        let opts = Linear {
            rope: Some(Rotary { cos: &cos, sin: &sin, heads: h + h_kv, head_dim: d, norm: None }),
            ..Linear::default()
        };
        let y = tk::linear(&xb, &w, opts).unwrap();
        assert_eq!(kernel_args(&y, "gemm"), 5, "the kernel turns");
        let want = linear_reference(&first(&x, live), &w, opts);
        assert_batched("batched turned linear", &y, &var, None, &want, 2e-2);
        let want = values(&linear_reference(&first(&x, 1), &w, opts));
        assert_values_close("rebound turned linear", &rebound(&y, 1, t * n), &want, 2e-2);
    });
}

/// A `[b, l, K]` linear under batch and sequence variables bound below
/// capacity, with a bias, a gated weight, a scale and a residual: the rows
/// of every batch flattened into one GEMM match the concrete graph on the
/// live `[b, l]` slice, across rebinds down to one row of one batch.
#[test]
fn linear_under_batch_and_sequence_variables() {
    untuned(|| {
        let (b_cap, l_cap, n, k) = (4usize, 64usize, 64usize, 128usize);
        let b_var = Variable::new("b", 1, b_cap as i64).bind(3).unwrap();
        let l_var = Variable::new("l", 1, l_cap as i64).bind(20).unwrap();
        let x = rand(&[b_cap, l_cap, k], 80, 1.0, DType::BFloat16);
        let r = rand(&[b_cap, l_cap, n], 81, 1.0, DType::BFloat16);
        let w = rand(&[2 * n, k], 82, 0.5, DType::BFloat16);
        let bias = rand(&[2 * n], 83, 1.0, DType::BFloat16);
        let symbolic = |t: &Tensor| {
            t.try_shrink([Some((SInt::Const(0), b_var.as_sint())), Some((SInt::Const(0), l_var.as_sint())), None])
                .unwrap()
        };
        let (xb, rb) = (symbolic(&x), symbolic(&r));
        let opts = Linear {
            bias: Some(&bias),
            act: Act::Silu,
            gated: true,
            residual: Some(&rb),
            scale: Some(0.5),
            rope: None,
            into: None,
        };
        let y = tk::linear(&xb, &w, opts).unwrap();
        assert_kernel(&y, "gemm");
        let live = |t: &Tensor, b: usize, l: usize| {
            let mut ranges: Vec<Option<(isize, isize)>> = vec![None; 3];
            ranges[0] = Some((0, b as isize));
            ranges[1] = Some((0, l as isize));
            t.try_shrink(ranges).unwrap().contiguous()
        };
        for (b, l) in [(3usize, 20usize), (1, 9), (2, 37), (1, 1)] {
            let got = rebound_flat(&y, &[&b_var, &l_var], (b, l));
            let want = linear_reference(&live(&x, b, l), &w, Linear { residual: Some(&live(&r, b, l)), ..opts });
            assert_values_close(&format!("flattened linear b={b} l={l}"), &got, &values(&want), 2e-2);
        }
    });
}

/// A fused projection under batch and sequence variables, its tables by
/// token for every batch (`[b, l, 1, d/2]`, per-batch in the kernel): each
/// batch's rows read their own table rows, across rebinds.
#[test]
fn turned_linear_under_batch_and_sequence_variables() {
    untuned(|| {
        let (b_cap, l_cap, [h, h_kv, d], k) = (4usize, 64usize, [4, 2, 64], 128usize);
        let n = (h + 2 * h_kv) * d;
        let b_var = Variable::new("b", 1, b_cap as i64).bind(3).unwrap();
        let l_var = Variable::new("l", 1, l_cap as i64).bind(20).unwrap();
        // Batch `b`'s token `t` sits at table position `b·L + t`.
        let shaped = |t: Tensor| t.try_reshape([b_cap, l_cap, 1, d / 2]).unwrap();
        let (cos, sin) = rope_tables(1, b_cap * l_cap, d, DType::BFloat16);
        let (cos, sin) = (shaped(cos), shaped(sin));
        let x = rand(&[b_cap, l_cap, k], 84, 1.0, DType::BFloat16);
        let w = rand(&[n, k], 85, 0.3, DType::BFloat16);
        let symbolic = |t: &Tensor| {
            let mut ranges: Vec<Option<(SInt, SInt)>> = vec![None; t.shape().unwrap().len()];
            ranges[0] = Some((SInt::Const(0), b_var.as_sint()));
            ranges[1] = Some((SInt::Const(0), l_var.as_sint()));
            t.try_shrink(ranges).unwrap()
        };
        let (xb, cos, sin) = (symbolic(&x), symbolic(&cos), symbolic(&sin));
        let rope = Rotary { cos: &cos, sin: &sin, heads: h + h_kv, head_dim: d, norm: None };
        let y = tk::linear(&xb, &w, Linear { rope: Some(rope), ..Default::default() }).unwrap();
        assert_eq!(kernel_args(&y, "gemm"), 5, "the kernel turns");
        let live = |t: &Tensor, b: usize, l: usize| {
            let mut ranges: Vec<Option<(isize, isize)>> = vec![None; t.shape().unwrap().len()];
            ranges[0] = Some((0, b as isize));
            ranges[1] = Some((0, l as isize));
            t.try_shrink(ranges).unwrap().contiguous()
        };
        for (b, l) in [(3usize, 20usize), (1, 9), (4, 64), (1, 1)] {
            let got = rebound_flat(&y, &[&b_var, &l_var], (b, l));
            let (cos, sin) = (live(&cos, b, l), live(&sin, b, l));
            let rope = Rotary { cos: &cos, sin: &sin, heads: h + h_kv, head_dim: d, norm: None };
            let want = linear_reference(&live(&x, b, l), &w, Linear { rope: Some(rope), ..Default::default() });
            assert_values_close(&format!("flattened turned linear b={b} l={l}"), &got, &values(&want), 2e-2);
        }
    });
}

/// A flattened linear stores its live rows alone: into a poisoned wider
/// buffer, every batch's rows past the live length and the batches past the
/// live count keep their poison, in the stored channels as beside them.
#[test]
fn flattened_linear_leaves_its_padding_unwritten() {
    untuned(|| {
        let (b_cap, l_cap, n, k) = (4usize, 64usize, 64usize, 128usize);
        let b_var = Variable::new("b", 1, b_cap as i64).bind(3).unwrap();
        let l_var = Variable::new("l", 1, l_cap as i64).bind(20).unwrap();
        let into = rand(&[b_cap, l_cap, 2 * n], 90, 1.0, DType::BFloat16);
        let poison = values(&into);
        let x = poisoned_rows([b_cap, l_cap, k], [3, 20], 91);
        let w = rand(&[n, k], 92, 0.5, DType::BFloat16);
        let symbolic = |t: &Tensor| {
            let mut ranges: Vec<Option<(SInt, SInt)>> = vec![None; 3];
            ranges[0] = Some((SInt::Const(0), b_var.as_sint()));
            ranges[1] = Some((SInt::Const(0), l_var.as_sint()));
            t.try_shrink(ranges).unwrap()
        };
        let y =
            tk::linear(&symbolic(&x), &w, Linear { into: Some((&symbolic(&into), n)), ..Default::default() }).unwrap();
        assert_kernel(&y, "gemm");
        y.realize().unwrap();
        // The `into` storage after the store, read whole: the op's returned
        // tensor is materialized apart, at the live shape.
        let mut bytes = vec![0u8; b_cap * l_cap * 2 * n * 2];
        into.buffer().unwrap().copyout(&mut bytes).unwrap();
        let got = super::decode(ScalarDType::BFloat16, &bytes);
        let x_live = x.try_shrink([Some((0, 3)), Some((0, 20)), None]).unwrap().contiguous();
        let want = values(&linear_reference(&x_live, &w, Linear::default()));
        let width = 2 * n;
        for bb in 0..b_cap {
            for t in 0..l_cap {
                let at = (bb * l_cap + t) * width;
                if bb < 3 && t < 20 {
                    let row = &got[at + n..at + width];
                    let want = &want[(bb * 20 + t) * n..][..n];
                    assert_values_close(&format!("into [{bb}, {t}]"), row, want, 2e-2);
                    let kept = got[at..at + n].iter().zip(&poison[at..at + n]).all(|(g, p)| g == p);
                    assert!(kept, "the channels beside the store [{bb}, {t}] were written");
                } else {
                    let kept = got[at..at + width].iter().zip(&poison[at..at + width]).all(|(g, p)| g == p);
                    assert!(
                        kept,
                        "a padding row [{bb}, {t}] was written: got {:?}, poison {:?}",
                        &got[at..at + 8],
                        &poison[at..at + 8]
                    );
                }
            }
        }
    });
}

/// A realized bf16 `[b, l, w]` tensor of `seed`'s draws in the live
/// `[b_live, l_live]` rows, NaN in every other row.
fn poisoned_rows([b_cap, l_cap, w]: [usize; 3], [b_live, l_live]: [usize; 2], seed: u64) -> Tensor {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let data: Vec<f32> = (0..b_cap * l_cap * w)
        .map(|i| {
            let (b, t) = (i / (l_cap * w), i / w % l_cap);
            if b < b_live && t < l_live { super::lcg(&mut s) as f32 } else { f32::NAN }
        })
        .collect();
    let t = Tensor::from_slice(&data).cast(DType::BFloat16).try_reshape([b_cap, l_cap, w]).unwrap();
    t.contiguous().realize().unwrap();
    t
}

/// `t` `[b, l, ...]` under two variables bound to `(b, l)`: its live rows,
/// read at the capacity's strides.
fn rebound_flat(t: &Tensor, vars: &[&BoundVariable; 2], (b, l): (usize, usize)) -> Vec<f64> {
    let out = t.cast(DType::Float32);
    let shape = svod_tensor::jit::OutputShape::capture(&out, vars).unwrap();
    let mut plan = out.prepare().unwrap();
    plan.execute_with_vars(&[(vars[0].variable().name(), b as i64), (vars[1].variable().name(), l as i64)]).unwrap();
    let row: usize = t.shape().unwrap()[2..].iter().map(|d| d.vmax().unwrap()).product();
    let layout = shape.layout(&[b as i64, l as i64]).unwrap();
    let got: Vec<f64> = svod_tensor::jit::to_vec_layout::<f32>(plan.output_buffer_at(0).unwrap(), &layout)
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    assert_eq!(got.len(), b * l * row);
    got
}

// ---- attention ----------------------------------------------------------------

struct AttnCase {
    b: usize,
    t: usize,
    tk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
    causal: bool,
    lens: Option<Vec<i32>>,
    window: Option<(usize, usize)>,
    chunk: Option<Chunk>,
    /// A bool key mask hiding every fifth key, and packed segments of 30 rows.
    key_mask: bool,
    segments: bool,
    /// The rows of a `[rows, h, t, tk]` bias in `2·[-1, 1)`: 1 or `b`.
    bias: Option<usize>,
    /// The type of `q`, `k`, `v` and the bias.
    dtype: DType,
}

struct AttnInputs {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lens: Option<Tensor>,
    key_mask: Option<Tensor>,
    seg_start: Option<Tensor>,
    bias: Option<Tensor>,
}

impl AttnInputs {
    fn opts(&self, c: &AttnCase) -> Attn<'_> {
        let keys = match (&self.lens, &self.key_mask) {
            (Some(lens), _) => KeyMask::Lens(lens),
            (None, Some(mask)) => KeyMask::Bool(mask),
            (None, None) => KeyMask::None,
        };
        let (seg_start, bias) = (self.seg_start.as_ref(), self.bias.as_ref());
        Attn { causal: c.causal, keys, window: c.window, chunk: c.chunk, seg_start, bias, ..Attn::default() }
    }
}

fn attn_inputs(c: &AttnCase, cap: usize) -> AttnInputs {
    let realized = |t: Tensor| {
        t.realize().unwrap();
        t
    };
    let q = rand(&[cap, c.t, c.h, c.d], 20, 1.0, c.dtype.clone());
    let k = rand(&[cap, c.tk, c.h_kv, c.d], 21, 1.0, c.dtype.clone());
    let v = rand(&[cap, c.tk, c.h_kv, c.d], 22, 1.0, c.dtype.clone());
    let lens = c.lens.as_ref().map(|l| {
        let mut l = l.clone();
        l.resize(cap, c.tk as i32);
        realized(Tensor::from_slice(&l))
    });
    let key_mask = c.key_mask.then(|| {
        let mask: Vec<bool> = (0..cap * c.tk).map(|x| (x / c.tk + x % c.tk) % 5 != 2).collect();
        realized(Tensor::from_slice(&mask).try_reshape([cap, c.tk]).unwrap())
    });
    let seg_start = c.segments.then(|| {
        let seg: Vec<i32> = (0..cap * c.t).map(|x| (x % c.t - x % c.t % 30) as i32).collect();
        realized(Tensor::from_slice(&seg).try_reshape([cap, c.t]).unwrap())
    });
    let bias = c.bias.map(|rows| rand(&[rows.min(cap), c.h, c.t, c.tk], 23, 2.0, c.dtype.clone()));
    AttnInputs { q, k, v, lens, key_mask, seg_start, bias }
}

/// `b` batches of `[t, tk]` query/key rows, `[h, h_kv]` heads of width `d`.
fn case(
    b: usize,
    [t, tk]: [usize; 2],
    [h, h_kv]: [usize; 2],
    d: usize,
    causal: bool,
    lens: Option<&[i32]>,
) -> AttnCase {
    let lens = lens.map(<[i32]>::to_vec);
    AttnCase {
        b,
        t,
        tk,
        h,
        h_kv,
        d,
        causal,
        lens,
        window: None,
        chunk: None,
        key_mask: false,
        segments: false,
        bias: None,
        dtype: DType::BFloat16,
    }
}

const CHUNKS: Option<Chunk> = Some(Chunk { size: 8, left: Some(16), right: 0 });

#[test_case(case(2, [100, 100], [4, 4], 64, false, Some(&[100, 61])); "t100 key lens")]
#[test_case(case(1, [200, 200], [2, 2], 64, true, None); "causal t200")]
#[test_case(case(2, [128, 128], [8, 2], 64, true, Some(&[128, 77])); "gqa 8 over 2")]
#[test_case(case(2, [100, 100], [4, 2], 128, true, Some(&[90, 100])); "d128 gqa causal lens")]
#[test_case(case(2, [37, 150], [4, 4], 64, false, None); "cross attention")]
#[test_case(AttnCase { window: Some((64, 64)), ..case(2, [300, 300], [4, 4], 64, false, None) }; "window 64 each side")]
#[test_case(AttnCase { key_mask: true, ..case(2, [100, 100], [4, 4], 64, false, None) }; "bool key mask")]
#[test_case(AttnCase { key_mask: true, window: Some((10, 0)), ..case(2, [130, 130], [4, 2], 128, true, None) }; "d128 causal window bool mask")]
#[test_case(AttnCase { segments: true, ..case(2, [200, 200], [4, 2], 64, true, None) }; "causal packed segments")]
#[test_case(AttnCase { segments: true, key_mask: true, ..case(1, [96, 96], [4, 4], 48, true, None) }; "d48 causal segments bool mask")]
#[test_case(case(2, [150, 150], [4, 4], 48, false, Some(&[150, 100])); "d48 key lens")]
#[test_case(AttnCase { bias: Some(2), ..case(2, [100, 100], [4, 4], 64, false, None) }; "bias per batch")]
#[test_case(AttnCase { bias: Some(1), ..case(2, [130, 130], [4, 2], 128, true, None) }; "d128 gqa causal shared bias")]
#[test_case(AttnCase { bias: Some(2), ..case(2, [99, 99], [4, 4], 64, false, Some(&[99, 50])) }; "bias with key lens")]
#[test_case(AttnCase { bias: Some(2), ..case(2, [37, 150], [4, 4], 64, false, None) }; "biased cross attention")]
#[test_case(AttnCase { bias: Some(1), segments: true, ..case(2, [200, 200], [4, 2], 64, true, None) }; "bias over packed segments")]
#[test_case(AttnCase { chunk: CHUNKS, ..case(2, [300, 300], [4, 4], 48, false, Some(&[300, 171])) }; "d48 chunks of 8, sixteen behind, lens")]
#[test_case(AttnCase { chunk: Some(Chunk { size: 24, left: None, right: 1 }), ..case(2, [200, 200], [4, 2], 64, false, None) }; "chunks of 24, every earlier one and one ahead")]
#[test_case(AttnCase { chunk: Some(Chunk { size: 16, left: Some(1), right: 0 }), key_mask: true, ..case(1, [100, 100], [4, 4], 128, false, None) }; "d128 chunks with a bool mask")]
#[test_case(AttnCase { dtype: DType::Float16, ..case(1, [70, 70], [2, 2], 64, true, None) }; "f16 causal")]
#[test_case(AttnCase { dtype: DType::Float16, bias: Some(1), ..case(1, [70, 70], [2, 2], 64, true, None) }; "f16 biased causal")]
fn attention_matches_the_graph(c: AttnCase) {
    untuned(|| {
        let inputs = attn_inputs(&c, c.b);
        let opts = inputs.opts(&c);
        let o = tk::attention(&inputs.q, &inputs.k, &inputs.v, opts).unwrap();
        assert_kernel(&o, "flash_attention");
        assert_tensors_close(
            "attention",
            &o,
            &tk::attention::graph(&inputs.q, &inputs.k, &inputs.v, opts).unwrap(),
            2e-2,
        );
    });
}

/// Scores that climb across key blocks (a bias ramp along the keys) make the
/// kernel adopt new row maxima mid-sequence, so the accumulator's skippable
/// rescale runs on the device while it holds earlier blocks' work: slowly
/// after a stale maximum, steeply on every block.
#[test_case(0.1, false; "a slow climb")]
#[test_case(1.0, false; "a steep climb")]
#[test_case(0.1, true; "a slow causal climb")]
fn climbing_scores_match_the_graph(per_key: f32, causal: bool) {
    untuned(|| {
        let c = AttnCase { bias: Some(2), ..case(2, [200, 200], [4, 4], 64, causal, None) };
        let mut inputs = attn_inputs(&c, c.b);
        let ramp: Vec<f32> = (0..c.b * c.h * c.t * c.tk).map(|i| per_key * (i % c.tk) as f32).collect();
        let ramp = Tensor::from_slice(&ramp).try_reshape([c.b, c.h, c.t, c.tk]).unwrap().cast(DType::BFloat16);
        ramp.realize().unwrap();
        inputs.bias = Some(ramp);
        let opts = inputs.opts(&c);
        let o = tk::attention(&inputs.q, &inputs.k, &inputs.v, opts).unwrap();
        assert_kernel(&o, "flash_attention");
        let want = tk::attention::graph(&inputs.q, &inputs.k, &inputs.v, opts).unwrap();
        assert_tensors_close("climbing attention", &o, &want, 2e-2);
    });
}

/// A packed projection `[B, T, (h + 2·h_kv)·d]` and its three parts.
fn packed(c: &AttnCase, cap: usize) -> (Tensor, [Tensor; 3]) {
    let qkv = rand(&[cap, c.t, (c.h + 2 * c.h_kv) * c.d], 24, 1.0, DType::BFloat16);
    let parts = qkv.split(&[c.h * c.d, c.h_kv * c.d, c.h_kv * c.d], -1).unwrap();
    let head = |p: &Tensor, n: usize| p.try_reshape([cap, c.t, n, c.d]).unwrap().contiguous();
    let (q, k, v) = (head(&parts[0], c.h), head(&parts[1], c.h_kv), head(&parts[2], c.h_kv));
    (qkv, [q, k, v])
}

/// Attention over a packed projection reads its heads in place: it matches
/// the graph over the parts, and the split kernel bit for bit, under a
/// window, a key mask, key lengths, causal masking and grouped heads.
#[test_case(case(2, [100, 100], [4, 4], 64, false, None); "plain")]
#[test_case(AttnCase { key_mask: true, window: Some((64, 64)), ..case(2, [300, 300], [4, 4], 64, false, None) }; "bool mask, window")]
#[test_case(case(2, [128, 128], [8, 2], 64, true, Some(&[128, 77])); "gqa causal lens")]
#[test_case(case(1, [96, 96], [2, 1], 128, false, None); "d 128 gqa")]
fn packed_attention_matches_the_split_kernel(c: AttnCase) {
    untuned(|| {
        let inputs = attn_inputs(&c, c.b);
        let opts = inputs.opts(&c);
        let (qkv, [q, k, v]) = packed(&c, c.b);
        let o = tk::attention_packed(&qkv, c.h, c.h_kv, opts).unwrap();
        assert_kernel(&o, "flash_attention_packed");
        assert_tensors_close("packed attention", &o, &tk::attention::graph(&q, &k, &v, opts).unwrap(), 2e-2);
        let split = tk::attention(&q, &k, &v, opts).unwrap();
        assert_kernel(&split, "flash_attention");
        assert!(values(&o) == values(&split), "packed and split kernels differ");
    });
}

#[test]
fn packed_attention_under_a_batch_variable() {
    untuned(|| {
        let (cap, live) = (3, 2);
        let c = AttnCase { key_mask: true, ..case(cap, [96, 96], [4, 2], 64, false, None) };
        let AttnInputs { key_mask, .. } = attn_inputs(&c, cap);
        let key_mask = key_mask.unwrap();
        let (qkv, [q, k, v]) = packed(&c, cap);
        let var = batch(cap, live);
        let [qkv_b, mask_b] = [&qkv, &key_mask].map(|t| bound(t, &var));
        let opts = |mask| Attn { keys: KeyMask::Bool(mask), window: Some((16, 16)), ..Attn::default() };
        let o = tk::attention_packed(&qkv_b, c.h, c.h_kv, opts(&mask_b)).unwrap();
        let [qs, ks, vs, ms] = [&q, &k, &v, &key_mask].map(|t| first(t, live));
        let want = tk::attention::graph(&qs, &ks, &vs, opts(&ms)).unwrap();
        assert_batched("batched packed attention", &o, &var, Some("flash_attention_packed"), &want, 2e-2);
    });
}

#[test]
fn attention_under_a_batch_variable() {
    untuned(|| {
        let (cap, live) = (3, 2);
        let c = case(cap, [96, 96], [4, 2], 64, false, Some(&[96, 40, 5]));
        let AttnInputs { q, k, v, lens, .. } = attn_inputs(&c, cap);
        let lens = lens.unwrap();
        let var = batch(cap, live);
        let [qb, kb, vb, lb] = [&q, &k, &v, &lens].map(|t| bound(t, &var));
        let opts = |lens| Attn { keys: KeyMask::Lens(lens), scale: Some(0.2), ..Attn::default() };
        let o = tk::attention(&qb, &kb, &vb, opts(&lb)).unwrap();
        let [qs, ks, vs, ls] = [&q, &k, &v, &lens].map(|t| first(t, live));
        let want = tk::attention::graph(&qs, &ks, &vs, opts(&ls)).unwrap();
        assert_batched("batched attention", &o, &var, Some("flash_attention"), &want, 2e-2);
    });
}

/// A per-batch and a shared bias under a batch bound below its capacity.
#[test_case(true; "per batch")]
#[test_case(false; "shared")]
fn biased_attention_under_a_batch_variable(per_batch: bool) {
    untuned(|| {
        let (cap, live) = (3, 2);
        let c =
            AttnCase { bias: Some(if per_batch { cap } else { 1 }), ..case(cap, [99, 99], [4, 4], 64, false, None) };
        let AttnInputs { q, k, v, bias, .. } = attn_inputs(&c, cap);
        let bias = bias.unwrap();
        let var = batch(cap, live);
        let [qb, kb, vb] = [&q, &k, &v].map(|t| bound(t, &var));
        let bb = if per_batch { bound(&bias, &var) } else { bias.clone() };
        let o = tk::attention(&qb, &kb, &vb, Attn { bias: Some(&bb), ..Attn::default() }).unwrap();
        let [qs, ks, vs] = [&q, &k, &v].map(|t| first(t, live));
        let bs = if per_batch { first(&bias, live) } else { bias };
        let want = tk::attention::graph(&qs, &ks, &vs, Attn { bias: Some(&bs), ..Attn::default() }).unwrap();
        assert_batched("batched biased attention", &o, &var, Some("flash_attention"), &want, 2e-2);
    });
}

/// A decoder step: `t` queries per lane against a cache of three layers'
/// heads shared by two windows, each lane reading its window's row, the
/// step's own `appended` keys after it (all seen, or `counted` per lane);
/// with and without key splits.
#[test_case([1, 64, 20, 1500], Some(4), 1, false, false; "one query, 1500 keys, four splits")]
#[test_case([1, 128, 8, 300], None, 1, false, false; "d 128 unsplit")]
#[test_case([3, 64, 4, 200], Some(2), 1, false, false; "three queries, two splits")]
#[test_case([3, 64, 4, 200], Some(2), 1, false, true; "biased, three queries, two splits")]
#[test_case([8, 48, 16, 128], None, 8, false, false; "a streaming chunk: eight queries, eight appended, d 48")]
#[test_case([16, 48, 16, 128], Some(2), 16, true, false; "sixteen counted appended, two splits")]
#[test_case([8, 64, 4, 128], None, 8, true, true; "biased, counted appended")]
fn cached_attention_matches_the_graph(
    [t, d, h, tk]: [usize; 4],
    splits: Option<usize>,
    appended: usize,
    counted: bool,
    biased: bool,
) {
    untuned(|| {
        let (b, rows, layers) = (5, 2, 3);
        let q = rand(&[b, t, h, d], 40, 1.0, DType::BFloat16);
        let k = rand(&[rows, tk, layers * h, d], 41, 1.0, DType::BFloat16);
        let v = rand(&[rows, tk, layers * h, d], 42, 1.0, DType::BFloat16);
        let k_app = rand(&[b, appended, h, d], 43, 1.0, DType::BFloat16);
        let v_app = rand(&[b, appended, h, d], 44, 1.0, DType::BFloat16);
        let realized = |v: Vec<i32>| {
            let t = Tensor::from_slice(&v);
            t.realize().unwrap();
            t
        };
        let lens = realized(vec![tk as i32, 1, 37, tk as i32 - 1, 0]);
        let row_map = realized(vec![0, 1, 1, 0, 1]);
        let seen = realized((0..b).map(|lane| (appended as i32 - lane as i32 % 3).max(1)).collect());
        let app_lens = counted.then_some(&seen);
        let cache =
            Cache { head_start: h, kv_heads: h, row_map: Some(&row_map), appended: Some((&k_app, &v_app)), app_lens };
        // The appended keys' columns last.
        let bias = rand(&[b, h, t, tk + appended], 45, 2.0, DType::BFloat16);
        let bias = biased.then_some(&bias);
        let opts = Attn { keys: KeyMask::Lens(&lens), cache: Some(cache), splits, bias, ..Attn::default() };
        let o = tk::attention(&q, &k, &v, opts).unwrap();
        assert_kernel(&o, "flash_attention");
        if splits.is_some() {
            assert_kernel(&o, "combine_splits");
        }
        assert_tensors_close("cached attention", &o, &tk::attention::graph(&q, &k, &v, opts).unwrap(), 2e-2);
    });
}

// ---- heads ---------------------------------------------------------------------

/// Rotary tables `[rows, t, 1, d / 2]`, realized.
fn rope_tables(rows: usize, t: usize, d: usize, dtype: DType) -> (Tensor, Tensor) {
    let (cos, sin) = Tensor::rope_table(10_000.0, t, d, DType::Float32).unwrap();
    let table = |x: Tensor| {
        let x = x.try_reshape([1, t, 1, d / 2]).unwrap();
        let x = if rows == 1 { x } else { x.try_expand([rows, t, 1, d / 2]).unwrap() };
        let x = x.cast(dtype.clone()).contiguous();
        x.realize().unwrap();
        x
    };
    (table(cos), table(sin))
}

#[test_case(2, 37, [4, 2, 64], true, true, false; "normed, rotated by position")]
#[test_case(2, 20, [8, 2, 128], true, true, true; "d 128, rotated by token")]
#[test_case(3, 9, [4, 4, 64], false, true, false; "rotated only")]
#[test_case(1, 50, [4, 1, 64], true, false, false; "normed only")]
#[test_case(2, 16, [2, 2, 32], false, false, false; "a split")]
fn heads_match_the_graph(b: usize, t: usize, [h, h_kv, d]: [usize; 3], normed: bool, rotated: bool, by_token: bool) {
    untuned(|| {
        let qkv = rand(&[b, t, (h + 2 * h_kv) * d], 30, 2.0, DType::BFloat16);
        let q_w = rand(&[d], 31, 0.5, DType::BFloat16);
        let k_w = rand(&[d], 32, 0.5, DType::BFloat16);
        let tables = rotated.then(|| rope_tables(if by_token { b } else { 1 }, t, d, DType::BFloat16));
        let opts = Qkv {
            heads: h,
            kv_heads: h_kv,
            head_dim: d,
            q_norm: normed.then_some(&q_w),
            k_norm: normed.then_some(&k_w),
            eps: 1e-6,
            rope: tables.as_ref().map(|(c, s)| (c, s)),
        };
        let (q, k, v) = tk::heads(&qkv, opts).unwrap();
        assert_kernel(&q, "heads");
        let (wq, wk, wv) = tk::heads::graph(&qkv, opts).unwrap();
        assert_tensors_close("q", &q, &wq, 2e-2);
        assert_tensors_close("k", &k, &wk, 2e-2);
        assert_tensors_close("v", &v, &wv, 0.0);
    });
}

#[test]
fn heads_under_a_batch_variable() {
    untuned(|| {
        let (cap, live, t, [h, h_kv, d]) = (3, 2, 12, [4, 2, 64]);
        let qkv = rand(&[cap, t, (h + 2 * h_kv) * d], 33, 2.0, DType::BFloat16);
        let w = rand(&[d], 34, 0.5, DType::BFloat16);
        let (cos, sin) = rope_tables(1, t, d, DType::BFloat16);
        let var = batch(cap, live);
        let qkv_b = bound(&qkv, &var);
        let opts = Qkv {
            heads: h,
            kv_heads: h_kv,
            head_dim: d,
            q_norm: Some(&w),
            k_norm: Some(&w),
            eps: 1e-6,
            rope: Some((&cos, &sin)),
        };
        let (q, k, v) = tk::heads(&qkv_b, opts).unwrap();
        let (wq, wk, wv) = tk::heads::graph(&first(&qkv, live), opts).unwrap();
        assert_batched("batched q", &q, &var, Some("heads"), &wq, 2e-2);
        assert_batched("batched k", &k, &var, None, &wk, 2e-2);
        assert_batched("batched v", &v, &var, None, &wv, 0.0);
    });
}

// ---- norms ---------------------------------------------------------------------

#[test_case(true, false, true, 1024, DType::BFloat16; "layer 1024")]
#[test_case(true, false, false, 512, DType::BFloat16; "layer 512 without a bias")]
#[test_case(true, false, false, 768, DType::BFloat16; "layer 768 without a bias")]
#[test_case(true, true, true, 256, DType::BFloat16; "add layer 256")]
#[test_case(false, false, false, 2048, DType::BFloat16; "rms 2048")]
#[test_case(false, true, false, 1024, DType::BFloat16; "add rms 1024")]
#[test_case(false, false, false, 256, DType::Float16; "f16 rms 256")]
fn norms_match_the_graph(layer: bool, residual: bool, bias: bool, d: usize, dtype: DType) {
    untuned(|| {
        let x = rand(&[37, d], 30, 2.0, dtype.clone());
        let r = rand(&[37, d], 31, 1.0, dtype.clone());
        let w = rand(&[d], 32, 1.0, dtype.clone());
        let b = rand(&[d], 33, 0.5, dtype);
        let b = bias.then_some(&b);
        let (sum, y) = match (layer, residual) {
            (true, false) => (None, tk::layer_norm(&x, &w, b, 1e-5).unwrap()),
            (true, true) => tk::add_layer_norm(&x, &r, &w, b, 1e-5).map(|(s, y)| (Some(s), y)).unwrap(),
            (false, false) => (None, tk::rms_norm(&x, &w, 1e-6).unwrap()),
            (false, true) => tk::add_rms_norm(&x, &r, &w, 1e-6).map(|(s, y)| (Some(s), y)).unwrap(),
        };
        let kind = if layer { crate::kernels::rows::Norm::Layer } else { crate::kernels::rows::Norm::Rms };
        let eps = if layer { 1e-5 } else { 1e-6 };
        let (want_sum, want) = tk::norm::graph(kind, &x, residual.then_some(&r), &w, b, eps).unwrap();
        assert_kernel(&y, if layer { "layer_norm" } else { "rms_norm" });
        assert_tensors_close("norm", &y, &want, 2e-2);
        if let (Some(sum), Some(want_sum)) = (sum, want_sum) {
            assert_tensors_close("sum", &sum, &want_sum, 0.0);
        }
    });
}

#[test]
fn norm_under_a_batch_variable() {
    untuned(|| {
        let (cap, live, d) = (4, 3, 512);
        let x = rand(&[cap, 37, d], 40, 2.0, DType::BFloat16);
        let r = rand(&[cap, 37, d], 41, 1.0, DType::BFloat16);
        let w = rand(&[d], 42, 1.0, DType::BFloat16);
        let b = rand(&[d], 43, 0.5, DType::BFloat16);
        let var = batch(cap, live);
        let [xb, rb] = [&x, &r].map(|t| bound(t, &var));
        let (sum, y) = tk::add_layer_norm(&xb, &rb, &w, Some(&b), 1e-5).unwrap();
        let [xs, rs] = [&x, &r].map(|t| first(t, live));
        let (want_sum, want) =
            tk::norm::graph(crate::kernels::rows::Norm::Layer, &xs, Some(&rs), &w, Some(&b), 1e-5).unwrap();
        assert_batched("batched norm", &y, &var, Some("layer_norm"), &want, 2e-2);
        assert_batched("batched sum", &sum, &var, None, &want_sum.unwrap(), 0.0);
    });
}

/// The residual is a realized buffer that a graph kernel (a norm the op
/// layer leaves on the graph) also reads; the GEMM consumes that kernel's
/// output.
#[test]
fn residual_shared_with_a_graph_norm() {
    untuned(|| {
        let (m, d) = (1536, 384);
        let x = rand(&[1, m, d], 20, 1.0, DType::Float16);
        let g = rand(&[d], 21, 1.0, DType::Float16);
        let w = rand(&[d, d], 22, 0.2, DType::Float16);
        let ln = tk::layer_norm(&x, &g, None, 1e-5).unwrap();
        let opts = Linear { residual: Some(&x), ..Linear::default() };
        let y = tk::linear(&ln, &w, opts).unwrap();
        assert_kernel(&y, "gemm");
        assert_tensors_close("residual over graph norm", &y, &linear_reference(&ln, &w, opts), 3e-2);
    });
}

// ---- conv2d --------------------------------------------------------------------

/// The graph fallback computed from f32 copies of the operands.
fn conv_reference(x: &Tensor, w: &Tensor, opts: Conv) -> Tensor {
    let f32 = |t: &Tensor| t.cast(DType::Float32);
    let (bias, residual) = (opts.bias.map(f32), opts.residual.map(f32));
    let out = opts.out_dtype.unwrap_or(x.dtype());
    let opts = Conv { bias: bias.as_ref(), residual: residual.as_ref(), out_dtype: Some(out), ..opts };
    tk::conv::graph(&f32(x), &f32(w), opts).unwrap()
}

fn conv_opts<'a>(k: usize, s: usize, bias: &'a Tensor, residual: Option<&'a Tensor>) -> Conv<'a> {
    Conv { stride: [s, s], pad: [k / 2, k / 2], bias: Some(bias), act: Act::Silu, residual, ..Conv::default() }
}

/// The kernel, the 1×1 route through `linear` and the fallbacks all match
/// the graph's convolution; `kernel` names the graph kernel that must run.
#[test_case([2, 13, 11, 64], 96, 3, 1, 1, true, Some("conv"); "3x3 residual, two images")]
#[test_case([1, 32, 32, 32], 48, 3, 2, 1, false, Some("conv"); "stride 2 on 48 wide")]
#[test_case([1, 9, 9, 64], 64, 1, 1, 1, true, Some("gemm"); "pointwise is a linear")]
#[test_case([1, 16, 16, 64], 64, 3, 1, 64, false, None; "depthwise keeps the graph")]
#[test_case([1, 32, 32, 8], 64, 3, 1, 1, false, Some("conv"); "eight channels pad to a run")]
#[test_case([2, 34, 30, 3], 96, 3, 2, 1, true, Some("conv"); "a stem's three channels pad to a run")]
fn conv2d_matches_the_graph(
    x: [usize; 4],
    cout: usize,
    k: usize,
    s: usize,
    groups: usize,
    residual: bool,
    kernel: Option<&str>,
) {
    untuned(|| {
        let dtype = DType::Float16;
        let xt = rand(&x, 21, 1.0, dtype.clone());
        let w = rand(&[cout, k, k, x[3] / groups], 22, 1.0 / ((k * k * x[3] / groups) as f32).sqrt(), dtype.clone());
        let b = rand(&[cout], 23, 1.0, dtype.clone());
        let out = (x[1] + 2 * (k / 2) - k) / s + 1;
        let r = rand(&[x[0], out, (x[2] + 2 * (k / 2) - k) / s + 1, cout], 24, 2.0, dtype);
        let opts = Conv { groups, ..conv_opts(k, s, &b, residual.then_some(&r)) };
        let y = tk::conv2d(&xt, &w, opts.clone()).unwrap();
        if let Some(name) = kernel {
            assert_kernel(&y, name);
        }
        assert_tensors_close("conv2d", &y, &conv_reference(&xt, &w, opts), 4e-3);
    });
}

// ---- channel windows -------------------------------------------------------

/// Channels `from..to` of `t`.
fn channels(t: &Tensor, from: usize, to: usize) -> Tensor {
    let rank = t.shape().unwrap().len();
    t.try_shrink((0..rank).map(|d| (d + 1 == rank).then_some((from as isize, to as isize)))).unwrap()
}

/// A C2f block over `x [n, h, w, k]` with `c` hidden channels: `cv1` (1×1,
/// `2c`), a bottleneck on its second half (3×3, 3×3 plus that half), one
/// more 3×3, the four parts concatenated and a 1×1 over them. Windowed, the
/// parts live in one buffer: each op reads its input (and residual) in place
/// and stores into its own channels. Returns the concatenation and the output.
fn c2f(x: &Tensor, ws: &[Tensor; 5], c: usize, windowed: bool) -> [Tensor; 2] {
    let conv = |x: &Tensor, w: &Tensor, opts: Conv| tk::conv2d(x, w, opts).unwrap();
    let k3 = || Conv { pad: [1, 1], act: Act::Silu, ..Conv::default() };
    let k1 = || Conv { act: Act::Silu, ..Conv::default() };
    let shape = x.shape().unwrap();
    if windowed {
        let lead = shape[..3].iter().cloned();
        let cat = tk::buffer(&lead.chain([SInt::Const(4 * c)]).collect::<Vec<_>>(), x.dtype()).unwrap();
        let cat = conv(x, &ws[0], Conv { into: Some((&cat, 0)), ..k1() });
        let half = channels(&cat, c, 2 * c);
        let mid = conv(&half, &ws[1], k3());
        let cat = conv(&mid, &ws[2], Conv { residual: Some(&half), into: Some((&cat, 2 * c)), ..k3() });
        let cat = conv(&channels(&cat, 2 * c, 3 * c), &ws[3], Conv { into: Some((&cat, 3 * c)), ..k3() });
        let y = conv(&cat, &ws[4], k1());
        [cat, y]
    } else {
        let parts = conv(x, &ws[0], k1()).chunk(2, -1).unwrap();
        let mid = conv(&parts[1], &ws[1], k3());
        let m0 = conv(&mid, &ws[2], Conv { residual: Some(&parts[1]), ..k3() });
        let m1 = conv(&m0, &ws[3], k3());
        let cat = Tensor::cat(&[&parts[0], &parts[1], &m0, &m1], -1).unwrap();
        let y = conv(&cat, &ws[4], k1());
        [cat, y]
    }
}

/// The arguments of `t`'s kernel calls that are views, not buffers: what
/// the schedule copies into a buffer of its own before the call.
fn views_bound(t: &Tensor) -> usize {
    fn buffer(u: &svod_ir::UOp) -> bool {
        match u.op() {
            Op::After(..) | Op::Buffer(..) => true,
            Op::Reshape(ops::Reshape { src, .. }) => buffer(src),
            _ => false,
        }
    }
    let calls = t.uop().toposort();
    let args = calls.iter().filter_map(|u| match u.op() {
        Op::Call(ops::Call { args, .. }) => Some(args.iter()),
        _ => None,
    });
    args.flatten().filter(|a| !buffer(a)).count()
}

fn c2f_weights(k: usize, c: usize, dtype: &DType) -> [Tensor; 5] {
    let w = |shape: &[usize], seed| {
        rand(shape, seed, 1.0 / ((shape[1..].iter().product::<usize>()) as f32).sqrt(), dtype.clone())
    };
    [
        w(&[2 * c, 1, 1, k], 41),
        w(&[c, 3, 3, c], 42),
        w(&[c, 3, 3, c], 43),
        w(&[c, 3, 3, c], 44),
        w(&[2 * k, 1, 1, 4 * c], 45),
    ]
}

/// A C2f block's parts stored into one buffer and read from it in place
/// compute what the graph's chunk and concatenation do; with channel counts
/// a vector run divides, no copy feeds any kernel. Off the run (`c = 12`
/// of f16) the ops fall back to copies and stores, with the same values.
#[test_case(&[1, 12, 10], 32, 16, true; "aligned, one image")]
#[test_case(&[2, 9, 7], 48, 32, true; "aligned, two images")]
#[test_case(&[1, 8, 8], 32, 12, false; "off the run")]
fn a_c2f_block_stores_its_parts_in_place(lead: &[usize], k: usize, c: usize, aligned: bool) {
    crate::tune::scoped(false, || c2f_in_place(lead, k, c, aligned));
}

fn c2f_in_place(lead: &[usize], k: usize, c: usize, aligned: bool) {
    let dtype = DType::Float16;
    let x = rand(&[lead, &[k]].concat(), 40, 1.0, dtype.clone());
    let ws = c2f_weights(k, c, &dtype);
    let [cat, y] = c2f(&x, &ws, c, true);
    let [want_cat, want_y] = c2f(&x, &ws, c, false);
    // Before anything realizes them, while the calls are in the graphs.
    if aligned && super::device_planner().is_some() {
        assert!(views_bound(&want_y) > 0, "the graph's chunk and concatenation copy");
        assert_eq!(views_bound(&y), 0, "a copy feeds a kernel");
    }
    assert_tensors_close("c2f cat", &cat, &want_cat, 1e-2);
    assert_tensors_close("c2f", &y, &want_y, 1e-2);
}

/// An f32 output keeps the accumulator unrounded, with an f32 residual.
#[test]
fn conv2d_with_an_f32_output() {
    untuned(|| {
        let x = rand(&[1, 20, 20, 96], 25, 1.0, DType::Float16);
        let w = rand(&[64, 3, 3, 96], 26, 0.1, DType::Float16);
        let b = rand(&[64], 27, 1.0, DType::Float16);
        let r = rand(&[1, 20, 20, 64], 28, 1.0, DType::Float32);
        let opts = Conv { out_dtype: Some(DType::Float32), ..conv_opts(3, 1, &b, Some(&r)) };
        let y = tk::conv2d(&x, &w, opts.clone()).unwrap();
        assert_eq!(y.dtype(), DType::Float32);
        assert_kernel(&y, "conv");
        assert_tensors_close("f32 conv2d", &y, &conv_reference(&x, &w, opts), 1e-4);
    });
}

/// A bound batch below capacity: the live images only, the output's dim 0
/// the variable, the same plan rebound to one image.
#[test]
fn conv2d_under_a_batch_variable() {
    untuned(|| {
        let (cap, live) = (4, 3);
        let x = rand(&[cap, 32, 32, 32], 29, 1.0, DType::Float16);
        let r = rand(&[cap, 16, 16, 64], 30, 1.0, DType::Float16);
        let w = rand(&[64, 3, 3, 32], 31, 0.2, DType::Float16);
        let b = rand(&[64], 32, 1.0, DType::Float16);
        let var = batch(cap, live);
        let [xb, rb] = [&x, &r].map(|t| bound(t, &var));
        let y = tk::conv2d(&xb, &w, conv_opts(3, 2, &b, Some(&rb))).unwrap();
        let [xs, rs] = [&x, &r].map(|t| first(t, live));
        let want = conv_reference(&xs, &w, conv_opts(3, 2, &b, Some(&rs)));
        assert_batched("batched conv2d", &y, &var, Some("conv"), &want, 4e-3);
        let [xs, rs] = [&x, &r].map(|t| first(t, 1));
        let want = values(&conv_reference(&xs, &w, conv_opts(3, 2, &b, Some(&rs))));
        assert_values_close("rebound conv2d", &rebound(&y, 1, 16 * 16 * 64), &want, 4e-3);
    });
}

/// A batch pinned to one value launches the static kernels, the outputs'
/// dim 0 still the variable the graph around them carries.
#[test]
fn ops_under_a_pinned_batch() {
    untuned(|| {
        let n = 2;
        let var = Variable::new("b", n as i64, n as i64).bind(n as i64).unwrap();
        let x = rand(&[n, 32, 32, 32], 33, 1.0, DType::Float16);
        let w = rand(&[64, 3, 3, 32], 34, 0.2, DType::Float16);
        let b = rand(&[64], 35, 1.0, DType::Float16);
        let y = tk::conv2d(&bound(&x, &var), &w, conv_opts(3, 1, &b, None)).unwrap();
        let want = conv_reference(&x, &w, conv_opts(3, 1, &b, None));
        assert_batched("pinned conv2d", &y, &var, Some("conv"), &want, 4e-3);

        let (x, w) = (rand(&[n, 37, 64], 36, 1.0, DType::BFloat16), rand(&[64, 64], 37, 0.5, DType::BFloat16));
        let y = tk::linear(&bound(&x, &var), &w, Linear::default()).unwrap();
        assert_batched("pinned linear", &y, &var, Some("gemm"), &linear_reference(&x, &w, Linear::default()), 2e-2);

        let (x, w) = (rand(&[n, 37, 512], 38, 2.0, DType::BFloat16), rand(&[512], 39, 1.0, DType::BFloat16));
        let (_, y) = tk::add_layer_norm(&bound(&x, &var), &bound(&x, &var), &w, None, 1e-5).unwrap();
        let (_, want) = tk::norm::graph(crate::kernels::rows::Norm::Layer, &x, Some(&x), &w, None, 1e-5).unwrap();
        assert_batched("pinned norm", &y, &var, Some("layer_norm"), &want, 2e-2);
    });
}

/// Shapes the graph op would reject are errors, not fallbacks.
#[test]
fn conv2d_rejects_mismatched_operands() {
    let x = Tensor::empty(&[1, 8, 8, 32], DType::Float16);
    let w = Tensor::empty(&[16, 3, 3, 24], DType::Float16);
    assert!(matches!(tk::conv2d(&x, &w, Conv::default()), Err(tk::Error::Shape { operand: "w", .. })));
    let w = Tensor::empty(&[16, 3, 3, 32], DType::Float16);
    let b = Tensor::empty(&[8], DType::Float16);
    let opts = Conv { bias: Some(&b), ..Conv::default() };
    assert!(matches!(tk::conv2d(&x, &w, opts), Err(tk::Error::Shape { operand: "bias", .. })));
}

/// Key lengths name one key count per batch row: a tensor of another length
/// is an error (the kernel would read past it where the graph broadcasts).
#[test_case(&[1]; "one length for two rows")]
#[test_case(&[3]; "three lengths for two rows")]
#[test_case(&[2, 1]; "a matrix")]
fn attention_rejects_key_lengths_off_the_batch(lens: &[usize]) {
    let q = Tensor::empty(&[2, 16, 4, 64], DType::BFloat16);
    let kv = Tensor::empty(&[2, 32, 4, 64], DType::BFloat16);
    let lens = Tensor::empty(lens, DType::Int32);
    let opts = Attn { keys: KeyMask::Lens(&lens), ..Attn::default() };
    assert!(matches!(tk::attention(&q, &kv, &kv, opts), Err(tk::Error::Shape { operand: "key lens", .. })));
}

/// A batch row no key reaches, by a zero key length or a mask hiding every
/// key, comes out of the kernel as the graph writes it: zeros, not NaN.
#[test_case(true; "a zero key length")]
#[test_case(false; "every key masked")]
fn attention_to_no_key_is_zeros(lens: bool) {
    untuned(|| {
        let (b, t, tk, h, d) = (2, 64, 96, 4, 64);
        let q = rand(&[b, t, h, d], 30, 1.0, DType::BFloat16);
        let k = rand(&[b, tk, h, d], 31, 1.0, DType::BFloat16);
        let v = rand(&[b, tk, h, d], 32, 1.0, DType::BFloat16);
        let len = Tensor::from_slice([tk as i32, 0]);
        let visible: Vec<bool> = (0..b * tk).map(|x| x < tk).collect();
        let mask = Tensor::from_slice(&visible).try_reshape([b, tk]).unwrap();
        let keys = if lens { KeyMask::Lens(&len) } else { KeyMask::Bool(&mask) };
        let opts = Attn { keys, ..Attn::default() };
        let o = tk::attention(&q, &k, &v, opts).unwrap();
        assert_kernel(&o, "flash_attention");
        let got = values(&o);
        assert!(got.iter().all(|x| x.is_finite()), "no NaN");
        assert!(got[got.len() / 2..].iter().all(|x| *x == 0.0), "the unreached batch is zeros");
        assert_tensors_close("attention to no key", &o, &tk::attention::graph(&q, &k, &v, opts).unwrap(), 2e-2);
    });
}

/// `tk::ops::attention::graph` handles symbolic sequence lengths across bool
/// key masks, `KeyMask::Lens`, `seg_start`, `window`, `causal`, and `chunk`.
#[test]
fn attention_graph_supports_symbolic_sequence_length() {
    let (b_cap, b_live, l_cap, l_live, h, d) = (3usize, 2usize, 8usize, 5usize, 2usize, 8usize);
    let q_buf = rand(&[b_cap, l_cap, h, d], 51, 1.0, DType::Float32);
    let k_buf = rand(&[b_cap, l_cap, h, d], 52, 1.0, DType::Float32);
    let v_buf = rand(&[b_cap, l_cap, h, d], 53, 1.0, DType::Float32);
    let mask_buf = Tensor::from_slice(
        (0..b_cap * l_cap).map(|i| (i % l_cap) + 1 < l_live || (i / l_cap) == 0).collect::<Vec<_>>(),
    )
    .try_reshape([b_cap, l_cap])
    .unwrap();
    let lens_buf = Tensor::from_slice([l_live as i32, (l_live - 1) as i32, l_live as i32]);
    let seg_buf =
        Tensor::from_slice((0..b_cap * l_cap).map(|i| if i % l_cap < 2 { 0i32 } else { 2 }).collect::<Vec<_>>())
            .try_reshape([b_cap, l_cap])
            .unwrap();

    let b_var = Variable::new("b", 1, b_cap as i64).bind(b_cap as i64).unwrap();
    let l_var = Variable::new("l", 1, l_cap as i64).bind(l_cap as i64).unwrap();
    let shrink4 = |t: &Tensor| {
        t.try_shrink([Some((SInt::Const(0), b_var.as_sint())), Some((SInt::Const(0), l_var.as_sint())), None, None])
            .unwrap()
    };
    let shrink2 = |t: &Tensor| {
        t.try_shrink([Some((SInt::Const(0), b_var.as_sint())), Some((SInt::Const(0), l_var.as_sint()))]).unwrap()
    };
    let q = shrink4(&q_buf);
    let k = shrink4(&k_buf);
    let v = shrink4(&v_buf);
    let mask = shrink2(&mask_buf);
    let lens = lens_buf.try_shrink([Some((SInt::Const(0), b_var.as_sint()))]).unwrap();
    let seg = shrink2(&seg_buf);

    let slice4 =
        |t: &Tensor| t.try_shrink([Some((0, b_live as isize)), Some((0, l_live as isize)), None, None]).unwrap();
    let slice2 = |t: &Tensor| t.try_shrink([Some((0, b_live as isize)), Some((0, l_live as isize))]).unwrap();
    let q_ref = slice4(&q_buf).contiguous();
    let k_ref = slice4(&k_buf).contiguous();
    let v_ref = slice4(&v_buf).contiguous();
    let mask_ref = slice2(&mask_buf).contiguous();
    let lens_ref = lens_buf.try_shrink([Some((0, b_live as isize))]).unwrap().contiguous();
    let seg_ref = slice2(&seg_buf).contiguous();

    let cases = [
        (
            "bool+window",
            Attn { keys: KeyMask::Bool(&mask), window: Some((2, 2)), ..Attn::default() },
            Attn { keys: KeyMask::Bool(&mask_ref), window: Some((2, 2)), ..Attn::default() },
        ),
        (
            "lens+causal",
            Attn { keys: KeyMask::Lens(&lens), causal: true, ..Attn::default() },
            Attn { keys: KeyMask::Lens(&lens_ref), causal: true, ..Attn::default() },
        ),
        (
            "seg+chunk",
            Attn {
                seg_start: Some(&seg),
                chunk: Some(crate::ops::Chunk { size: 2, left: Some(1), right: 0 }),
                ..Attn::default()
            },
            Attn {
                seg_start: Some(&seg_ref),
                chunk: Some(crate::ops::Chunk { size: 2, left: Some(1), right: 0 }),
                ..Attn::default()
            },
        ),
    ];

    for (name, sym_opts, ref_opts) in cases {
        let out = tk::attention::graph(&q, &k, &v, sym_opts).unwrap();
        let shape = svod_tensor::jit::OutputShape::capture(&out, &[&b_var, &l_var]).unwrap();
        let mut plan = out.prepare().unwrap();
        plan.execute_with_vars(&[("b", b_live as i64), ("l", l_live as i64)]).unwrap();
        let layout = shape.layout(&[b_live as i64, l_live as i64]).unwrap();
        let got = svod_tensor::jit::to_vec_layout::<f32>(plan.output_buffer_at(0).unwrap(), &layout).unwrap();

        let want = tk::attention::graph(&q_ref, &k_ref, &v_ref, ref_opts).unwrap();
        want.realize().unwrap();
        let want = want.as_vec::<f32>().unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "{name}: max abs diff {worst}");
    }
}

/// On a GPU target, `linear` (with RoPE, GeGLU, residual), `layer_norm`,
/// `heads`, and `attention_packed` all launch tk kernels under a symbolic
/// sequence-length variable (both with `batch_var` and static `B > 1`) and
/// match the concrete graph reference on the live `[b_live, l_live, ...]` slice.
#[test]
fn ops_under_a_sequence_length_variable() {
    untuned(|| {
        let (b_cap, b_live, l_cap, l_live, h, hd) = (4usize, 3usize, 64usize, 20usize, 4usize, 64usize);
        let d = h * hd;
        let x_buf = rand(&[b_cap, l_cap, d], 60, 1.0, DType::BFloat16);
        let w_qkv = rand(&[3 * d, d], 61, 0.2, DType::BFloat16);
        let w_out = rand(&[d, d], 62, 0.2, DType::BFloat16);
        let ln_w = rand(&[d], 63, 1.0, DType::BFloat16);
        let mask_buf = Tensor::from_slice(
            (0..b_cap * l_cap).map(|i| (i % l_cap) + 1 < l_live || (i / l_cap) == 0).collect::<Vec<_>>(),
        )
        .try_reshape([b_cap, l_cap])
        .unwrap();

        let b_var = Variable::new("b", 1, b_cap as i64).bind(b_cap as i64).unwrap();
        let l_var = Variable::new("l", 1, l_cap as i64).bind(l_cap as i64).unwrap();
        let x = x_buf
            .try_shrink([Some((SInt::Const(0), b_var.as_sint())), Some((SInt::Const(0), l_var.as_sint())), None])
            .unwrap();
        let mask = mask_buf
            .try_shrink([Some((SInt::Const(0), b_var.as_sint())), Some((SInt::Const(0), l_var.as_sint()))])
            .unwrap();
        let (cos, sin) = Tensor::rope_table_dynamic(10_000.0, &l_var.as_sint(), hd, DType::BFloat16).unwrap();
        let cos = cos.try_reshape([SInt::Const(1), l_var.as_sint(), SInt::Const(1), SInt::Const(hd / 2)]).unwrap();
        let sin = sin.try_reshape([SInt::Const(1), l_var.as_sint(), SInt::Const(1), SInt::Const(hd / 2)]).unwrap();

        let normed = tk::layer_norm(&x, &ln_w, None, 1e-5).unwrap();
        assert_kernel(&normed, "layer_norm");
        let qkv = tk::linear(
            &normed,
            &w_qkv,
            Linear {
                rope: Some(Rotary { cos: &cos, sin: &sin, heads: 2 * h, head_dim: hd, norm: None }),
                ..Default::default()
            },
        )
        .unwrap();
        assert_kernel(&qkv, "gemm");
        let attn = tk::attention_packed(
            &qkv,
            h,
            h,
            Attn { keys: KeyMask::Bool(&mask), window: Some((8, 8)), ..Attn::default() },
        )
        .unwrap();
        assert_kernel(&attn, "flash_attention_packed");
        let out = tk::linear(
            &attn.try_reshape([b_var.as_sint(), l_var.as_sint(), SInt::Const(d)]).unwrap(),
            &w_out,
            Linear { residual: Some(&x), ..Default::default() },
        )
        .unwrap();
        assert_kernel(&out, "gemm");

        let out_f32 = out.cast(DType::Float32);
        let out_shape = svod_tensor::jit::OutputShape::capture(&out_f32, &[&b_var, &l_var]).unwrap();
        let mut plan = out_f32.prepare().unwrap();
        plan.execute_with_vars(&[("b", b_live as i64), ("l", l_live as i64)]).unwrap();
        let layout = out_shape.layout(&[b_live as i64, l_live as i64]).unwrap();
        let got: Vec<f64> = svod_tensor::jit::to_vec_layout::<f32>(plan.output_buffer_at(0).unwrap(), &layout)
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();

        // Concrete eager reference sliced to [b_live, l_live].
        let x_ref =
            x_buf.try_shrink([Some((0, b_live as isize)), Some((0, l_live as isize)), None]).unwrap().contiguous();
        let m_ref = mask_buf.try_shrink([Some((0, b_live as isize)), Some((0, l_live as isize))]).unwrap().contiguous();
        let (cos_r, sin_r) = Tensor::rope_table(10_000.0, l_live, hd, DType::BFloat16).unwrap();
        let cos_r = cos_r.try_reshape([1, l_live, 1, hd / 2]).unwrap();
        let sin_r = sin_r.try_reshape([1, l_live, 1, hd / 2]).unwrap();
        let (_, normed_r) =
            tk::norm::graph(crate::kernels::rows::Norm::Layer, &x_ref, None, &ln_w, None, 1e-5).unwrap();
        let qkv_r = tk::linear::graph(
            &normed_r,
            &w_qkv,
            Linear {
                rope: Some(Rotary { cos: &cos_r, sin: &sin_r, heads: 2 * h, head_dim: hd, norm: None }),
                ..Default::default()
            },
        )
        .unwrap();
        let parts = qkv_r.split(&[d, d, d], -1).unwrap();
        let reshape4 = |t: &Tensor| t.try_reshape([b_live, l_live, h, hd]).unwrap();
        let attn_r = tk::attention::graph(
            &reshape4(&parts[0]),
            &reshape4(&parts[1]),
            &reshape4(&parts[2]),
            Attn { keys: KeyMask::Bool(&m_ref), window: Some((8, 8)), ..Attn::default() },
        )
        .unwrap();
        let want_t = tk::linear::graph(
            &attn_r.try_reshape([b_live, l_live, d]).unwrap(),
            &w_out,
            Linear { residual: Some(&x_ref), ..Default::default() },
        )
        .unwrap();
        let want = values(&want_t);
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 5e-2, "sequence-length tk chain max abs diff {worst}");
    });
}
