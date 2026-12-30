//! Activation function conformance suite checked against the CPU reference.

use svod_tensor::Tensor;

use crate::capabilities::Requirements;
use crate::runner::ConformanceCase;
use crate::suites::{check_against_cpu, primary_float, tensor_float};

struct ActivationSpec {
    name: &'static str,
    shape: &'static [usize],
    seed: u64,
    lo: f32,
    hi: f32,
    op: fn(&Tensor) -> svod_tensor::error::Result<Tensor>,
}

pub fn cases() -> Vec<ConformanceCase> {
    const TABLE: &[ActivationSpec] = &[
        ActivationSpec { name: "activations::relu", shape: &[4, 16], seed: 201, lo: -3.0, hi: 3.0, op: Tensor::relu },
        ActivationSpec { name: "activations::silu", shape: &[4, 16], seed: 202, lo: -3.0, hi: 3.0, op: Tensor::silu },
        ActivationSpec { name: "activations::gelu", shape: &[4, 16], seed: 203, lo: -3.0, hi: 3.0, op: Tensor::gelu },
        ActivationSpec {
            name: "activations::sigmoid",
            shape: &[4, 16],
            seed: 204,
            lo: -4.0,
            hi: 4.0,
            op: Tensor::sigmoid,
        },
        ActivationSpec { name: "activations::tanh", shape: &[4, 16], seed: 205, lo: -3.0, hi: 3.0, op: Tensor::tanh },
        ActivationSpec {
            name: "activations::softmax_last_axis",
            shape: &[2, 4, 8],
            seed: 206,
            lo: -4.0,
            hi: 4.0,
            op: |t| t.softmax(-1isize),
        },
        ActivationSpec {
            name: "activations::softmax_axis_1",
            shape: &[2, 4, 8],
            seed: 207,
            lo: -4.0,
            hi: 4.0,
            op: |t| t.softmax(1isize),
        },
        ActivationSpec {
            name: "activations::log_softmax",
            shape: &[4, 8],
            seed: 208,
            lo: -4.0,
            hi: 4.0,
            op: |t| t.log_softmax(-1isize),
        },
    ];

    TABLE
        .iter()
        .map(|spec| {
            let name = spec.name;
            let shape = spec.shape;
            let seed = spec.seed;
            let lo = spec.lo;
            let hi = spec.hi;
            let op = spec.op;
            ConformanceCase::new(name, Requirements::any_float(), move |caps| {
                let dtype = primary_float(caps)?;
                check_against_cpu(caps, &dtype, name, || {
                    op(&tensor_float(&dtype, shape, seed, lo, hi)?).map_err(|e| e.to_string())
                })
            })
        })
        .collect()
}
