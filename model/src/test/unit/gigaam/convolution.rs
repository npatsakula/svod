//! The encoder's convolution — the sum of a kernel's taps — against one written out as
//! PyTorch defines `Conv2d`: over channels-last frames, zero-padded `[before, after]`
//! along each axis, at a stride. Every convolution of the two checkpoints' encoders,
//! then shapes, kernels, strides and paddings at random.

use proptest::prelude::*;
use svod_dtype::{DType, DeviceSpec};
use svod_tensor::Tensor;
use test_case::test_case;

use crate::gigaam::zapformer::Conv;

/// `[B, H, W, channels]`, or a kernel's `[out, in, rows, cols]`.
type Shape = [usize; 4];

/// `[before, after]` along each of the two convolved axes.
type Padding = [[usize; 2]; 2];

/// A convolution as PyTorch's `Conv2d` defines it over channels-last `x [B, H, W, Cin]`:
/// the cross-correlation of `x`, zero-padded by `padding` along `H` and `W`, with
/// `weight [Cout, Cin / groups, kh, kw]` at `stride`, and `bias [Cout]` added — the
/// output channels of one group each reading the same group of input channels. Its
/// output `[B, OH, OW, Cout]`, and the output's shape.
fn pytorch(
    x: &[f32],
    [b, h, w, cin]: Shape,
    weight: &[f32],
    [cout, cin_g, kh, kw]: Shape,
    bias: &[f32],
    stride: usize,
    padding: Padding,
) -> (Vec<f32>, Shape) {
    let extent = |len: usize, kernel: usize, [before, after]: [usize; 2]| (len + before + after - kernel) / stride + 1;
    let (oh, ow) = (extent(h, kh, padding[0]), extent(w, kw, padding[1]));
    // The output channels of one group, which read one group of input channels.
    let per_group = cout * cin_g / cin;
    let mut y = vec![0f32; b * oh * ow * cout];
    for batch in 0..b {
        for out in 0..cout {
            for row in 0..oh {
                for col in 0..ow {
                    let mut sum = 0f32;
                    for tap in 0..cin_g {
                        let channel = out / per_group * cin_g + tap;
                        for kr in 0..kh {
                            for kc in 0..kw {
                                // The input frame this tap reads, off the padding.
                                let at_row = (row * stride + kr) as isize - padding[0][0] as isize;
                                let at_col = (col * stride + kc) as isize - padding[1][0] as isize;
                                if (0..h as isize).contains(&at_row) && (0..w as isize).contains(&at_col) {
                                    let x_at = ((batch * h + at_row as usize) * w + at_col as usize) * cin + channel;
                                    let w_at = ((out * cin_g + tap) * kh + kr) * kw + kc;
                                    sum += x[x_at] * weight[w_at];
                                }
                            }
                        }
                    }
                    y[((batch * oh + row) * ow + col) * cout + out] = sum + bias[out];
                }
            }
        }
    }
    (y, [b, oh, ow, cout])
}

/// A small reproducible sequence in `[-1, 1)`: a multiplier LCG.
fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Svod's convolution: `Conv::forward` over the padded frames in `dtype`, against PyTorch's
/// over the same weights read as `[Cout, Cin, kh, kw]`.
fn check(case: &Case, dtype: DType, tolerance: f32) {
    let [cout, cin_g, _, cols] = case.kernel;
    let weights = noise(case.kernel.iter().product(), 7);
    let bias = noise(cout, 11);
    let x = noise(case.input.iter().product(), 5);
    // A depthwise kernel over `H` alone is stored `[Cout, 1, kh]`: the same numbers as
    // `[Cout, 1, kh, 1]`.
    let stored: Vec<usize> = if cin_g == 1 && cols == 1 { vec![cout, 1, case.kernel[2]] } else { case.kernel.to_vec() };
    let conv = Conv {
        weight: Tensor::from_slice(&weights)
            .try_reshape(stored.iter().map(|&d| d as isize))
            .expect("the kernel")
            .cast(dtype.clone()),
        bias: Tensor::from_slice(&bias).cast(dtype.clone()),
    };
    let padding = case.padding.map(|[before, after]| (before as isize, after as isize));
    let frames =
        Tensor::from_slice(&x).try_reshape(case.input.map(|d| d as isize)).expect("the frames").cast(dtype.clone());
    let padded = frames.try_pad(&[(0, 0), padding[0], padding[1], (0, 0)]).expect("the padded frames");
    let got = conv.forward(&padded, case.stride).expect("the convolution");
    let got_shape: Shape = got.dims().expect("dims").try_into().expect("[B, H, W, Cout]");
    let got = got.cast(DType::Float32).to_vec::<f32>().expect("read");
    let (want, want_shape) = pytorch(&x, case.input, &weights, case.kernel, &bias, case.stride, case.padding);

    assert_eq!(got_shape, want_shape, "{case:?}: the output's shape");
    assert_eq!(got.len(), want.len(), "{case:?}: the output's length");
    let worst =
        got.iter().zip(&want).map(|(got, want)| ((got - want).abs(), *got, *want)).max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((difference, got, want)) = worst
        && difference > tolerance * (1.0 + want.abs())
    {
        panic!("{case:?} in {dtype:?}: {got} against PyTorch's {want}, |Δ| {difference:e} over {tolerance:e} of it");
    }
}

/// One convolution: what it convolves, and how.
#[derive(Clone, Copy, Debug)]
struct Case {
    /// `[B, H, W, Cin]`.
    input: Shape,
    /// `[Cout, Cin, kh, kw]`.
    kernel: Shape,
    stride: usize,
    padding: Padding,
}

/// Every convolution of the v4 and the Multilingual encoders: the stem over one input
/// channel under causal padding, the two stride-two ones over even and odd frame counts,
/// the block's depthwise (three when causal, seven otherwise) and the conv module's over
/// time alone.
#[test_case(Case { input: [2, 11, 9, 1], kernel: [16, 1, 3, 3], stride: 1, padding: [[2, 0], [1, 1]] }; "the stem, causal")]
#[test_case(Case { input: [2, 11, 9, 16], kernel: [32, 16, 3, 3], stride: 2, padding: [[1, 1], [0, 0]] }; "the second convolution, odd frames")]
#[test_case(Case { input: [2, 12, 10, 64], kernel: [128, 64, 3, 3], stride: 2, padding: [[1, 1], [0, 0]] }; "the third convolution, even frames")]
#[test_case(Case { input: [2, 11, 9, 8], kernel: [8, 1, 3, 3], stride: 1, padding: [[2, 0], [1, 1]] }; "the block's depthwise, causal")]
#[test_case(Case { input: [2, 12, 8, 8], kernel: [8, 1, 7, 7], stride: 1, padding: [[3, 3], [3, 3]] }; "a depthwise of seven, symmetric")]
#[test_case(Case { input: [2, 11, 1, 8], kernel: [8, 1, 5, 1], stride: 1, padding: [[2, 2], [0, 0]] }; "the conv module's, over time alone")]
fn the_convolution_is_pytorchs(case: Case) {
    check(&case, DType::Float32, 1e-4);
}

proptest::proptest! {
    // Every case compiles its own CPU kernels: 64 of them cover the space in seconds.
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Any convolution of the encoder's kinds — over one or several input channels,
    /// depthwise or full — is PyTorch's, whatever its shape, kernel, stride and padding.
    #[test]
    fn every_convolution_is_pytorchs(
        b in 1usize..=2,
        (kernel, (h, w)) in (1usize..=3, 1usize..=3).prop_flat_map(|kernel| (Just(kernel), (kernel.0..=12, kernel.1..=10))),
        depthwise: bool,
        cin in prop_oneof![Just(1usize), Just(2), Just(3), Just(8)],
        cout in 1usize..=9,
        stride in 1usize..=3,
        pad_rows in proptest::collection::vec(0usize..=2, 2),
        pad_cols in proptest::collection::vec(0usize..=1, 2),
    ) {
        // A depthwise kernel has as many output channels as the input has, each reading one.
        let (cin, cin_g) = if depthwise { (cout, 1) } else { (cin, cin) };
        let case = Case {
            input: [b, h, w, cin],
            kernel: [cout, cin_g, kernel.0, kernel.1],
            stride,
            padding: [pad_rows.try_into().expect("two"), pad_cols.try_into().expect("two")],
        };
        check(&case, DType::Float32, 1e-4);
    }
}

/// In f16 on a CUDA device — where the encoder's taps are tile kernels or f32 product
/// chains — still PyTorch's convolution to within f16.
#[test_case(Case { input: [2, 11, 9, 1], kernel: [16, 1, 3, 3], stride: 1, padding: [[2, 0], [1, 1]] }; "the stem, causal")]
#[test_case(Case { input: [2, 11, 9, 16], kernel: [32, 16, 3, 3], stride: 2, padding: [[1, 1], [0, 0]] }; "the second convolution, odd frames")]
#[test_case(Case { input: [2, 11, 9, 8], kernel: [8, 1, 3, 3], stride: 1, padding: [[2, 0], [1, 1]] }; "the block's depthwise, causal")]
#[test_case(Case { input: [2, 11, 1, 8], kernel: [8, 1, 5, 1], stride: 1, padding: [[2, 2], [0, 0]] }; "the conv module's, over time alone")]
fn the_convolution_is_pytorchs_in_f16(case: Case) {
    if !matches!(svod_dtype::default_device::default_device(), DeviceSpec::Cuda { .. }) {
        eprintln!("skipped: the f16 kernels are the CUDA ones (SVOD_DEVICE=CUDA:0)");
        return;
    }
    check(&case, DType::Float16, 3e-2);
}
