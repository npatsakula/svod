//! Structural [`UOpMatcher`] patterns for algebraic operators on Apple ANE.
//!
//! Instead of matching on untrusted `CallInfo::name` strings, these matchers
//! compile generic template `UOp` DAGs (via [`svod_ir::TemplateBuilder`]) and
//! prove structural equivalence directly on the primitive UOp graph. This both
//! prevents function-name spoofing and automatically lowers raw decomposed
//! ONNX / user-written expressions (`silu`, `gelu`, `tanh`, `sigmoid`,
//! `softmax`, `layer_norm`, `rms_norm`) to native CoreML MIL `ios18` ops.

use std::sync::{Arc, LazyLock};

use smallvec::{SmallVec, smallvec};
use svod_dtype::DType;
use svod_ir::{BinaryOp, ConstValue, Op, ReduceOp, TemplateBuilder, TemplateMatch, UOp, UOpMatcher, ops};

// =============================================================================
// Shared template sub-builders
// =============================================================================

fn f32_const(v: f64) -> Arc<UOp> {
    UOp::const_(DType::Float32, ConstValue::Float(v))
}

fn raw_sub(a: &Arc<UOp>, b: &Arc<UOp>) -> Arc<UOp> {
    UOp::new(Op::Binary(BinaryOp::Sub, Arc::clone(a), Arc::clone(b)), DType::Float32)
}

fn sub_tpl(b: &mut TemplateBuilder, a: &Arc<UOp>, c: &Arc<UOp>) -> Arc<UOp> {
    let add_neg = a.try_sub(c).unwrap();
    let direct_sub = raw_sub(a, c);
    let neg_one = f32_const(-1.0);
    let add_mul_neg = a.try_add(&c.try_mul(&neg_one).unwrap()).unwrap();
    b.any_of(&[add_neg, direct_sub, add_mul_neg])
}

fn exp_tpl(b: &mut TemplateBuilder, u: &Arc<UOp>) -> Arc<UOp> {
    let log2_e = b.const_f64(std::f64::consts::LOG2_E, 1e-3);
    let nat = u.try_exp().unwrap();
    let base2 = u.try_mul(&log2_e).unwrap().try_exp2().unwrap();
    b.any_of(&[nat, base2])
}

fn neg_exp_tpl(b: &mut TemplateBuilder, u: &Arc<UOp>) -> Arc<UOp> {
    let neg_log2_e = b.const_f64(-std::f64::consts::LOG2_E, 1e-3);
    let base2 = u.try_mul(&neg_log2_e).unwrap().try_exp2().unwrap();
    let nat_neg = u.neg().try_exp().unwrap();
    let neg_one = f32_const(-1.0);
    let nat_mul = u.try_mul(&neg_one).unwrap().try_exp().unwrap();
    b.any_of(&[base2, nat_neg, nat_mul])
}

fn sigmoid_tpl(b: &mut TemplateBuilder, u: &Arc<UOp>) -> Arc<UOp> {
    let one = f32_const(1.0);
    let denom = one.try_add(&neg_exp_tpl(b, u)).unwrap();
    let recip = UOp::try_reciprocal(&denom).unwrap();
    let fdiv = one.try_div(&denom).unwrap();
    b.any_of(&[recip, fdiv])
}

fn tanh_tpl(b: &mut TemplateBuilder, u: &Arc<UOp>) -> Arc<UOp> {
    let two = f32_const(2.0);
    let one = f32_const(1.0);
    let neg_one = f32_const(-1.0);
    let two_sig = two.try_mul(&sigmoid_tpl(b, &two.try_mul(u).unwrap())).unwrap();
    let sub_add_neg = two_sig.try_sub(&one).unwrap();
    let sub_raw = raw_sub(&two_sig, &one);
    let add_neg_one = two_sig.try_add(&neg_one).unwrap();
    b.any_of(&[sub_add_neg, sub_raw, add_neg_one])
}

fn square_tpl(b: &mut TemplateBuilder, u: &Arc<UOp>) -> Arc<UOp> {
    let two = f32_const(2.0);
    let sq = u.square();
    let mul = u.try_mul(u).unwrap();
    let pow = u.try_pow(&two).unwrap();
    b.any_of(&[sq, mul, pow])
}

fn mean_tpl(
    b: &mut TemplateBuilder,
    src: &Arc<UOp>,
    axes_name: &'static str,
    div_const_name: &'static str,
    mul_const_name: &'static str,
) -> Arc<UOp> {
    let sum = b.reduce_axis(src, ReduceOp::Add, axes_name);
    let div_c = b.capture_const(div_const_name);
    let mul_c = b.capture_const(mul_const_name);
    let div_form = sum.try_div(&div_c).unwrap();
    let mul_form = sum.try_mul(&mul_c).unwrap();
    let mean = b.any_of(&[div_form, mul_form]);
    b.broadcast(&mean)
}

// =============================================================================
// Compiled LazyLock matchers
// =============================================================================

static SIGMOID_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let root = sigmoid_tpl(&mut b, &x);
    b.compile(root)
});

static SILU_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let sig = sigmoid_tpl(&mut b, &x);
    let root = x.try_mul(&sig).unwrap();
    b.compile(root)
});

static TANH_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let root = tanh_tpl(&mut b, &x);
    b.compile(root)
});

static GELU_APPROX_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let half = f32_const(0.5);
    let one = f32_const(1.0);
    let three = f32_const(3.0);
    let coef1 = b.const_f64(0.7978845608, 1e-3);
    let coef2 = b.const_f64(0.044715, 1e-3);

    let x2_mul = x.try_mul(&x).unwrap();
    let x2_sq = x.square();
    let x2 = b.any_of(&[x2_mul, x2_sq]);
    let x3 = b.any_of(&[x2.try_mul(&x).unwrap(), x.try_pow(&three).unwrap()]);
    let cubic = coef2.try_mul(&x3).unwrap();
    let scaled = coef1.try_mul(&x.try_add(&cubic).unwrap()).unwrap();
    let gate = one.try_add(&tanh_tpl(&mut b, &scaled)).unwrap();

    // Support both `0.5 * (x * gate)` and `(0.5 * x) * gate`.
    let form_a = half.try_mul(&x.try_mul(&gate).unwrap()).unwrap();
    let form_b = half.try_mul(&x).unwrap().try_mul(&gate).unwrap();
    let root = b.any_of(&[form_a, form_b]);
    b.compile(root)
});

static GELU_EXACT_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let half = f32_const(0.5);
    let one = f32_const(1.0);
    let sqrt2 = b.const_f64(std::f64::consts::SQRT_2, 1e-3);
    let inv_sqrt2 = b.const_f64(std::f64::consts::FRAC_1_SQRT_2, 1e-3);

    let scaled = b.any_of(&[x.try_div(&sqrt2).unwrap(), x.try_mul(&inv_sqrt2).unwrap()]);
    let gate = one.try_add(&scaled.erf().unwrap()).unwrap();

    // Support `(0.5 * x) * gate`, `0.5 * (x * gate)`, and `(0.5 * gate) * x`.
    let form_a = half.try_mul(&x).unwrap().try_mul(&gate).unwrap();
    let form_b = half.try_mul(&x.try_mul(&gate).unwrap()).unwrap();
    let form_c = half.try_mul(&gate).unwrap().try_mul(&x).unwrap();
    let root = b.any_of(&[form_a, form_b, form_c]);
    b.compile(root)
});

static SOFTMAX_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let max_x = b.reduce_axis(&x, ReduceOp::Max, "axis");
    let shifted = sub_tpl(&mut b, &x, &max_x);
    let exp_shifted = exp_tpl(&mut b, &shifted);
    let sum_exp = b.reduce_axis(&exp_shifted, ReduceOp::Add, "axis");
    let fdiv = exp_shifted.try_div(&sum_exp).unwrap();
    let mul_recip = exp_shifted.try_mul(&UOp::try_reciprocal(&sum_exp).unwrap()).unwrap();
    let root = b.any_of(&[fdiv, mul_recip]);
    b.compile(root)
});

static LAYERNORM_CORE_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let mean = mean_tpl(&mut b, &x, "axes", "div_n", "mul_inv_n");
    let centered = sub_tpl(&mut b, &x, &mean);
    let sq = square_tpl(&mut b, &centered);
    let var = mean_tpl(&mut b, &sq, "axes", "div_n", "mul_inv_n");
    let eps = b.capture_const("eps");
    let var_eps = var.try_add(&eps).unwrap();

    let rsqrt_b = b.broadcast(&var_eps.try_rsqrt().unwrap());
    let sqrt_b = b.broadcast(&var_eps.try_sqrt().unwrap());
    let recip_sqrt_b = b.broadcast(&UOp::try_reciprocal(&var_eps.try_sqrt().unwrap()).unwrap());

    let form_rsqrt = centered.try_mul(&rsqrt_b).unwrap();
    let form_recip = centered.try_mul(&recip_sqrt_b).unwrap();
    let form_div = centered.try_div(&sqrt_b).unwrap();
    let root = b.any_of(&[form_rsqrt, form_recip, form_div]);
    b.compile(root)
});

static RMSNORM_CORE_MATCHER: LazyLock<UOpMatcher> = LazyLock::new(|| {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let sq = square_tpl(&mut b, &x);
    let mean_sq = mean_tpl(&mut b, &sq, "axes", "div_n", "mul_inv_n");
    let eps = b.capture_const("eps");
    let ms_eps = mean_sq.try_add(&eps).unwrap();

    let rsqrt_b = b.broadcast(&ms_eps.try_rsqrt().unwrap());
    let sqrt_b = b.broadcast(&ms_eps.try_sqrt().unwrap());
    let recip_sqrt_b = b.broadcast(&UOp::try_reciprocal(&ms_eps.try_sqrt().unwrap()).unwrap());

    let form_rsqrt = x.try_mul(&rsqrt_b).unwrap();
    let form_recip = x.try_mul(&recip_sqrt_b).unwrap();
    let form_div = x.try_div(&sqrt_b).unwrap();
    let root = b.any_of(&[form_rsqrt, form_recip, form_div]);
    b.compile(root)
});

// =============================================================================
// Public match API for `mil.rs` and `planner.rs`
// =============================================================================

/// Matched `layer_norm` expression with optional affine scale (`weight`) and shift (`bias`).
pub(crate) struct LayerNormMatch {
    pub x: Arc<UOp>,
    pub axes: Vec<i32>,
    pub eps: f32,
    pub weight: Option<Arc<UOp>>,
    pub bias: Option<Arc<UOp>>,
}

/// Matched `rms_norm` expression with optional affine scale (`weight`).
pub(crate) struct RmsNormMatch {
    pub x: Arc<UOp>,
    pub axes: Vec<i32>,
    pub eps: f32,
    pub weight: Option<Arc<UOp>>,
}

/// Matched structural norm op's `(activation_x, weight_and_bias_args)` for weight baking.
pub(crate) type NormWeightInputs = (Arc<UOp>, SmallVec<[Arc<UOp>; 2]>);

pub(crate) fn match_norm_weight_inputs(node: &Arc<UOp>) -> Option<NormWeightInputs> {
    if let Some(ln) = match_layernorm(node)
        && (ln.weight.is_some() || ln.bias.is_some())
    {
        let mut params = SmallVec::new();
        if let Some(w) = ln.weight {
            params.push(w);
        }
        if let Some(b) = ln.bias {
            params.push(b);
        }
        return Some((ln.x, params));
    }
    if let Some(rn) = match_rmsnorm(node)
        && let Some(w) = rn.weight
    {
        return Some((rn.x, smallvec![w]));
    }
    None
}

pub(crate) fn match_sigmoid(node: &Arc<UOp>) -> Option<Arc<UOp>> {
    if !node.dtype().is_float() {
        return None;
    }
    let m = SIGMOID_MATCHER.match_uop(node)?;
    let x = m.input("x")?;
    if !x.dtype().is_float() {
        return None;
    }
    Some(Arc::clone(x))
}

pub(crate) fn match_silu(node: &Arc<UOp>) -> Option<Arc<UOp>> {
    if !node.dtype().is_float() {
        return None;
    }
    let m = SILU_MATCHER.match_uop(node)?;
    let x = m.input("x")?;
    if !x.dtype().is_float() {
        return None;
    }
    Some(Arc::clone(x))
}

pub(crate) fn match_tanh(node: &Arc<UOp>) -> Option<Arc<UOp>> {
    if !node.dtype().is_float() {
        return None;
    }
    let m = TANH_MATCHER.match_uop(node)?;
    let x = m.input("x")?;
    if !x.dtype().is_float() {
        return None;
    }
    Some(Arc::clone(x))
}

/// Match approximate or exact GELU, returning `(x, is_tanh_approx)`.
pub(crate) fn match_gelu(node: &Arc<UOp>) -> Option<(Arc<UOp>, bool)> {
    if !node.dtype().is_float() {
        return None;
    }
    if let Some(m) = GELU_APPROX_MATCHER.match_uop(node) {
        let x = m.input("x")?;
        if x.dtype().is_float() {
            return Some((Arc::clone(x), true));
        }
    }
    if let Some(m) = GELU_EXACT_MATCHER.match_uop(node) {
        let x = m.input("x")?;
        if x.dtype().is_float() {
            return Some((Arc::clone(x), false));
        }
    }
    None
}

/// Match single-axis `softmax(x, axis)`, returning `(x, axis)`.
pub(crate) fn match_softmax(node: &Arc<UOp>) -> Option<(Arc<UOp>, i32)> {
    if !node.dtype().is_float() {
        return None;
    }
    let m = SOFTMAX_MATCHER.match_uop(node)?;
    let x = m.input("x")?;
    if !x.dtype().is_float() {
        return None;
    }
    let axes = m.axes("axis")?;
    if axes.len() != 1 {
        return None;
    }
    Some((Arc::clone(x), axes[0] as i32))
}

/// Match `layer_norm(x, axes, eps)` with optional trailing affine `* weight` and `+ bias`.
pub(crate) fn match_layernorm(node: &Arc<UOp>) -> Option<LayerNormMatch> {
    if !node.dtype().is_float() {
        return None;
    }
    let cur = peel_float_casts(node);

    // 1. `core * w + b` or `core + b`
    if let Op::Binary(BinaryOp::Add, lhs, rhs) = cur.op() {
        for (main, cand_b) in [(lhs, rhs), (rhs, lhs)] {
            let main_p = peel_float_casts(main);
            if let Op::Binary(BinaryOp::Mul, ml, mr) = main_p.op() {
                for (core_cand, cand_w) in [(ml, mr), (mr, ml)] {
                    if let Some(core) = match_layernorm_core(core_cand)
                        && let Some(w) = unwrap_norm_param(cand_w, &core.norm_shape)
                        && let Some(b) = unwrap_norm_param(cand_b, &core.norm_shape)
                    {
                        return Some(LayerNormMatch {
                            x: core.x,
                            axes: core.axes,
                            eps: core.eps,
                            weight: Some(w),
                            bias: Some(b),
                        });
                    }
                }
            }
            if let Some(core) = match_layernorm_core(main_p)
                && let Some(b) = unwrap_norm_param(cand_b, &core.norm_shape)
            {
                return Some(LayerNormMatch { x: core.x, axes: core.axes, eps: core.eps, weight: None, bias: Some(b) });
            }
        }
    }

    // 2. `core * w`
    if let Op::Binary(BinaryOp::Mul, lhs, rhs) = cur.op() {
        for (core_cand, cand_w) in [(lhs, rhs), (rhs, lhs)] {
            if let Some(core) = match_layernorm_core(core_cand)
                && let Some(w) = unwrap_norm_param(cand_w, &core.norm_shape)
            {
                return Some(LayerNormMatch { x: core.x, axes: core.axes, eps: core.eps, weight: Some(w), bias: None });
            }
        }
    }

    // 3. Bare `core`
    let core = match_layernorm_core(cur)?;
    Some(LayerNormMatch { x: core.x, axes: core.axes, eps: core.eps, weight: None, bias: None })
}

/// Match `rms_norm(x, axes, eps)` with optional trailing affine `* weight`.
pub(crate) fn match_rmsnorm(node: &Arc<UOp>) -> Option<RmsNormMatch> {
    if !node.dtype().is_float() {
        return None;
    }
    let cur = peel_float_casts(node);

    // 1. `core * w` (check before bare core so weight scales fuse cleanly and bake)
    if let Op::Binary(BinaryOp::Mul, lhs, rhs) = cur.op() {
        for (core_cand, cand_w) in [(lhs, rhs), (rhs, lhs)] {
            if let Some(core) = match_rmsnorm_core(core_cand)
                && let Some(w) = unwrap_norm_param(cand_w, &core.norm_shape)
            {
                return Some(RmsNormMatch { x: core.x, axes: core.axes, eps: core.eps, weight: Some(w) });
            }
        }
    }

    // 2. Bare `core`
    let core = match_rmsnorm_core(cur)?;
    Some(RmsNormMatch { x: core.x, axes: core.axes, eps: core.eps, weight: None })
}

// =============================================================================
// Internal helpers
// =============================================================================

fn peel_float_casts(mut node: &Arc<UOp>) -> &Arc<UOp> {
    while let Op::Cast(ops::Cast { src, dtype }) = node.op() {
        if src.dtype().is_float() && dtype.is_float() {
            node = src;
        } else {
            break;
        }
    }
    node
}

fn static_dims(node: &Arc<UOp>) -> Option<Vec<usize>> {
    let shape = node.shape().ok()??;
    shape.iter().map(|d| d.as_const()).collect()
}

struct NormCoreMatch {
    x: Arc<UOp>,
    axes: Vec<i32>,
    eps: f32,
    norm_shape: Vec<usize>,
}

fn verify_norm_core(m: &TemplateMatch) -> Option<NormCoreMatch> {
    let x = m.input("x")?;
    if !x.dtype().is_float() {
        return None;
    }
    let x_shape = static_dims(x)?;
    let axes = m.axes("axes")?;
    if axes.is_empty() || axes.iter().any(|&a| a >= x_shape.len()) {
        return None;
    }
    // Verify `mean` divisor matches the product of reduced dimensions.
    let reduced_count: f64 = axes.iter().map(|&a| x_shape[a] as f64).product();
    if reduced_count < 1.0 {
        return None;
    }
    let count_ok = if let Some(d) = m.const_f64("div_n") {
        (d - reduced_count).abs() <= 1e-3 * reduced_count.max(1.0)
    } else if let Some(inv) = m.const_f64("mul_inv_n") {
        (inv - 1.0 / reduced_count).abs() <= 1e-5
    } else {
        false
    };
    if !count_ok {
        return None;
    }
    let eps = m.const_f64("eps")?;
    if !eps.is_finite() || eps < 0.0 {
        return None;
    }
    // MIL `layer_norm` / trailing norm parameter broadcasting expects contiguous trailing axes
    // when affine parameters are attached; compute the reduced-axis shape.
    let norm_shape: Vec<usize> = axes.iter().map(|&a| x_shape[a]).collect();
    let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
    Some(NormCoreMatch { x: Arc::clone(x), axes: axes_i32, eps: eps as f32, norm_shape })
}

fn match_layernorm_core(node: &Arc<UOp>) -> Option<NormCoreMatch> {
    let m = LAYERNORM_CORE_MATCHER.match_uop(node)?;
    verify_norm_core(&m)
}

fn match_rmsnorm_core(node: &Arc<UOp>) -> Option<NormCoreMatch> {
    let m = RMSNORM_CORE_MATCHER.match_uop(node)?;
    verify_norm_core(&m)
}

/// Unwrap broadcast `Expand`/`Reshape`/float-`Cast` wrappers around a norm
/// `gamma`/`beta` parameter and verify its shape is compatible with `norm_shape`.
fn unwrap_norm_param(cand: &Arc<UOp>, norm_shape: &[usize]) -> Option<Arc<UOp>> {
    let norm_numel: usize = norm_shape.iter().product();
    let mut cur = peel_float_casts(cand);
    loop {
        if !cur.dtype().is_float() {
            return None;
        }
        match cur.op() {
            Op::Expand(ops::Expand { src, .. }) => {
                cur = peel_float_casts(src);
            }
            Op::Reshape(ops::Reshape { src, .. }) => {
                let s = static_dims(cur)?;
                let src_p = peel_float_casts(src);
                if let Some(ss) = static_dims(src_p)
                    && ss.iter().product::<usize>() == norm_numel
                    && s.iter().product::<usize>() == norm_numel
                {
                    cur = src_p;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    let s = static_dims(cur)?;
    // Must not match a full-rank dynamic activation (only a parameter shaped like
    // `norm_shape` or leading-1-padded `norm_shape`).
    if s.iter().product::<usize>() != norm_numel {
        return None;
    }
    let compatible = s == norm_shape
        || (s.len() >= norm_shape.len()
            && s[..s.len() - norm_shape.len()].iter().all(|&d| d == 1)
            && &s[s.len() - norm_shape.len()..] == norm_shape);
    compatible.then(|| Arc::clone(cur))
}
