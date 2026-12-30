mod unit;

use svod_tensor::Tensor;

#[cfg(unix)]
#[used]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".init_array"))]
static REGISTER_BACKENDS: extern "C" fn() = register_backends;

#[cfg(unix)]
extern "C" fn register_backends() {
    svod_cpu::register();
    svod_metal::register();
    svod_cuda::register();
    svod_amd::register();
    svod_ane::register();
}

/// Dims with a symbolic axis resolved to its upper bound. For graphs built with
/// a rebindable batch, where [`Tensor::dims`] rejects the symbolic axis.
fn max_dims(t: &Tensor) -> Vec<usize> {
    t.shape()
        .unwrap()
        .iter()
        .map(|s| s.as_const().or_else(|| s.vmax()).expect("concrete or symbolic-max dim"))
        .collect()
}
