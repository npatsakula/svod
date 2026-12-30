mod unit;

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
}
