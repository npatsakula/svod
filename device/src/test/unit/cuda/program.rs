use std::sync::Arc;
use std::time::Instant;

use test_case::test_case;

use super::{
    KERNELS_PTX, cuda_alloc_or_skip, cuda_device_or_skip, device_ptr, download, load, scalar, scale_abi, storage,
    upload, vadd_abi,
};
use crate::cuda::program::{PtxParam, check_ptx_entry_abi, kernel_params, ptx_entry_params};
use crate::cuda::{CudaProgram, Launch, is_cubin, validate_cubin};
use crate::device::{AbiParamDescriptor, Program};
use crate::hcq::ClikeKernargLayout;

/// The kernarg blob a launch packs: pointers at 8-byte and scalars at 4-byte
/// alignment in slot order, each handed to the driver by a `kernelParams`
/// pointer to its bytes.
#[test_case(vec![storage(0), storage(1), storage(2)], &[0x1000, 0x2000, 0x3000], &[], 24; "buffers only")]
#[test_case(vec![storage(0), storage(1), scalar(2, "n")], &[0x1000, 0x2000], &[7], 20; "trailing scalar")]
#[test_case(vec![scalar(0, "a"), storage(1)], &[0xABCD], &[-1], 16; "scalar then pointer pads")]
#[test_case(vec![scalar(0, "a"), scalar(1, "b"), storage(2)], &[0x10], &[1, 2], 16; "two scalars pack")]
fn kernarg_blob_backs_one_kernel_param_per_argument(
    abi: Vec<AbiParamDescriptor>,
    buffers: &[u64],
    vals: &[i64],
    size: usize,
) {
    let layout = ClikeKernargLayout::from_abi(&abi).unwrap();
    assert_eq!(layout.packed_size(), size);
    let mut blob = vec![0u8; size];
    assert_eq!(layout.pack(&mut blob, buffers, vals).unwrap(), size);
    let base = blob.as_ptr() as usize;
    let arguments = kernel_params(&layout, &mut blob);
    assert_eq!(arguments.len(), abi.len());
    let (mut cursor, mut buffer, mut val) = (0usize, 0usize, 0usize);
    for (param, argument) in abi.iter().zip(arguments) {
        let width = if param.is_storage() { 8 } else { 4 };
        cursor = cursor.next_multiple_of(width);
        assert_eq!(argument as usize - base, cursor);
        // SAFETY: the pointer addresses `width` packed bytes of the live blob.
        let bytes = unsafe { std::slice::from_raw_parts(argument.cast::<u8>(), width) };
        if param.is_storage() {
            assert_eq!(u64::from_le_bytes(bytes.try_into().unwrap()), buffers[buffer]);
            buffer += 1;
        } else {
            assert_eq!(i32::from_le_bytes(bytes.try_into().unwrap()), vals[val] as i32);
            val += 1;
        }
        cursor += width;
    }
}

#[test]
fn vector_add_executes_on_the_gpu() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "vadd", &vadd_abi());
    assert_eq!(program.name(), "vadd");
    assert_eq!((program.layout().globals, program.layout().vars), (3, 0));
    const N: usize = 1024;
    let a: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..N).map(|i| (2 * i) as f32).collect();
    let (out, a_buf, b_buf) = (upload(&alloc, &vec![0.0; N]), upload(&alloc, &a), upload(&alloc, &b));
    unsafe {
        program.execute(
            &[device_ptr(out.as_ref()), device_ptr(a_buf.as_ref()), device_ptr(b_buf.as_ref())],
            &[],
            Some([N / 32, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .expect("dispatch");
    let expected: Vec<f32> = (0..N).map(|i| (3 * i) as f32).collect();
    assert_eq!(download(&alloc, out.as_ref(), N), expected);
    // Sub-buffer views bind through their device offset.
    let shifted = device_ptr(out.as_ref()) + (64 * 4) as u64;
    unsafe {
        program.execute(
            &[shifted, device_ptr(a_buf.as_ref()), device_ptr(b_buf.as_ref())],
            &[],
            Some([1, 1, 1]),
            Some([64, 1, 1]),
            true,
        )
    }
    .unwrap();
    let result = download(&alloc, out.as_ref(), N);
    assert_eq!(&result[64..128], &expected[..64]);
    assert_eq!(&result[..64], &expected[..64]);
}

#[test]
fn scalar_argument_is_packed_as_i32() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "scale", &scale_abi());
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let (out, a_buf) = (upload(&alloc, &vec![0.0; 64]), upload(&alloc, &a));
    unsafe {
        program.execute(
            &[device_ptr(out.as_ref()), device_ptr(a_buf.as_ref())],
            &[5],
            Some([2, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .unwrap();
    assert_eq!(download(&alloc, out.as_ref(), 64), a.iter().map(|x| x * 5.0).collect::<Vec<_>>());
    unsafe {
        program.execute(
            &[device_ptr(out.as_ref()), device_ptr(a_buf.as_ref())],
            &[-3],
            Some([2, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .unwrap();
    assert_eq!(download(&alloc, out.as_ref(), 64), a.iter().map(|x| x * -3.0).collect::<Vec<_>>());
    let error = unsafe { program.execute(&[device_ptr(out.as_ref())], &[5], Some([2, 1, 1]), Some([32, 1, 1]), true) }
        .expect_err("arity is checked");
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
    let error =
        unsafe { program.execute(&[device_ptr(out.as_ref()), device_ptr(a_buf.as_ref())], &[], None, None, true) }
            .expect_err("scalar arity is checked");
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

/// `global_size` is the grid in blocks, `local_size` the block in threads.
#[test]
fn launch_dims_are_blocks_and_threads() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let program = load(&dev, "vadd", &vadd_abi());
    assert_eq!(
        program.launch_dims(None, None).unwrap(),
        Launch { grid: [1, 1, 1], block: [1, 1, 1], dynamic_shared_bytes: 0 }
    );
    assert_eq!(
        program.launch_dims(Some([7, 3, 2]), Some([32, 4, 1])).unwrap(),
        Launch { grid: [7, 3, 2], block: [32, 4, 1], dynamic_shared_bytes: 0 }
    );
    let error = program.launch_dims(Some([1, 1, 1]), Some([2048, 1, 1])).expect_err("block too large");
    let message = format!("{error}");
    for needle in ["maxThreadsPerBlock", "numRegs", "sharedSizeBytes", "localSizeBytes"] {
        assert!(message.contains(needle), "{message}");
    }
    assert!(program.launch_dims(Some([0, 1, 1]), None).is_err());
    assert!(program.launch_dims(Some([1 << 40, 1, 1]), None).is_err());
}

/// Two `wait=false` dispatches chained through a buffer, then a copyout: the
/// copy drains the device so the second kernel's result is visible.
#[test]
fn async_dispatches_are_drained_by_copyout() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "vadd", &vadd_abi());
    const N: usize = 1 << 16;
    let ones = vec![1.0f32; N];
    let (a, b, mid, out) =
        (upload(&alloc, &ones), upload(&alloc, &ones), upload(&alloc, &vec![0.0; N]), upload(&alloc, &vec![0.0; N]));
    for _ in 0..8 {
        unsafe {
            program
                .execute(
                    &[device_ptr(mid.as_ref()), device_ptr(a.as_ref()), device_ptr(b.as_ref())],
                    &[],
                    Some([N / 32, 1, 1]),
                    Some([32, 1, 1]),
                    false,
                )
                .unwrap();
            program
                .execute(
                    &[device_ptr(out.as_ref()), device_ptr(mid.as_ref()), device_ptr(b.as_ref())],
                    &[],
                    Some([N / 32, 1, 1]),
                    Some([32, 1, 1]),
                    false,
                )
                .unwrap();
        }
    }
    assert!(download(&alloc, out.as_ref(), N).iter().all(|value| *value == 3.0));
}

#[test]
fn shared_memory_kernel_runs_and_reports_lds() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "tile", &vadd_abi()[..1]);
    let out = upload(&alloc, &vec![0.0; 256]);
    unsafe { program.execute(&[device_ptr(out.as_ref())], &[], Some([2, 1, 1]), Some([128, 1, 1]), true) }.unwrap();
    let expected: Vec<f32> = (0..256).map(|i| (127 - i % 128) as f32).collect();
    assert_eq!(download(&alloc, out.as_ref(), 256), expected);
    assert_eq!(program.resource_usage().unwrap().lds_bytes, 4096);
}

#[test]
fn jit_errors_carry_the_driver_log() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let broken = KERNELS_PTX.replace("add.f32 \t%f3, %f1, %f2;", "add.f32 \t%f3, %f1, %nope;");
    let error = CudaProgram::load_ptx(Arc::clone(&*dev), broken.as_bytes(), "vadd", &vadd_abi()).expect_err("bad PTX");
    let crate::Error::CudaJit { kernel, cause, log } = &error else { panic!("{error:?}") };
    assert_eq!(kernel, "vadd");
    assert!(cause.contains("CUDA_ERROR"), "{cause}");
    assert!(log.contains("nope") || log.contains("ptxas") || log.contains("error"), "{log}");
    let error = CudaProgram::load_ptx(Arc::clone(&*dev), KERNELS_PTX.as_bytes(), "not_there", &vadd_abi())
        .expect_err("missing entry point");
    assert!(format!("{error}").contains("not_there"), "{error}");
    let error = CudaProgram::load_ptx(Arc::clone(&*dev), &[], "vadd", &vadd_abi()).expect_err("empty image");
    assert!(matches!(error, crate::Error::CudaJit { .. }), "{error:?}");
    // ABI validation happens before any driver call.
    let error = CudaProgram::load_ptx(Arc::clone(&*dev), KERNELS_PTX.as_bytes(), "vadd", &[storage(1), storage(0)])
        .expect_err("unsorted slots");
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

/// The entry's `.param` list is checked against the ABI before the JIT: a
/// kernarg blob laid out for fewer or narrower parameters than the kernel
/// declares would otherwise be read past its end on the GPU.
#[test]
fn load_rejects_an_abi_that_disagrees_with_the_ptx_entry() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let short = CudaProgram::load_ptx(Arc::clone(&*dev), KERNELS_PTX.as_bytes(), "vadd", &vadd_abi()[..2])
        .expect_err("two ABI slots for a three-parameter entry");
    assert!(matches!(short, crate::Error::ProgramAbiMismatch { .. }), "{short:?}");
    assert!(format!("{short}").contains("3 parameters"), "{short}");
    let widened = CudaProgram::load_ptx(Arc::clone(&*dev), KERNELS_PTX.as_bytes(), "scale", &vadd_abi())
        .expect_err("a 32-bit scalar described as an 8-byte buffer");
    assert!(matches!(widened, crate::Error::ProgramAbiMismatch { .. }), "{widened:?}");
    assert!(format!("{widened}").contains("parameter 2"), "{widened}");
    assert!(CudaProgram::load_ptx(Arc::clone(&*dev), KERNELS_PTX.as_bytes(), "scale", &scale_abi()).is_ok());
}

fn scalar_params(names: &[(&str, usize)]) -> Option<Vec<(String, PtxParam)>> {
    Some(names.iter().map(|(name, bytes)| (name.to_string(), PtxParam::Scalar(*bytes))).collect())
}

/// `(name, footprint)` of every `.param` of the named entry, across
/// `.visible`/`.weak` prefixes, multi-line lists and name prefixes.
#[test_case(KERNELS_PTX, "vadd" => scalar_params(&[("vadd_param_0", 8), ("vadd_param_1", 8), ("vadd_param_2", 8)]); "visible entry, multi-line")]
#[test_case(KERNELS_PTX, "scale" => scalar_params(&[("scale_param_0", 8), ("scale_param_1", 8), ("scale_param_2", 4)]); "trailing u32 scalar")]
#[test_case(KERNELS_PTX, "tile" => scalar_params(&[("tile_param_0", 8)]); "one parameter")]
#[test_case(KERNELS_PTX, "va" => None; "entry name is a prefix")]
#[test_case(KERNELS_PTX, "vadd_" => None; "entry name is longer")]
#[test_case(".entry k()\n{ ret; }", "k" => Some(vec![]); "bare entry without parameters")]
#[test_case(".weak .entry k(.param .u64 .ptr .align 1 k_param_0, .param .s32 k_param_1)\n{ ret; }", "k" => scalar_params(&[("k_param_0", 8), ("k_param_1", 4)]); "weak entry, one line, pointer attributes")]
#[test_case(".visible .entry k(\n\t.param .align 8 .b8 k_param_0[16],\n\t.param .f16 k_param_1\n)\n{ ret; }", "k" => Some(vec![("k_param_0".into(), PtxParam::Array { align: Some(8), bytes: 16 }), ("k_param_1".into(), PtxParam::Scalar(2))]); "byte array with its alignment")]
#[test_case(".entry k(\n\t.param .align 64 .b8 k_param_0[128]\n)\n{ ret; }", "k" => Some(vec![("k_param_0".into(), PtxParam::Array { align: Some(64), bytes: 128 })]); "tensor map")]
#[test_case(".entry k(.param .b32 k_param_0[4])\n{ ret; }", "k" => Some(vec![("k_param_0".into(), PtxParam::Array { align: None, bytes: 16 })]); "word array without alignment")]
#[test_case(".entry k(.param .pred k_param_0)\n{ ret; }", "k" => Some(vec![("k_param_0".into(), PtxParam::Unknown)]); "unsized type")]
#[test_case(".func f(.param .u64 f_param_0)\n{ ret; }", "f" => None; "func is not an entry")]
#[test_case(".visible .entry k\n(\n.param .u64 k_param_0\n)\n{ ret; }", "k" => scalar_params(&[("k_param_0", 8)]); "parenthesis on the next line")]
fn ptx_entry_params_are_parsed_from_the_text(ptx: &str, entry: &str) -> Option<Vec<(String, PtxParam)>> {
    ptx_entry_params(ptx, entry)
}

/// A tensor-map slot needs exactly a 64-aligned 128-byte array, and a
/// pointer or scalar slot never takes an array.
#[test_case(".align 64 .b8 k_param_1[128]" => true; "tensor map")]
#[test_case(".align 16 .b8 k_param_1[128]" => false; "under-aligned")]
#[test_case(".b8 k_param_1[128]" => false; "unaligned")]
#[test_case(".align 64 .b8 k_param_1[64]" => false; "short")]
#[test_case(".u64 k_param_1" => false; "a pointer")]
#[test_case(".pred k_param_1" => false; "unsized")]
fn ptx_entry_check_requires_the_tensor_map_footprint(map: &str) -> bool {
    let ptx = format!(".entry k(.param .u64 k_param_0, .param {map}, .param .u64 k_param_2)\n{{ ret; }}");
    let abi = [storage(0), crate::test::unit::hcq::tensor_map(1, 0), storage(2)];
    check_ptx_entry_abi(&ptx, "k", &abi).is_ok()
}

#[test_case(".align 8 .b8 k_param_0[8]"; "array for a pointer")]
#[test_case(".u32 k_param_0"; "narrow pointer")]
fn ptx_entry_check_rejects_a_mismatched_pointer(param: &str) {
    let ptx = format!(".entry k(.param {param})\n{{ ret; }}");
    let error = check_ptx_entry_abi(&ptx, "k", &[storage(0)]).unwrap_err();
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test]
fn timed_execution_reports_gpu_duration() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "vadd", &vadd_abi());
    const N: usize = 1 << 20;
    let (out, a, b) = (upload(&alloc, &vec![0.0; N]), upload(&alloc, &vec![1.0; N]), upload(&alloc, &vec![2.0; N]));
    let wall = Instant::now();
    let gpu = unsafe {
        program.execute_timed(
            &[device_ptr(out.as_ref()), device_ptr(a.as_ref()), device_ptr(b.as_ref())],
            &[],
            Some([N / 256, 1, 1]),
            Some([256, 1, 1]),
        )
    }
    .unwrap()
    .expect("CUDA stamps every timed launch");
    let wall = wall.elapsed();
    assert!(gpu.as_nanos() > 0 && gpu <= wall, "gpu {gpu:?} wall {wall:?}");
    assert_eq!(download(&alloc, out.as_ref(), N)[N - 1], 3.0);
}

/// Static function attributes plus the driver's occupancy for the latest
/// launch's block size.
#[test]
fn resource_usage_reports_function_attributes() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    let program = load(&alloc.dev, "vadd", &vadd_abi());
    let resources = program.resource_usage().expect("CUDA reports attributes");
    assert!(resources.vgprs.is_some_and(|regs| regs > 0), "{resources:?}");
    assert_eq!((resources.sgprs, resources.lds_bytes, resources.scratch_bytes), (None, 0, Some(0)));
    assert_eq!(resources.wave_size, 32);
    let occupancy = resources.occupancy.expect("occupancy query");
    assert!(occupancy > 0.0 && occupancy <= 1.0, "{occupancy}");
    let (out, a, b) = (upload(&alloc, &[0.0; 32]), upload(&alloc, &[0.0; 32]), upload(&alloc, &[0.0; 32]));
    unsafe {
        program.execute(
            &[device_ptr(out.as_ref()), device_ptr(a.as_ref()), device_ptr(b.as_ref())],
            &[],
            Some([1, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .unwrap();
    let after = program.resource_usage().unwrap().occupancy.unwrap();
    let limits = alloc.dev.limits();
    let blocks = program.max_active_blocks_per_sm(32).unwrap();
    assert!((after - (blocks * 32) as f32 / limits.max_threads_per_sm as f32).abs() < 1e-6, "{after} vs {blocks}");
}

#[test]
fn device_reports_limits_and_arch() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let limits = dev.limits();
    assert!(limits.sm_count > 0 && limits.max_threads_per_block >= 1024 && limits.warp_size == 32, "{limits:?}");
    assert!(limits.shared_per_block >= 48 << 10 && limits.max_threads_per_sm >= 1024);
    assert!(dev.arch().major >= 5, "{}", dev.arch());
    assert!(!dev.name().is_empty());
    let (free, total) = dev.memory_info().unwrap();
    assert!(0 < free && free <= total);
    assert!(Arc::ptr_eq(&dev, &crate::cuda::CudaDevice::open(0).unwrap()), "device cache");
    assert!(crate::cuda::has_devices());
    assert!(!dev.is_poisoned());
}

/// A 64-byte ELF header with no section table: enough for the header checks
/// of `validate_cubin`, never enough to define an entry.
fn elf_header(
    class: object::elf::FileClass,
    data: object::elf::DataEncoding,
    machine: object::elf::Machine,
) -> Vec<u8> {
    let mut header = vec![0u8; 64];
    header[..4].copy_from_slice(&object::elf::ELFMAG);
    header[4] = class.0;
    header[5] = data.0;
    header[6] = object::elf::EV_CURRENT.0;
    header[16..18].copy_from_slice(&object::elf::ET_EXEC.0.to_le_bytes());
    header[18..20].copy_from_slice(&machine.0.to_le_bytes());
    header[20..24].copy_from_slice(&1u32.to_le_bytes());
    header[52..54].copy_from_slice(&64u16.to_le_bytes());
    header[58..60].copy_from_slice(&64u16.to_le_bytes());
    header
}

/// Header-level rejections need no `ptxas`; a genuine cubin is exercised by
/// the runtime's compiler tests.
#[test_case(b"garbage".to_vec(), "k", "not an ELF64"; "not an elf")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA)[..40].to_vec(), "k", "not an ELF64"; "truncated header")]
#[test_case(elf_header(object::elf::ELFCLASS32, object::elf::ELFDATA2LSB, object::elf::EM_CUDA), "k", "not an ELF64"; "elf32")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2MSB, object::elf::EM_CUDA), "k", "little-endian"; "big endian")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_X86_64), "k", "e_machine is 62"; "wrong machine")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA), "k", "no entry \"k\""; "missing entry")]
fn validate_cubin_rejects_bad_images(image: Vec<u8>, entry: &str, cause: &str) {
    let error = validate_cubin(&image, entry).expect_err("rejected");
    let crate::Error::CudaJit { kernel, cause: got, .. } = &error else { panic!("{error:?}") };
    assert_eq!(kernel, entry);
    assert!(got.contains(cause), "{got}");
}

#[test]
fn cubin_is_told_from_ptx_by_the_elf_magic() {
    assert!(is_cubin(&elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA)));
    assert!(is_cubin(b"\x7fELF"));
    assert!(!is_cubin(KERNELS_PTX.as_bytes()));
    assert!(!is_cubin(b""));
    assert!(!is_cubin(b"\x7fEL"));
}

/// `CompiledSpec` bytes that look like a cubin go through the cubin
/// validator, so a bad image is rejected without a driver call.
#[test]
fn load_dispatches_on_the_image_format() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let image = elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA);
    let error = CudaProgram::load_cubin(Arc::clone(&*dev), &image, "vadd", &vadd_abi()).expect_err("no entry");
    assert!(format!("{error}").contains("no entry"), "{error}");
    let error = CudaProgram::load_ptx(Arc::clone(&*dev), &image, "vadd", &vadd_abi()).expect_err("NUL bytes");
    assert!(format!("{error}").contains("NUL"), "{error}");
}

/// A kernel module whose shared memory is one `extern` array of `bytes`,
/// exported the way the NVPTX renderer does above the static 48 KB cap.
/// Thread `t` round-trips `input[t]` through the slot `4 * (t + 1)` bytes
/// below the array's end, which only exists when the launch passes `bytes`.
fn dynamic_shared_ptx(bytes: u32) -> String {
    format!(
        r#"
.version 7.0
.target sm_75
.address_size 64

.extern .shared .align 16 .b8 svod_dynamic_shared[];
.visible .const .align 4 .u32 {symbol} = {bytes};

.visible .entry dyn_smem(
	.param .u64 dyn_smem_param_0,
	.param .u64 dyn_smem_param_1
)
{{
	.reg .f32 	%f<2>;
	.reg .b32 	%r<4>;
	.reg .b64 	%rd<6>;

	ld.param.u64 	%rd1, [dyn_smem_param_0];
	ld.param.u64 	%rd2, [dyn_smem_param_1];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	mov.u32 	%r1, %tid.x;
	mul.wide.u32 	%rd3, %r1, 4;
	add.s64 	%rd4, %rd2, %rd3;
	ld.global.f32 	%f1, [%rd4];
	mov.u32 	%r2, svod_dynamic_shared;
	add.s32 	%r2, %r2, {top};
	shl.b32 	%r3, %r1, 2;
	sub.s32 	%r2, %r2, %r3;
	st.shared.f32 	[%r2], %f1;
	bar.sync 	0;
	ld.shared.f32 	%f1, [%r2];
	add.s64 	%rd5, %rd1, %rd3;
	st.global.f32 	[%rd5], %f1;
	ret;
}}
"#,
        symbol = crate::cuda::DYNAMIC_SHARED_BYTES_SYMBOL,
        top = bytes - 4,
    )
}

/// 64 KB of dynamic shared memory: the function is opted in at load and both
/// a direct launch and a graph replay pass the size.
#[test]
fn dynamic_shared_memory_above_48k_launches() {
    let Some(alloc) = cuda_alloc_or_skip() else { return };
    const BYTES: u32 = 64 << 10;
    if alloc.dev.limits().shared_per_block_optin < BYTES {
        eprintln!("skipping: device opt-in shared limit is below 64 KB");
        return;
    }
    let ptx = dynamic_shared_ptx(BYTES);
    let program = CudaProgram::load_ptx(Arc::clone(&alloc.dev), ptx.as_bytes(), "dyn_smem", &[storage(0), storage(1)])
        .expect("load");
    assert_eq!(program.launch_dims(None, Some([256, 1, 1])).unwrap().dynamic_shared_bytes, BYTES);
    assert!(program.resource_usage().unwrap().lds_bytes >= BYTES);
    let input: Vec<f32> = (0..256).map(|i| i as f32 * 0.5 - 7.0).collect();
    let (out, in_buf) = (upload(&alloc, &[0.0; 256]), upload(&alloc, &input));
    unsafe {
        program.execute(&[device_ptr(out.as_ref()), device_ptr(in_buf.as_ref())], &[], None, Some([256, 1, 1]), true)
    }
    .expect("dispatch");
    assert_eq!(download(&alloc, out.as_ref(), 256), input);

    let out = upload(&alloc, &[0.0; 256]);
    let kernel = crate::device::GraphKernel {
        program: &program as &dyn Program,
        buffers: vec![device_ptr(out.as_ref()), device_ptr(in_buf.as_ref())],
        vals: vec![],
        global_size: None,
        local_size: Some([256, 1, 1]),
        deps: vec![],
    };
    let graph = crate::cuda::CudaGraph::capture(Arc::clone(&alloc.dev), &[kernel]).unwrap().expect("graphable");
    graph.replay(&[], &[]).unwrap();
    assert_eq!(download(&alloc, out.as_ref(), 256), input);
}

/// A module asking for more than the device's opt-in limit fails at load.
#[test]
fn dynamic_shared_memory_above_optin_limit_is_rejected() {
    let Some(dev) = cuda_device_or_skip() else { return };
    let limit = dev.limits().shared_per_block_optin;
    assert!(limit >= dev.limits().shared_per_block, "{:?}", dev.limits());
    let ptx = dynamic_shared_ptx(limit + 16);
    let error = CudaProgram::load_ptx(Arc::clone(&dev), ptx.as_bytes(), "dyn_smem", &[storage(0), storage(1)])
        .expect_err("over the opt-in limit");
    assert!(
        matches!(error, crate::Error::CudaSharedMemoryExceeded { dynamic_bytes, limit: l, .. } if dynamic_bytes == limit + 16 && l == limit),
        "{error:?}"
    );
}
