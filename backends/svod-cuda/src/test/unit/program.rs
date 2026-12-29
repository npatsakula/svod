use svod_device::device::{AbiParamDescriptor, AbiParamKind};
use svod_device::hcq::ClikeKernargLayout;
use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{TensorMap, TensorMapSwizzle};
use test_case::test_case;

use crate::program::{PtxParam, check_ptx_entry_abi, is_cubin, kernel_params, ptx_entry_params, validate_cubin};

const KERNELS_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry vadd(
	.param .u64 vadd_param_0,
	.param .u64 vadd_param_1,
	.param .u64 vadd_param_2
)
{
	ret;
}

.visible .entry scale(
	.param .u64 scale_param_0,
	.param .u64 scale_param_1,
	.param .u32 scale_param_2
)
{
	ret;
}

.visible .entry tile(
	.param .u64 tile_param_0
)
{
	ret;
}
"#;

fn storage(slot: usize) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }
}

fn scalar(slot: usize, name: &str) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Scalar, dtype: DType::Int32, name: Some(name.to_string()) }
}

fn tensor_map(slot: usize, buffer: usize) -> AbiParamDescriptor {
    let map = TensorMap::new(buffer, ScalarDType::Float32, [64, 32], [16, 8], TensorMapSwizzle::None).unwrap();
    AbiParamDescriptor { slot, kind: AbiParamKind::TensorMap(map), dtype: DType::Float32, name: None }
}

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

fn scalar_params(names: &[(&str, usize)]) -> Option<Vec<(String, PtxParam)>> {
    Some(names.iter().map(|(name, bytes)| (name.to_string(), PtxParam::Scalar(*bytes))).collect())
}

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

#[test_case(".align 64 .b8 k_param_1[128]" => true; "tensor map")]
#[test_case(".align 16 .b8 k_param_1[128]" => false; "under-aligned")]
#[test_case(".b8 k_param_1[128]" => false; "unaligned")]
#[test_case(".align 64 .b8 k_param_1[64]" => false; "short")]
#[test_case(".u64 k_param_1" => false; "a pointer")]
#[test_case(".pred k_param_1" => false; "unsized")]
fn ptx_entry_check_requires_the_tensor_map_footprint(map: &str) -> bool {
    let ptx = format!(".entry k(.param .u64 k_param_0, .param {map}, .param .u64 k_param_2)\n{{ ret; }}");
    let abi = [storage(0), tensor_map(1, 0), storage(2)];
    check_ptx_entry_abi(&ptx, "k", &abi).is_ok()
}

#[test_case(".align 8 .b8 k_param_0[8]"; "array for a pointer")]
#[test_case(".u32 k_param_0"; "narrow pointer")]
fn ptx_entry_check_rejects_a_mismatched_pointer(param: &str) {
    let ptx = format!(".entry k(.param {param})\n{{ ret; }}");
    let error = check_ptx_entry_abi(&ptx, "k", &[storage(0)]).unwrap_err();
    assert!(matches!(error, svod_device::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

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

#[test_case(b"garbage".to_vec(), "k", "not an ELF64"; "not an elf")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA)[..40].to_vec(), "k", "not an ELF64"; "truncated header")]
#[test_case(elf_header(object::elf::ELFCLASS32, object::elf::ELFDATA2LSB, object::elf::EM_CUDA), "k", "not an ELF64"; "elf32")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2MSB, object::elf::EM_CUDA), "k", "little-endian"; "big endian")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_X86_64), "k", "e_machine is 62"; "wrong machine")]
#[test_case(elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA), "k", "no entry \"k\""; "missing entry")]
fn validate_cubin_rejects_bad_images(image: Vec<u8>, entry: &str, cause: &str) {
    let error = validate_cubin(&image, entry).expect_err("rejected");
    assert!(matches!(error, svod_device::Error::Backend { backend: "CUDA", .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.contains(entry), "{message}");
    assert!(message.contains(cause), "{message}");
}

#[test]
fn cubin_is_told_from_ptx_by_the_elf_magic() {
    assert!(is_cubin(&elf_header(object::elf::ELFCLASS64, object::elf::ELFDATA2LSB, object::elf::EM_CUDA)));
    assert!(is_cubin(b"\x7fELF"));
    assert!(!is_cubin(KERNELS_PTX.as_bytes()));
    assert!(!is_cubin(b""));
    assert!(!is_cubin(b"\x7fEL"));
}
