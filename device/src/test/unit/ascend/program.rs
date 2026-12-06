use svod_dtype::{AddrSpace, DType};
use test_case::test_case;

use crate::ascend::program::{LaunchArgument, ScalarArgument, block_count, launch_arguments};
use crate::device::{AbiParamDescriptor, AbiParamKind};

fn storage(slot: usize) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }
}

fn scalar(slot: usize, name: &str) -> AbiParamDescriptor {
    typed_scalar(slot, DType::Int32, name)
}

fn typed_scalar(slot: usize, dtype: DType, name: &str) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Scalar, dtype, name: Some(name.into()) }
}

#[test]
fn arguments_follow_signature_order_and_native_widths() {
    let abi = [scalar(0, "scale"), storage(1), scalar(2, "n"), storage(3)];
    let buffers = [0x1234_5678usize as *mut u8, usize::MAX as *mut u8];
    let arguments = launch_arguments("mixed", &abi, &buffers, &[-7, 42]).unwrap();
    assert_eq!(
        arguments,
        [
            LaunchArgument::Scalar(ScalarArgument::I32(-7)),
            LaunchArgument::Pointer(0x1234_5678),
            LaunchArgument::Scalar(ScalarArgument::I32(42)),
            LaunchArgument::Pointer(usize::MAX),
        ]
    );
    assert_eq!(std::mem::size_of::<usize>(), std::mem::size_of::<*mut u8>());
    assert_eq!(std::mem::size_of::<i32>(), 4);
}

#[test]
fn scalar_arguments_keep_their_descriptor_width_and_representation() {
    let cases = [
        (DType::Bool, 1, ScalarArgument::Bool(1)),
        (DType::Int8, -8, ScalarArgument::I8(-8)),
        (DType::UInt8, 8, ScalarArgument::U8(8)),
        (DType::Int16, -16, ScalarArgument::I16(-16)),
        (DType::UInt16, 16, ScalarArgument::U16(16)),
        (DType::Int32, -32, ScalarArgument::I32(-32)),
        (DType::UInt32, 32, ScalarArgument::U32(32)),
        (DType::Int64, i64::MIN, ScalarArgument::I64(i64::MIN)),
        (DType::UInt64, i64::MAX, ScalarArgument::U64(i64::MAX as u64)),
        (DType::Index, -64, ScalarArgument::I64(-64)),
        (DType::Float32, 42, ScalarArgument::F32(42.0f32.to_bits())),
    ];
    for (slot, (dtype, value, expected)) in cases.into_iter().enumerate() {
        let abi = [typed_scalar(slot, dtype, "value")];
        assert_eq!(launch_arguments("native", &abi, &[], &[value]).unwrap(), [LaunchArgument::Scalar(expected)]);
    }
}

#[test]
fn scalar_arguments_reject_negative_unsigned_and_narrowing_values() {
    let cases = [
        (DType::Bool, 2),
        (DType::Int8, i64::from(i8::MAX) + 1),
        (DType::UInt8, -1),
        (DType::Int16, i64::from(i16::MIN) - 1),
        (DType::UInt16, i64::from(u16::MAX) + 1),
        (DType::UInt32, i64::from(u32::MAX) + 1),
        (DType::UInt64, -1),
        (DType::Float32, 16_777_217),
        (DType::Float32, i64::MAX),
    ];
    for (dtype, value) in cases {
        let error = launch_arguments("narrow", &[typed_scalar(0, dtype, "value")], &[], &[value])
            .expect_err("invalid or narrowing scalar");
        assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
    }
}

#[test]
fn repeated_argument_construction_owns_fresh_values() {
    let abi = [storage(0), scalar(1, "n")];
    let first = launch_arguments("fresh", &abi, &[0x1000usize as *mut u8], &[1]).unwrap();
    let second = launch_arguments("fresh", &abi, &[0x2000usize as *mut u8], &[2]).unwrap();
    assert_eq!(first, [LaunchArgument::Pointer(0x1000), LaunchArgument::Scalar(ScalarArgument::I32(1))]);
    assert_eq!(second, [LaunchArgument::Pointer(0x2000), LaunchArgument::Scalar(ScalarArgument::I32(2))]);
}

#[test_case(&[], &[]; "missing buffer and scalar")]
#[test_case(&[0x1000usize as *mut u8], &[]; "missing scalar")]
#[test_case(&[], &[1]; "missing buffer")]
#[test_case(&[0x1000usize as *mut u8, 0x2000usize as *mut u8], &[1]; "extra buffer")]
#[test_case(&[0x1000usize as *mut u8], &[1, 2]; "extra scalar")]
fn argument_arity_is_checked(buffers: &[*mut u8], vals: &[i64]) {
    let error =
        launch_arguments("arity", &[storage(0), scalar(1, "n")], buffers, vals).expect_err("wrong argument count");
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test]
fn compiled_specs_preserve_native_ascend_scalar_descriptors() {
    let abi = vec![typed_scalar(0, DType::UInt16, "n")];
    let compiled = crate::device::CompiledSpec::from_bytes_for_device(
        "native".into(),
        vec![1],
        svod_ir::UOp::sink(vec![]),
        abi.clone(),
        &svod_dtype::DeviceSpec::Ascend { device_id: 0 },
    )
    .unwrap();
    assert_eq!(compiled.abi, abi);
    assert_eq!(compiled.var_names, ["n"]);
}

#[test_case(i64::from(i32::MAX) + 1)]
#[test_case(i64::from(i32::MIN) - 1)]
fn scalar_values_are_not_truncated(value: i64) {
    let error = launch_arguments("wide", &[scalar(0, "n")], &[], &[value]).expect_err("out of i32 range");
    assert!(matches!(error, crate::Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test_case(None, None, Some(1); "defaults")]
#[test_case(Some([40, 1, 1]), None, Some(40); "one dimensional blocks")]
#[test_case(Some([40, 1, 1]), Some([1, 1, 1]), Some(40); "unit local size")]
#[test_case(Some([0, 1, 1]), None, None; "empty grid")]
#[test_case(Some([1, 2, 1]), None, None; "two dimensional grid")]
#[test_case(Some([1, 1, 2]), None, None; "three dimensional grid")]
#[test_case(Some([1, 1, 1]), Some([2, 1, 1]), None; "local work group")]
#[test_case(Some([65_535, 1, 1]), None, Some(65_535); "maximum block count")]
#[test_case(Some([65_536, 1, 1]), None, None; "block count above device ceiling")]
#[test_case(Some([(u32::MAX as usize) + 1, 1, 1]), None, None; "block count overflow")]
fn launch_geometry_is_explicitly_one_dimensional(
    global: Option<[usize; 3]>,
    local: Option<[usize; 3]>,
    expected: Option<u32>,
) {
    assert_eq!(block_count("geometry", global, local).ok(), expected);
}
