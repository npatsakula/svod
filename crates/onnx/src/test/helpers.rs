use std::path::Path;

pub(crate) use crate::parser::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, StringStringEntryProto, TensorProto, ValueInfoProto,
    tensor_proto,
};
pub(crate) use crate::registry::*;
pub(crate) use svod_cpu::CpuBackend;
pub(crate) use svod_dtype::{DType, ScalarDType};
pub(crate) use svod_tensor::{PrepareConfig, Tensor};

use crate::conformance::{OnnxLightCase, OnnxNodeCase, OnnxOutcome, OnnxRunConfig, run_light_case, run_node_case};

macro_rules! codegen_tests {
    () => {};
    ($(#[$meta:meta])* fn $name:ident($config:ident) $body:block $($rest:tt)*) => {
        mod $name {
            #[allow(unused_imports)]
            use super::*;

            #[test]
            $(#[$meta])*
            fn clang() {
                ::svod_schedule::testing::setup_test_tracing();
                ::svod_dtype::default_device::with_default_device(::svod_dtype::DeviceSpec::cpu(), || {
                    let $config = ::svod_tensor::PrepareConfig::for_cpu_backend(crate::test::helpers::CpuBackend::Clang);
                    $body
                });
            }

            #[test]
            $(#[$meta])*
            fn llvm() {
                ::svod_schedule::testing::setup_test_tracing();
                ::svod_dtype::default_device::with_default_device(::svod_dtype::DeviceSpec::cpu(), || {
                    let $config = ::svod_tensor::PrepareConfig::for_cpu_backend(crate::test::helpers::CpuBackend::Llvm);
                    $body
                });
            }
        }
        crate::test::helpers::codegen_tests!($($rest)*);
    };
}

pub(crate) use codegen_tests;

pub(crate) fn make_attr_int(name: &str, val: i64) -> AttributeProto {
    AttributeProto { name: name.to_string(), i: val, ..Default::default() }
}

pub(crate) fn make_attr_ints(name: &str, vals: &[i64]) -> AttributeProto {
    AttributeProto { name: name.to_string(), ints: vals.to_vec(), ..Default::default() }
}

pub(crate) fn make_attr_float(name: &str, val: f32) -> AttributeProto {
    AttributeProto { name: name.to_string(), f: val, ..Default::default() }
}

pub(crate) fn make_attr_string(name: &str, val: &str) -> AttributeProto {
    AttributeProto { name: name.to_string(), s: val.as_bytes().to_vec(), ..Default::default() }
}

pub(crate) fn make_attr_floats(name: &str, vals: &[f32]) -> AttributeProto {
    AttributeProto { name: name.to_string(), floats: vals.to_vec(), ..Default::default() }
}

pub(crate) fn make_attr_tensor(name: &str, tensor: TensorProto) -> AttributeProto {
    AttributeProto { name: name.to_string(), t: Some(tensor), ..Default::default() }
}

pub(crate) fn make_attr_graph(name: &str, graph: GraphProto) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 5, // GRAPH
        g: Some(graph),
        ..Default::default()
    }
}

pub(crate) fn make_graph(
    nodes: Vec<NodeProto>,
    inputs: Vec<&str>,
    outputs: Vec<&str>,
    initializers: Vec<TensorProto>,
) -> GraphProto {
    GraphProto {
        node: nodes,
        input: inputs.iter().map(|n| ValueInfoProto { name: n.to_string(), ..Default::default() }).collect(),
        output: outputs.iter().map(|n| ValueInfoProto { name: n.to_string(), ..Default::default() }).collect(),
        initializer: initializers,
        ..Default::default()
    }
}

pub(crate) fn make_tensor_proto(raw_data: Vec<u8>, dims: Vec<i64>, dtype: i32) -> TensorProto {
    TensorProto { data_type: dtype, dims, raw_data: raw_data.into(), ..Default::default() }
}

fn make_initializer(name: &str, data_type: i32, dims: Vec<i64>, raw_data: Vec<u8>) -> (ValueInfoProto, TensorProto) {
    let input = ValueInfoProto { name: name.to_string(), ..Default::default() };
    let init = TensorProto { name: name.to_string(), data_type, dims, raw_data: raw_data.into(), ..Default::default() };
    (input, init)
}

pub(crate) fn make_minimal_model() -> ModelProto {
    let (input, init) = make_initializer(
        "input",
        tensor_proto::DataType::Float as i32,
        vec![3],
        [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let node = NodeProto {
        op_type: "Identity".to_string(),
        input: vec!["input".to_string()],
        output: vec!["output".to_string()],
        ..Default::default()
    };

    ModelProto {
        graph: Some(GraphProto {
            name: "test_graph".to_string(),
            input: vec![input],
            output: vec![ValueInfoProto { name: "output".to_string(), ..Default::default() }],
            initializer: vec![init],
            node: vec![node],
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub(crate) fn make_multi_output_model() -> ModelProto {
    let (input, init) = make_initializer(
        "input",
        tensor_proto::DataType::Float as i32,
        vec![3],
        [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let node1 = NodeProto {
        op_type: "Identity".to_string(),
        input: vec!["input".to_string()],
        output: vec!["out1".to_string()],
        ..Default::default()
    };
    let node2 = NodeProto {
        op_type: "Identity".to_string(),
        input: vec!["input".to_string()],
        output: vec!["out2".to_string()],
        ..Default::default()
    };

    ModelProto {
        graph: Some(GraphProto {
            name: "multi_output_test".to_string(),
            input: vec![input],
            output: ["out1", "out2"]
                .iter()
                .map(|n| ValueInfoProto { name: n.to_string(), ..Default::default() })
                .collect(),
            initializer: vec![init],
            node: vec![node1, node2],
            ..Default::default()
        }),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// ONNX light & node conformance test wrappers (delegating to `crate::conformance`)
// ---------------------------------------------------------------------------

pub(crate) fn run_onnx_light_test(model_path: &str, output_pb_path: &str, config: &PrepareConfig) {
    let model_path = Path::new(model_path);
    let name = model_path.file_stem().unwrap().to_string_lossy().into_owned();
    let case = OnnxLightCase {
        name,
        model_path: model_path.to_path_buf(),
        output_pb_path: Path::new(output_pb_path).to_path_buf(),
        skipped_by_importer: false,
    };
    let run_cfg = OnnxRunConfig {
        device: svod_tensor::default_device(),
        prepare_config: config,
        supported_dtypes: None,
        atol: None,
        rtol: None,
    };
    if let Err(err) = run_light_case(&case, &run_cfg) {
        panic!("{err}");
    }
}

pub(crate) fn run_onnx_node_test(test_dir: &str, config: &PrepareConfig) {
    let test_dir = Path::new(test_dir);
    let name = test_dir.file_name().unwrap().to_string_lossy().into_owned();
    let case = OnnxNodeCase { name: name.clone(), dir: test_dir.to_path_buf(), skipped_by_importer: false };
    let device = svod_tensor::default_device();
    let run_cfg = OnnxRunConfig { device, prepare_config: config, supported_dtypes: None, atol: None, rtol: None };
    match run_node_case(&case, &run_cfg) {
        Ok(OnnxOutcome::Passed) => {}
        Ok(OnnxOutcome::UnsupportedDType(dt)) => {
            eprintln!("{name}: skipped, {device:?} does not support {dt:?} storage");
        }
        Ok(OnnxOutcome::UnsupportedOnnxDType(raw)) => {
            eprintln!("{name}: skipped, unsupported ONNX dtype {raw}");
        }
        Err(err) => panic!("{err}"),
    }
}
