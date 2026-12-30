//! Reusable ONNX backend test discovery and execution helpers shared between
//! `svod-onnx`'s own tests and `svod-conformance`'s pluggable backend ONNX runner.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use prost::Message;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_tensor::{PrepareConfig, Tensor};

use crate::importer::OnnxImporter;
use crate::parser::onnx::{GraphProto, ModelProto, TensorProto, ValueInfoProto, tensor_proto, type_proto};
use crate::registry::{convert_onnx_dtype, tensor_from_proto_ext};

pub use crate::skip_lists::{SKIP_LIGHT, should_skip_node_test};

/// Execution configuration for running an ONNX backend test case against a target device.
pub struct OnnxRunConfig<'a> {
    pub device: DeviceSpec,
    pub prepare_config: &'a PrepareConfig,
    /// When `Some`, cases requiring a scalar dtype outside this set return
    /// [`OnnxOutcome::UnsupportedDType`]. When `None`, falls back to checking
    /// `Float64` storage support via `svod_tensor::device_supports_storage_dtype`.
    pub supported_dtypes: Option<&'a HashSet<ScalarDType>>,
    /// Optional per-dtype absolute tolerance override (widened via `.max` over
    /// standard ONNX tolerances so fp16-native NPUs can relax f32 tolerances
    /// without loosening exact f32 backends).
    pub atol: Option<fn(&DType) -> f32>,
    /// Optional per-dtype relative tolerance override (widened via `.max` over
    /// standard ONNX tolerances).
    pub rtol: Option<fn(&DType) -> f32>,
}

/// Discovered ONNX `node/` backend test case directory.
#[derive(Debug, Clone)]
pub struct OnnxNodeCase {
    pub name: String,
    pub dir: PathBuf,
    pub skipped_by_importer: bool,
}

/// Discovered ONNX `light/` end-to-end model test case.
#[derive(Debug, Clone)]
pub struct OnnxLightCase {
    pub name: String,
    pub model_path: PathBuf,
    pub output_pb_path: PathBuf,
    pub skipped_by_importer: bool,
}

/// Result of running a single ONNX backend test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxOutcome {
    Passed,
    UnsupportedDType(ScalarDType),
    UnsupportedOnnxDType(i32),
}

/// Discover the ONNX backend test data directory (`node/` and `light/`).
///
/// Checks `ONNX_TEST_DATA` first, then `<workspace>/submodules/onnx/onnx/backend/test/data`
/// relative to `CARGO_MANIFEST_DIR` or any ancestor of the current working directory.
pub fn discover_onnx_test_data() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("ONNX_TEST_DATA") {
        let p = PathBuf::from(dir);
        if p.exists() {
            return Some(p);
        }
    }
    let from_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../submodules/onnx/onnx/backend/test/data");
    if from_manifest.exists() {
        return Some(from_manifest);
    }
    if let Ok(mut cwd) = std::env::current_dir() {
        loop {
            let candidate = cwd.join("submodules/onnx/onnx/backend/test/data");
            if candidate.exists() {
                return Some(candidate);
            }
            if !cwd.pop() {
                break;
            }
        }
    }
    None
}

/// Discover all ONNX `node/` test cases under `data_dir/node`, sorted by name.
pub fn discover_node_cases(data_dir: &Path) -> std::io::Result<Vec<OnnxNodeCase>> {
    let node_dir = data_dir.join("node");
    if !node_dir.exists() {
        return Ok(Vec::new());
    }
    let mut cases: Vec<OnnxNodeCase> = std::fs::read_dir(&node_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            let skipped_by_importer = should_skip_node_test(&name);
            OnnxNodeCase { name, dir: e.path(), skipped_by_importer }
        })
        .collect();
    cases.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(cases)
}

/// Discover all ONNX `light/` model test cases under `data_dir/light`, sorted by name.
pub fn discover_light_cases(data_dir: &Path) -> std::io::Result<Vec<OnnxLightCase>> {
    let light_dir = data_dir.join("light");
    if !light_dir.exists() {
        return Ok(Vec::new());
    }
    let mut cases: Vec<OnnxLightCase> = std::fs::read_dir(&light_dir)?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let file_name = e.file_name().to_string_lossy().to_string();
            let stem = file_name.strip_suffix(".onnx")?.to_string();
            let model_path = e.path();
            let output_pb_path = light_dir.join(format!("{stem}_output_0.pb"));
            let skipped_by_importer = SKIP_LIGHT.contains(&stem.as_str());
            Some(OnnxLightCase { name: stem, model_path, output_pb_path, skipped_by_importer })
        })
        .collect();
    cases.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(cases)
}

fn record_onnx_dtype(elem_type: i32, out: &mut HashSet<ScalarDType>) -> Result<(), i32> {
    if elem_type == tensor_proto::DataType::Undefined as i32 {
        return Ok(());
    }
    let dt = convert_onnx_dtype(elem_type).map_err(|_| elem_type)?;
    out.insert(dt.base());
    Ok(())
}

fn record_sparse_tensor_dtypes(
    sparse: &crate::parser::onnx::SparseTensorProto,
    out: &mut HashSet<ScalarDType>,
) -> Result<(), i32> {
    if let Some(values) = sparse.values.as_ref() {
        record_onnx_dtype(values.data_type, out)?;
    }
    if let Some(indices) = sparse.indices.as_ref() {
        record_onnx_dtype(indices.data_type, out)?;
    }
    Ok(())
}

fn collect_graph_dtypes(graph: &GraphProto, out: &mut HashSet<ScalarDType>) -> Result<(), i32> {
    let record_value_info = |info: &ValueInfoProto, out: &mut HashSet<ScalarDType>| -> Result<(), i32> {
        if let Some(type_proto::Value::TensorType(tensor)) = info.r#type.as_ref().and_then(|ty| ty.value.as_ref()) {
            record_onnx_dtype(tensor.elem_type, out)?;
        }
        Ok(())
    };

    for info in graph.input.iter().chain(&graph.output).chain(&graph.value_info) {
        record_value_info(info, out)?;
    }
    for init in &graph.initializer {
        record_onnx_dtype(init.data_type, out)?;
    }
    for sparse in &graph.sparse_initializer {
        record_sparse_tensor_dtypes(sparse, out)?;
    }
    for node in &graph.node {
        let mut has_value_attr = false;
        for attr in &node.attribute {
            if attr.name == "value" {
                has_value_attr = true;
            }
            if let Some(tensor) = attr.t.as_ref() {
                record_onnx_dtype(tensor.data_type, out)?;
            }
            for tensor in &attr.tensors {
                record_onnx_dtype(tensor.data_type, out)?;
            }
            if let Some(sparse) = attr.sparse_tensor.as_ref() {
                record_sparse_tensor_dtypes(sparse, out)?;
            }
            for sparse in &attr.sparse_tensors {
                record_sparse_tensor_dtypes(sparse, out)?;
            }
            if matches!(attr.name.as_str(), "to" | "dtype" | "output_dtype" | "output_datatype") && attr.i != 0 {
                record_onnx_dtype(attr.i as i32, out)?;
            }
            if node.op_type == "Constant" {
                match attr.name.as_str() {
                    "value_float" | "value_floats" => {
                        out.insert(ScalarDType::Float32);
                    }
                    "value_int" | "value_ints" => {
                        out.insert(ScalarDType::Int64);
                    }
                    "value_string" | "value_strings" => {
                        return Err(tensor_proto::DataType::String as i32);
                    }
                    _ => {}
                }
            }
            if let Some(type_proto::Value::TensorType(tensor)) = attr.tp.as_ref().and_then(|ty| ty.value.as_ref()) {
                record_onnx_dtype(tensor.elem_type, out)?;
            }
            if let Some(sub) = attr.g.as_ref() {
                collect_graph_dtypes(sub, out)?;
            }
            for sub in &attr.graphs {
                collect_graph_dtypes(sub, out)?;
            }
        }
        if node.op_type == "ConstantOfShape" && !has_value_attr {
            out.insert(ScalarDType::Float32);
        }
    }
    Ok(())
}

/// Inspect every tensor dtype referenced anywhere in `model` (graph I/O,
/// value_info, initializers, constant tensor attributes, `Cast`/`EyeLike`
/// `to`/`dtype` attributes, type attributes, and subgraphs).
///
/// Returns `Err(onnx_elem_type)` if the model references an ONNX dtype not
/// supported by Svod (e.g. `STRING`, `COMPLEX64`, `INT4`).
pub fn graph_required_dtypes(model: &ModelProto) -> Result<HashSet<ScalarDType>, i32> {
    let mut dtypes = HashSet::new();
    if let Some(graph) = model.graph.as_ref() {
        collect_graph_dtypes(graph, &mut dtypes)?;
    }
    Ok(dtypes)
}

/// Decode `model_path` and return [`graph_required_dtypes`].
pub fn model_required_dtypes_from_file(model_path: &Path) -> Result<Result<HashSet<ScalarDType>, i32>, String> {
    let bytes = std::fs::read(model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model =
        ModelProto::decode(bytes.as_slice()).map_err(|e| format!("failed to decode {}: {e}", model_path.display()))?;
    Ok(graph_required_dtypes(&model))
}

fn check_model_dtypes(model: &ModelProto, cfg: &OnnxRunConfig<'_>) -> Option<OnnxOutcome> {
    let required = match graph_required_dtypes(model) {
        Ok(set) => set,
        Err(raw_dt) => return Some(OnnxOutcome::UnsupportedOnnxDType(raw_dt)),
    };
    if let Some(supported) = cfg.supported_dtypes {
        if let Some(&missing) = required.iter().find(|dt| !supported.contains(dt)) {
            return Some(OnnxOutcome::UnsupportedDType(missing));
        }
    } else if required.contains(&ScalarDType::Float64)
        && !svod_tensor::device_supports_storage_dtype(&cfg.device, ScalarDType::Float64)
    {
        return Some(OnnxOutcome::UnsupportedDType(ScalarDType::Float64));
    }
    None
}

fn check_float_close<T>(actual: &Tensor, expected: &Tensor, label: &str, rtol: f64, atol: f64) -> Result<(), String>
where
    T: svod_dtype::ext::HasDType + Copy + Default + Into<f64>,
{
    let a_shape = actual.shape().map_err(|e| format!("Output '{label}': actual shape failed: {e}"))?;
    let e_shape = expected.shape().map_err(|e| format!("Output '{label}': expected shape failed: {e}"))?;
    if a_shape != e_shape {
        return Err(format!("Shape mismatch on output '{label}': actual={a_shape:?}, expected={e_shape:?}"));
    }
    let a = actual.as_vec::<T>().map_err(|e| format!("Output '{label}': actual as_vec failed: {e}"))?;
    let e = expected.as_vec::<T>().map_err(|e| format!("Output '{label}': expected as_vec failed: {e}"))?;
    for (idx, (av, ev)) in a.iter().zip(e.iter()).enumerate() {
        let av: f64 = (*av).into();
        let ev: f64 = (*ev).into();
        if av.is_nan() && ev.is_nan() {
            continue;
        }
        if av == ev {
            continue;
        }
        let diff = (av - ev).abs();
        let tol = atol + rtol * ev.abs();
        if diff > tol {
            return Err(format!(
                "Output '{label}' element {idx}: actual={av}, expected={ev}, diff={diff}, tol={tol} (rtol={rtol}, atol={atol})"
            ));
        }
    }
    Ok(())
}

fn check_int_exact<T>(actual: &Tensor, expected: &Tensor, label: &str) -> Result<(), String>
where
    T: svod_dtype::ext::HasDType + Copy + Default + PartialEq + std::fmt::Debug,
{
    let a_shape = actual.shape().map_err(|e| format!("Output '{label}': actual shape failed: {e}"))?;
    let e_shape = expected.shape().map_err(|e| format!("Output '{label}': expected shape failed: {e}"))?;
    if a_shape != e_shape {
        return Err(format!("Shape mismatch on output '{label}': actual={a_shape:?}, expected={e_shape:?}"));
    }
    let a = actual.as_vec::<T>().map_err(|e| format!("Output '{label}': actual as_vec failed: {e}"))?;
    let e = expected.as_vec::<T>().map_err(|e| format!("Output '{label}': expected as_vec failed: {e}"))?;
    if a != e {
        return Err(format!("Value mismatch on output '{label}': actual={a:?}, expected={e:?}"));
    }
    Ok(())
}

fn effective_tolerances(dtype: &DType, base_rtol: f64, base_atol: f64, cfg: &OnnxRunConfig<'_>) -> (f64, f64) {
    let rtol = cfg.rtol.map_or(base_rtol, |f| base_rtol.max(f64::from(f(dtype))));
    let atol = cfg.atol.map_or(base_atol, |f| base_atol.max(f64::from(f(dtype))));
    (rtol, atol)
}

fn compare_tensors(actual: &Tensor, expected: &Tensor, label: &str, cfg: &OnnxRunConfig<'_>) -> Result<(), String> {
    let expected_dtype = expected.dtype();

    let actual_cast;
    let actual: &Tensor = if actual.dtype() != expected_dtype {
        actual_cast = actual.cast(expected_dtype.clone());
        actual_cast
            .realize_with(cfg.prepare_config)
            .map_err(|e| format!("Output '{label}': realize after cast failed: {e}"))?;
        &actual_cast
    } else {
        actual
    };

    match expected_dtype.base() {
        ScalarDType::Float32 => {
            let (rtol, atol) = effective_tolerances(&expected_dtype, 1e-3, 1e-7, cfg);
            check_float_close::<f32>(actual, expected, label, rtol, atol)
        }
        ScalarDType::Float64 => {
            let (rtol, atol) = effective_tolerances(&expected_dtype, 1e-3, 1e-7, cfg);
            check_float_close::<f64>(actual, expected, label, rtol, atol)
        }
        ScalarDType::Float16 | ScalarDType::BFloat16 | ScalarDType::FP8E4M3 | ScalarDType::FP8E5M2 => {
            let (rtol, atol) = effective_tolerances(&expected_dtype, 1e-2, 1e-3, cfg);
            let f32_dtype = DType::Scalar(ScalarDType::Float32);
            let cpu_cfg = PrepareConfig::default();
            let a_cpu = actual.to(DeviceSpec::cpu()).cast(f32_dtype.clone());
            a_cpu.realize_with(&cpu_cfg).map_err(|e| format!("Output '{label}': cast actual to f32 failed: {e}"))?;
            let e_cpu = expected.to(DeviceSpec::cpu()).cast(f32_dtype);
            e_cpu.realize_with(&cpu_cfg).map_err(|e| format!("Output '{label}': cast expected to f32 failed: {e}"))?;
            check_float_close::<f32>(&a_cpu, &e_cpu, label, rtol, atol)
        }
        ScalarDType::Int8 => check_int_exact::<i8>(actual, expected, label),
        ScalarDType::Int16 => check_int_exact::<i16>(actual, expected, label),
        ScalarDType::Int32 => check_int_exact::<i32>(actual, expected, label),
        ScalarDType::Int64 => check_int_exact::<i64>(actual, expected, label),
        ScalarDType::UInt8 => check_int_exact::<u8>(actual, expected, label),
        ScalarDType::UInt16 => check_int_exact::<u16>(actual, expected, label),
        ScalarDType::UInt32 => check_int_exact::<u32>(actual, expected, label),
        ScalarDType::UInt64 => check_int_exact::<u64>(actual, expected, label),
        ScalarDType::Bool => check_int_exact::<bool>(actual, expected, label),
        other => Err(format!("Output '{label}': unsupported dtype for comparison: {other:?}")),
    }
}

fn sorted_dirs(parent: &Path, prefix: &str) -> Result<Vec<PathBuf>, String> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(parent)
        .map_err(|e| format!("read_dir {} failed: {e}", parent.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_type().map(|ft| ft.is_dir()).unwrap_or(false) && e.file_name().to_string_lossy().starts_with(prefix)
        })
        .map(|e| e.path())
        .collect();
    entries.sort();
    Ok(entries)
}

/// Run a single ONNX `node/` test case against `cfg.device` / `cfg.prepare_config`.
pub fn run_node_case(case: &OnnxNodeCase, cfg: &OnnxRunConfig<'_>) -> Result<OnnxOutcome, String> {
    let test_name = &case.name;
    let model_bytes = std::fs::read(case.dir.join("model.onnx"))
        .map_err(|e| format!("{test_name}: failed to read model.onnx: {e}"))?;
    let model =
        ModelProto::decode(model_bytes.as_slice()).map_err(|e| format!("{test_name}: failed to decode model: {e}"))?;
    if let Some(outcome) = check_model_dtypes(&model, cfg) {
        return Ok(outcome);
    }

    let proto_graph = model.graph.as_ref().ok_or_else(|| format!("{test_name}: model has no graph"))?;
    let input_names: Vec<String> = proto_graph.input.iter().map(|i| i.name.clone()).collect();
    let output_names: Vec<String> = proto_graph.output.iter().map(|o| o.name.clone()).collect();

    let importer = OnnxImporter::new();
    let sets = sorted_dirs(&case.dir, "test_data_set_")?;

    svod_dtype::default_device::with_default_device(cfg.device, || {
        for set_dir in sets {
            let set_name = set_dir.file_name().unwrap_or_default().to_string_lossy();

            let mut inputs = HashMap::new();
            for (i, name) in input_names.iter().enumerate() {
                let pb_path = set_dir.join(format!("input_{i}.pb"));
                if !pb_path.exists() {
                    break;
                }
                let pb_bytes = std::fs::read(&pb_path)
                    .map_err(|e| format!("{test_name}/{set_name}: failed to read input_{i}.pb: {e}"))?;
                let tensor_proto = TensorProto::decode(pb_bytes.as_slice())
                    .map_err(|e| format!("{test_name}/{set_name}: failed to decode input_{i}.pb: {e}"))?;
                let tensor = tensor_from_proto_ext(&tensor_proto, None)
                    .map_err(|e| format!("{test_name}/{set_name}: input '{name}': {e}"))?;
                inputs.insert(name.clone(), tensor);
            }

            let result = importer
                .import_model_with_inputs(model.clone(), inputs, &[])
                .map_err(|e| format!("{test_name}/{set_name}: import failed: {e}"))?;

            for (i, name) in output_names.iter().enumerate() {
                let pb_path = set_dir.join(format!("output_{i}.pb"));
                if !pb_path.exists() {
                    break;
                }
                let pb_bytes = std::fs::read(&pb_path)
                    .map_err(|e| format!("{test_name}/{set_name}: failed to read output_{i}.pb: {e}"))?;
                let tensor_proto = TensorProto::decode(pb_bytes.as_slice())
                    .map_err(|e| format!("{test_name}/{set_name}: failed to decode output_{i}.pb: {e}"))?;
                let expected = tensor_from_proto_ext(&tensor_proto, None)
                    .map_err(|e| format!("{test_name}/{set_name}: expected output '{name}': {e}"))?;
                let actual = result
                    .outputs
                    .get(name)
                    .ok_or_else(|| format!("{test_name}/{set_name}: missing output '{name}'"))?
                    .clone();
                actual
                    .realize_with(cfg.prepare_config)
                    .map_err(|e| format!("{test_name}/{set_name}: realize failed: {e}"))?;
                compare_tensors(&actual, &expected, &format!("{test_name}/{set_name}:{name}"), cfg)?;
            }
        }
        Ok(OnnxOutcome::Passed)
    })
}

/// Run a single ONNX `light/` end-to-end model test case against `cfg.device` / `cfg.prepare_config`.
pub fn run_light_case(case: &OnnxLightCase, cfg: &OnnxRunConfig<'_>) -> Result<OnnxOutcome, String> {
    let test_name = &case.name;
    let model_bytes = std::fs::read(&case.model_path)
        .map_err(|e| format!("{test_name}: failed to read {}: {e}", case.model_path.display()))?;
    let model =
        ModelProto::decode(model_bytes.as_slice()).map_err(|e| format!("{test_name}: failed to decode model: {e}"))?;
    if let Some(outcome) = check_model_dtypes(&model, cfg) {
        return Ok(outcome);
    }

    svod_dtype::default_device::with_default_device(cfg.device, || {
        let mut importer = OnnxImporter::new();
        let result = importer.import(&case.model_path, &[]).map_err(|e| format!("{test_name}: import failed: {e}"))?;

        for (name, input_tensor) in &result.inputs {
            let shape = input_tensor.dims().map_err(|e| format!("{test_name}: input '{name}' shape: {e}"))?;
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
            let bytes: &[u8] = bytemuck::cast_slice(&data);
            let real_tensor = Tensor::from_raw_bytes(bytes, &shape, DType::Scalar(ScalarDType::Float32))
                .map_err(|e| format!("{test_name}: input '{name}': {e}"))?;
            input_tensor.assign(&real_tensor);
        }

        let outputs: Vec<(String, Tensor)> = result.outputs.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        Tensor::realize_batch_with(outputs.iter().map(|(_, t)| t), cfg.prepare_config)
            .map_err(|e| format!("{test_name}: realize failed: {e}"))?;

        let output_name = result.outputs.keys().next().ok_or_else(|| format!("{test_name}: no outputs"))?.clone();
        let pb_bytes = std::fs::read(&case.output_pb_path)
            .map_err(|e| format!("{test_name}: failed to read expected output: {e}"))?;
        let tensor_proto = TensorProto::decode(pb_bytes.as_slice())
            .map_err(|e| format!("{test_name}: failed to decode expected output: {e}"))?;
        let expected = tensor_from_proto_ext(&tensor_proto, None)
            .map_err(|e| format!("{test_name}: expected output conversion: {e}"))?;

        let actual = outputs
            .iter()
            .find(|(k, _)| *k == output_name)
            .ok_or_else(|| format!("{test_name}: missing output '{output_name}'"))?
            .1
            .clone();
        compare_tensors(&actual, &expected, test_name, cfg)?;
        Ok(OnnxOutcome::Passed)
    })
}
