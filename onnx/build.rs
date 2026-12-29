use std::path::Path;

include!("src/skip_lists.rs");

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let proto_dir = Path::new(&manifest_dir).join("proto");
    let mut config = prost_build::Config::new();
    // Decode raw_data as bytes::Bytes (zero-copy sub-slice of the input buffer).
    // This enables computing byte offsets into the original file for DISK-backed weight loading.
    config.bytes([".onnx.TensorProto.raw_data"]);
    config.compile_protos(&[proto_dir.join("onnx.proto")], &[&proto_dir]).unwrap();
    generate_node_tests();
    generate_light_tests();
}

/// Generate a Clang, LLVM, and availability-gated AMD and CUDA test module for each case.
fn write_backend_test(code: &mut String, fn_name: &str, ignored: bool, helper_call: &str) {
    let attr = if ignored { "#[ignore]\n        " } else { "" };
    code.push_str(&format!(
        "\
mod {fn_name} {{
    use super::*;

    #[test]
    {attr}fn clang() {{
        ::svod_schedule::testing::setup_test_tracing();
        let config = svod_tensor::PrepareConfig::for_cpu_backend(svod_tensor::CpuBackend::Clang);
        {helper_call}
    }}

    #[test]
    {attr}fn llvm() {{
        ::svod_schedule::testing::setup_test_tracing();
        let config = svod_tensor::PrepareConfig::for_cpu_backend(svod_tensor::CpuBackend::Llvm);
        {helper_call}
    }}

    #[test]
    {attr}fn amd() {{
        ::svod_schedule::testing::setup_test_tracing();
        let Some(config) = svod_tensor::PrepareConfig::for_amd_if_available() else {{
            eprintln!(\"AMD ONNX variant skipped: no active supported AMD device\");
            return;
        }};
        {helper_call}
    }}

    #[test]
    {attr}fn cuda() {{
        ::svod_schedule::testing::setup_test_tracing();
        let Some(config) = svod_tensor::PrepareConfig::for_cuda_if_available() else {{
            eprintln!(\"CUDA ONNX variant skipped: no active CUDA device\");
            return;
        }};
        {helper_call}
    }}
}}

"
    ));
}

/// Resolve the ONNX backend test data root.
/// Prefers `ONNX_TEST_DATA` env var (set by Nix), falls back to the git submodule.
fn onnx_test_data_dir() -> Option<std::path::PathBuf> {
    println!("cargo:rerun-if-env-changed=ONNX_TEST_DATA");
    if let Ok(dir) = std::env::var("ONNX_TEST_DATA") {
        let p = Path::new(&dir).to_path_buf();
        if p.exists() {
            return Some(p);
        }
    }
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest_dir).join("../submodules/onnx/onnx/backend/test/data");
    if p.exists() { Some(p) } else { None }
}

fn generate_node_tests() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/skip_lists.rs");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let out_path = Path::new(&out_dir).join("onnx_node_tests.rs");

    let Some(test_data) = onnx_test_data_dir() else {
        std::fs::write(&out_path, "// ONNX test data not found\n").unwrap();
        return;
    };
    let node_dir = test_data.join("node");
    if !node_dir.exists() {
        std::fs::write(&out_path, "// ONNX node test data not found\n").unwrap();
        return;
    }
    let node_dir_str = node_dir.display();

    let mut test_names: Vec<String> = std::fs::read_dir(&node_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    test_names.sort();

    let mut code = String::new();
    for name in &test_names {
        let ignored = should_skip_node_test(name);
        let helper_call = format!("run_onnx_node_test(\"{node_dir_str}/{name}\", &config);");
        write_backend_test(&mut code, name, ignored, &helper_call);
    }

    std::fs::write(&out_path, code).unwrap();
}

fn generate_light_tests() {
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let out_path = Path::new(&out_dir).join("onnx_light_tests.rs");

    let Some(test_data) = onnx_test_data_dir() else {
        std::fs::write(&out_path, "// ONNX test data not found\n").unwrap();
        return;
    };
    let light_dir = test_data.join("light");
    if !light_dir.exists() {
        std::fs::write(&out_path, "// ONNX light test data not found\n").unwrap();
        return;
    }
    let light_dir_str = light_dir.display();

    let mut models: Vec<String> = std::fs::read_dir(&light_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.strip_suffix(".onnx").map(String::from)
        })
        .collect();
    models.sort();

    let mut code = String::new();
    for name in &models {
        let ignored = SKIP_LIGHT.contains(&name.as_str());
        let helper_call = format!(
            "run_onnx_light_test(\
             \"{light_dir_str}/{name}.onnx\", \
             \"{light_dir_str}/{name}_output_0.pb\", &config);"
        );
        write_backend_test(&mut code, name, ignored, &helper_call);
    }

    std::fs::write(&out_path, code).unwrap();
}
