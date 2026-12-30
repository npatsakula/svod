// Canonical ONNX backend test skip lists shared between `onnx/build.rs` and
// `svod_onnx::conformance` so compile-time and runtime runners never drift.

pub const SKIP_LIGHT: &[&str] = &[];

pub fn should_skip_node_test(name: &str) -> bool {
    const SKIP_PREFIXES: &[&str] = &[
        // ML domain ops
        "test_ai_onnx_ml_",
        // String ops (unsupported string dtype)
        "test_string_",
        "test_strnormalizer_",
        "test_tfidfvectorizer_",
        "test_equal_string",
        "test_regex_full_match_",
        // Sequence ops
        "test_sequence_",
        "test_split_to_sequence_",
        // Control flow iteration (we support If, not Loop/Scan)
        "test_loop",
        "test_scan",
        // Training ops (ai.onnx.preview.training domain)
        "test_adagrad",
        "test_adam",
        "test_momentum",
        "test_nesterov_momentum",
        "test_training_dropout",
        // Image decoding (unsupported ImageDecoder op)
        "test_image_decoder_",
        // Quantization
        "test_quantize",
        "test_dequantize",
        "test_dynamicquantize",
        // Deformable convolution
        "test_basic_deform_conv",
        "test_deform_conv",
        // NMS
        "test_nonmaxsuppression_",
        // ROI align
        "test_roialign_",
        // Unique values
        "test_unique_",
        // Signal processing
        "test_dft",
        "test_stft",
        "test_melweight",
        // Window functions
        "test_hannwindow",
        "test_hammingwindow",
        "test_blackmanwindow",
        // Random (non-deterministic)
        "test_bernoulli",
        // Optional type ops
        "test_optional_",
        // Exotic dtype casts
        "test_cast_e8m0_",
        "test_cast_no_saturate_",
        "test_castlike_no_saturate_",
    ];

    const SKIP_EXACT: &[&str] = &[
        // The int8 expectations come from onnx's `op_qlinear_matmul.py`, which
        // casts without clipping; the spec, QLinearConv's reference, and ONNX
        // Runtime saturate, and so does svod.
        "test_qlinearmatmul_2D_int8_float16",
        "test_qlinearmatmul_2D_int8_float32",
        "test_qlinearmatmul_3D_int8_float16",
        "test_qlinearmatmul_3D_int8_float32",
        "test_batchnorm_example_training_mode",
        "test_batchnorm_epsilon_training_mode",
        "test_dropout_random_old",
        "test_constantofshape_int_shape_zero",
        // If variants using sequence/optional types in subgraphs
        "test_if_seq",
        "test_if_opt",
        // Identity variants using optional/sequence container types
        "test_identity_opt",
        "test_identity_sequence",
        // Expanded subgraphs using If with incompatible branch shapes
        "test_affine_grid_2d_expanded",
        "test_affine_grid_2d_align_corners_expanded",
        "test_affine_grid_3d_expanded",
        "test_affine_grid_3d_align_corners_expanded",
        // Expanded subgraphs using Loop (unsupported)
        "test_range_float_type_positive_delta_expanded",
        "test_range_int32_type_negative_delta_expanded",
    ];

    const SKIP_CONTAINS: &[&str] = &["INT4", "UINT4", "INT2", "UINT2", "FLOAT4E2M1", "FLOAT8E8M0", "COMPLEX", "FNUZ"];

    SKIP_PREFIXES.iter().any(|p| name.starts_with(p))
        || SKIP_EXACT.contains(&name)
        || SKIP_CONTAINS.iter().any(|c| name.contains(c))
}
