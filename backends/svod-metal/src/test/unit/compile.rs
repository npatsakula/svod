use crate::compile::{extract_metallib, pack_request, std_for_major, validate_metallib};

#[test]
fn request_frame_layout() {
    let request = pack_request(b"k", b"-x metal");
    let mut expected = Vec::new();
    expected.extend_from_slice(&4u64.to_le_bytes());
    expected.extend_from_slice(&9u64.to_le_bytes());
    expected.extend_from_slice(b"k\0\0\0");
    expected.extend_from_slice(b"-x metal\0");
    assert_eq!(request, expected);
}

/// The source blob is NUL-terminated and padded to a multiple of 4 bytes.
#[test_case::test_case(0 => 4)]
#[test_case::test_case(3 => 4)]
#[test_case::test_case(4 => 8)]
#[test_case::test_case(5 => 8)]
#[test_case::test_case(7 => 8)]
#[test_case::test_case(8 => 12)]
fn request_source_padding(source_len: usize) -> usize {
    let request = pack_request(&vec![b'x'; source_len], b"");
    let padded = u64::from_le_bytes(request[..8].try_into().unwrap()) as usize;
    assert_eq!(request.len(), 16 + padded + 1);
    assert!(request[16 + source_len..16 + padded].iter().all(|byte| *byte == 0));
    padded
}

#[test]
fn reply_payload_follows_header_and_warnings() {
    let mut reply = vec![0u8; 16];
    reply[8..12].copy_from_slice(&16u32.to_le_bytes());
    reply[12..16].copy_from_slice(&4u32.to_le_bytes());
    reply.extend_from_slice(b"warn");
    reply.extend_from_slice(b"MTLB payload ENDT");
    assert_eq!(extract_metallib(&reply).unwrap(), b"MTLB payload ENDT");
}

#[test_case::test_case(&[0u8; 8], "shorter than its header"; "truncated header")]
#[test_case::test_case(&{ let mut r = vec![0u8; 16]; r[8..12].copy_from_slice(&100u32.to_le_bytes()); r }, "exceeds reply length"; "offset past end")]
fn reply_parsing_rejects_malformed(reply: &[u8], reason: &str) {
    let error = extract_metallib(reply).unwrap_err();
    assert!(error.contains(reason), "{error}");
}

#[test_case::test_case(b"MTLB...kernel_main...ENDT", "kernel_main" => true; "metallib with entry")]
#[test_case::test_case(b"MTLB...other...ENDT", "kernel_main" => false; "metallib without entry")]
#[test_case::test_case(b"MTLB...kernel_main...", "kernel_main" => false; "metallib without trailer")]
#[test_case::test_case(b"kernel void kernel_main() {}", "kernel_main" => true; "source with entry")]
#[test_case::test_case(b"kernel void other() {}", "kernel_main" => false; "source without entry")]
#[test_case::test_case(&[0xff, 0xfe, 0x00], "kernel_main" => false; "neither form")]
fn metallib_validation(bytes: &[u8], name: &str) -> bool {
    validate_metallib(bytes, name).is_ok()
}

#[test_case::test_case(26 => "metal4.0")]
#[test_case::test_case(27 => "metal4.0")]
#[test_case::test_case(14 => "metal3.1")]
#[test_case::test_case(25 => "metal3.1")]
#[test_case::test_case(13 => "metal3.0")]
#[test_case::test_case(12 => "macos-metal2.0")]
#[test_case::test_case(0 => "macos-metal2.0")]
fn msl_standard_by_macos_major(major: u32) -> &'static str {
    std_for_major(major)
}
