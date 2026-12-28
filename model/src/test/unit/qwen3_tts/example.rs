use super::{Args, Parser, read_codes};

#[test]
fn decode_accepts_the_file_each_row_writes() {
    let args = Args::try_parse_from(["tts", "--decode", "run.0.codes.json"]).unwrap();
    assert!(args.text.is_empty());
    let row = vec![[1i64; 16], [2; 16]];
    let json = serde_json::to_string(&row).unwrap();
    assert_eq!(read_codes(&json).unwrap(), [row.clone()]);
    assert_eq!(read_codes(&format!("[{json},{json}]")).unwrap(), [row.clone(), row]);
    assert!(read_codes("[[1,2,3]]").is_err());
    assert!(Args::try_parse_from(["tts"]).is_err());
    assert!(Args::try_parse_from(["tts", "hello", "--frames", "0"]).is_err());
}
