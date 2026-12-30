//! SentencePiece `.model` (protobuf) loader. Pieces retain their `▁`
//! (U+2581) prefix on word-initial tokens; consumers replace `▁` with a
//! space for natural detokenization.

use std::path::{Path, PathBuf};

use snafu::{ResultExt, Snafu};
pub use svod_arch::rnnt::{Piece, PieceKind, Vocabulary};

/// Partial decode of `ModelProto` — `pieces` and `normalizer_spec`. prost
/// skips unknown tags. Tag source of truth: upstream `google/sentencepiece`
/// repo's `src/sentencepiece_model.proto`.
#[derive(prost::Message)]
struct SpModelProto {
    #[prost(message, repeated, tag = "1")]
    pieces: Vec<SpPiece>,
    #[prost(message, optional, tag = "3")]
    normalizer_spec: Option<SpNormalizerSpec>,
}

#[derive(prost::Message)]
struct SpNormalizerSpec {
    #[prost(bool, optional, tag = "3")]
    add_dummy_prefix: Option<bool>,
}

#[derive(prost::Message)]
struct SpPiece {
    /// The piece string, e.g. `"▁hello"` (`U+2581` = SP space marker) or
    /// `"<unk>"` for control tokens.
    #[prost(string, optional, tag = "1")]
    piece: Option<String>,
    /// `enum Type { NORMAL = 1; UNKNOWN = 2; CONTROL = 3; USER_DEFINED = 4; BYTE = 6; UNUSED = 5 }`.
    #[prost(int32, optional, tag = "3")]
    r#type: Option<i32>,
}

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum Error {
    #[snafu(display("reading SentencePiece model from {}: {source}", path.display()))]
    Io { path: PathBuf, source: std::io::Error },
    #[snafu(display("parsing SentencePiece model at {}: {source}", path.display()))]
    Decode { path: PathBuf, source: prost::DecodeError },
}

pub type Result<T> = std::result::Result<T, Error>;

/// Read a SentencePiece `.model` file, retaining each piece's type for
/// sequence-level detokenization. In particular, BYTE pieces remain available
/// so adjacent tokens can be assembled into UTF-8.
pub fn load_vocab(path: &Path) -> Result<Vocabulary> {
    use prost::Message;
    let bytes = std::fs::read(path).context(IoSnafu { path: path.to_path_buf() })?;
    let proto = SpModelProto::decode(&*bytes).context(DecodeSnafu { path: path.to_path_buf() })?;
    let add_dummy_prefix = proto.normalizer_spec.and_then(|s| s.add_dummy_prefix).unwrap_or(true);
    let pieces = proto
        .pieces
        .into_iter()
        .map(|piece| {
            let kind = match piece.r#type.unwrap_or(1) {
                1 => PieceKind::Normal,
                2 => PieceKind::Unknown,
                3 => PieceKind::Control,
                4 => PieceKind::UserDefined,
                5 => PieceKind::Unused,
                6 => PieceKind::Byte,
                _ => PieceKind::Control,
            };
            Piece::new(piece.piece.unwrap_or_default(), kind)
        })
        .collect();
    Ok(Vocabulary::new(pieces).with_dummy_prefix(add_dummy_prefix))
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::*;

    fn write_proto(name: &str, add_dummy_prefix: Option<bool>) -> PathBuf {
        let proto = SpModelProto {
            pieces: vec![SpPiece { piece: Some("▁hi".into()), r#type: Some(1) }],
            normalizer_spec: add_dummy_prefix.map(|flag| SpNormalizerSpec { add_dummy_prefix: Some(flag) }),
        };
        let dir = std::env::temp_dir().join(format!("svod-sp-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tok.model");
        std::fs::write(&path, proto.encode_to_vec()).unwrap();
        path
    }

    #[test]
    fn load_vocab_respects_add_dummy_prefix() {
        let default_path = write_proto("default", None);
        let default_vocab = load_vocab(&default_path).unwrap();
        assert!(default_vocab.dummy_prefix());
        let _ = std::fs::remove_dir_all(default_path.parent().unwrap());

        let false_path = write_proto("false", Some(false));
        let false_vocab = load_vocab(&false_path).unwrap();
        assert!(!false_vocab.dummy_prefix());
        let _ = std::fs::remove_dir_all(false_path.parent().unwrap());
    }
}
