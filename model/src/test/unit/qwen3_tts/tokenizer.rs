//! The text tokenizer: hermetic tests on a small vocabulary in the
//! checkpoint's file formats, and the reference's goldens
//! (`scripts/generate_qwen3_tts_golden.py` → `data/qwen3_tts/tokenizer.json`),
//! which need the checkpoint's tokenizer in the HF cache and are `#[ignore]`d:
//!
//! ```text
//! SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --lib qwen3_tts::tokenizer -- --ignored
//! ```

use std::collections::BTreeMap;
use std::sync::LazyLock;

use proptest::prelude::*;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use super::golden_path;
use crate::qwen3_tts::{Error, HUB_REPO, TextTokenizer};

// ─── Hermetic vocabulary ────────────────────────────────────────────────────

/// The multi-byte tokens of the hermetic vocabulary, id = index: a lower id
/// merges first. Byte-level BPE needs a rank for every byte, so the 256
/// one-byte tokens follow as ids 11..=266 (`\n` among them) and the added
/// tokens after them.
const TOKENS: [&str; 11] = ["ab", "abc", "assistant", "é", "#include", "12", "N'T", "'t", "  ", " b", "N'"];
const IM_START: u32 = 267;
const IM_END: u32 = 268;
const TTS_PAD: u32 = 269;

const ADDED_TOKENS_CONFIG: &str = r#"{
    "added_tokens_decoder": {
        "267": {"content": "<|im_start|>", "special": true},
        "268": {"content": "<|im_end|>", "special": true},
        "269": {"content": "<tts_pad>", "lstrip": false, "normalized": false, "special": true}
    },
    "add_bos_token": false
}"#;

fn token_id(token: &str) -> u32 {
    TOKENS.iter().position(|t| *t == token).unwrap() as u32
}

fn byte_id(byte: u8) -> u32 {
    TOKENS.len() as u32 + u32::from(byte)
}

/// The ids of `text`'s bytes: what encoding comes to when no token merges.
fn byte_ids(text: &str) -> Vec<u32> {
    text.bytes().map(byte_id).collect()
}

const fn printable(b: u32) -> bool {
    matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// GPT-2's `bytes_to_unicode` as the reference writes it: the `vocab.json`
/// key of `byte`.
fn unicode_of(byte: u8) -> char {
    let b = u32::from(byte);
    if printable(b) {
        return char::from_u32(b).unwrap();
    }
    char::from_u32(0x100 + (0..b).filter(|&n| !printable(n)).count() as u32).unwrap()
}

fn hermetic_vocab() -> BTreeMap<String, u32> {
    let mut vocab: BTreeMap<String, u32> =
        TOKENS.iter().enumerate().map(|(id, token)| (token.bytes().map(unicode_of).collect(), id as u32)).collect();
    vocab.extend((0..=u8::MAX).map(|b| (unicode_of(b).to_string(), byte_id(b))));
    vocab
}

fn from_vocab(vocab: &BTreeMap<String, u32>, config: &str) -> crate::qwen3_tts::Result<TextTokenizer> {
    TextTokenizer::from_json_str(&serde_json::to_string(vocab).unwrap(), config)
}

fn hermetic() -> TextTokenizer {
    from_vocab(&hermetic_vocab(), ADDED_TOKENS_CONFIG).expect("hermetic tokenizer")
}

#[test]
fn every_byte_of_a_utf8_sequence_ranks_by_byte() {
    let tok = hermetic();
    // Bytes the alphabet maps to U+0100 + n — controls, DEL, 128..=160 and
    // the soft hyphen (173) — occur in UTF-8 only inside multi-byte code
    // points; the Latin-1 ones stand for themselves.
    for (text, bytes) in [
        ("\u{0}\u{1}\u{1F}", vec![0x00, 0x01, 0x1F]),
        ("\u{7F}", vec![0x7F]),
        ("\u{80}", vec![0xC2, 0x80]),
        ("\u{100}", vec![0xC4, 0x80]),
        ("\u{7FF}", vec![0xDF, 0xBF]),
        ("\u{B40}", vec![0xE0, 0xAD, 0x80]),
        ("\u{10FFFF}", vec![0xF4, 0x8F, 0xBF, 0xBF]),
        ("¡¬®ÿ€", vec![0xC2, 0xA1, 0xC2, 0xAC, 0xC2, 0xAE, 0xC3, 0xBF, 0xE2, 0x82, 0xAC]),
    ] {
        let ids: Vec<u32> = bytes.iter().map(|&b| byte_id(b)).collect();
        assert_eq!(tok.encode(text), ids, "{text:?}");
        assert_eq!(tok.encode_ordinary(text), ids, "{text:?}");
    }
}

#[test]
fn pre_tokenizer_isolates_as_the_checkpoint_regex_does() {
    let tok = hermetic();
    // Single digits, although "12" is a token.
    assert_eq!(tok.encode("a12b"), [byte_id(b'a'), byte_id(b'1'), byte_id(b'2'), byte_id(b'b')]);
    // A word may open with one non-letter; a second one starts a punctuation run.
    assert_eq!(tok.encode("#include"), [token_id("#include")]);
    assert_eq!(tok.encode(" #include"), [vec![byte_id(b' '), byte_id(b'#')], byte_ids("include")].concat());
    // Contractions, whatever their case, are split off the word before BPE
    // could merge them: without the split "DON'T" would merge into [D, O, N'T].
    assert_eq!(tok.encode("don't"), [byte_id(b'd'), byte_id(b'o'), byte_id(b'n'), token_id("'t")]);
    assert_eq!(tok.encode("DON'T"), byte_ids("DON'T"));
    // Whitespace before a word keeps its last space for the word; trailing
    // whitespace is one run.
    assert_eq!(tok.encode("a  b"), [byte_id(b'a'), byte_id(b' '), token_id(" b")]);
    assert_eq!(tok.encode("a   b"), [byte_id(b'a'), token_id("  "), token_id(" b")]);
    assert_eq!(tok.encode("a  "), [byte_id(b'a'), token_id("  ")]);
    assert_eq!(tok.encode("  b"), [byte_id(b' '), token_id(" b")]);
    // A newline joins the whitespace before it.
    assert_eq!(tok.encode("a \n b"), [byte_id(b'a'), byte_id(b' '), byte_id(b'\n'), token_id(" b")]);
    // BPE merges the lowest-ranked pair first.
    assert_eq!(tok.encode("abcd"), [token_id("abc"), byte_id(b'd')]);
}

#[test]
fn qwen2_keeps_mixed_case_words_together() {
    let mut vocab = hermetic_vocab();
    vocab.insert("iPhone".into(), 44_740);
    let tok = from_vocab(&vocab, ADDED_TOKENS_CONFIG).unwrap();
    // The local Transformers 4.57.3 Mistral patch instead splits this into `i` and `Phone`.
    assert_eq!(tok.encode("iPhone"), [44_740]);
    assert_eq!(tok.encode_ordinary("iPhone"), [44_740]);
}

#[test]
fn text_is_normalized_to_nfc_before_encoding() {
    let tok = hermetic();
    assert_eq!(tok.encode("e\u{301}"), [token_id("é")]);
    assert_eq!(tok.encode_ordinary("e\u{301}"), [token_id("é")]);
    assert_eq!(tok.encode_ordinary("e\u{301}"), tok.encode_ordinary("é"));
    // Hangul composes from its jamo, combining marks reorder.
    assert_eq!(tok.encode_ordinary("\u{1100}\u{1161}\u{11A8}"), tok.encode_ordinary("\u{AC01}"));
    assert_eq!(tok.encode_ordinary("q\u{323}\u{301}"), tok.encode_ordinary("q\u{301}\u{323}"));
}

#[test]
fn added_tokens_split_out_as_single_ids() {
    let tok = hermetic();
    assert_eq!(tok.encode("ab<|im_start|>abc<tts_pad>"), [token_id("ab"), IM_START, token_id("abc"), TTS_PAD]);
    assert_eq!(tok.encode("x<tts_pad>y"), [byte_id(b'x'), TTS_PAD, byte_id(b'y')]);
    // Only whole.
    assert_eq!(tok.encode("<|im_start"), byte_ids("<|im_start"));
    // As ordinary text they take the pre-tokenizer and BPE like any other.
    assert_eq!(tok.encode_ordinary("<|im_start|>"), byte_ids("<|im_start|>"));
    assert_eq!(tok.encode_ordinary("ab<|im_start|>"), [vec![token_id("ab")], byte_ids("<|im_start|>")].concat());
    assert_eq!(tok.decode(&[IM_START, TTS_PAD, IM_END]), "<|im_start|><tts_pad><|im_end|>");
}

#[test]
fn encode_decode_round_trips_nfc_text() {
    let tok = hermetic();
    for text in [
        "",
        "Hello, world!",
        "我叫通义千问，是阿里云的开源大模型。",
        "한국어 텍スト、日本語",
        "emoji 😀🎉 test",
        "Café",
        "a  b\n\n\tc",
        "<|im_start|>assistant\nab<|im_end|>\n<|im_start|>assistant\n",
        "don't DON'T #include <stdio.h>",
        "  x  ",
        "\u{0}\u{7F}\u{80}\u{10FFFF}",
    ] {
        assert_eq!(tok.decode(&tok.encode(text)), text, "encode: {text:?}");
        assert_eq!(tok.decode(&tok.encode_ordinary(text)), text, "encode_ordinary: {text:?}");
    }
}

#[test]
fn decode_skips_unknown_ids_and_replaces_broken_code_points() {
    let tok = hermetic();
    assert_eq!(tok.decode(&[byte_id(b'a'), 1_000_000, IM_END]), "a<|im_end|>");
    assert_eq!(tok.decode(&[byte_id(0xC3)]), "\u{FFFD}");
}

#[test]
fn prompts_are_the_tokenized_chat_templates() {
    let tok = hermetic();
    let (assistant, newline) = (token_id("assistant"), byte_id(b'\n'));
    assert_eq!(
        tok.assistant_prompt_ids("ab"),
        [IM_START, assistant, newline, token_id("ab"), IM_END, newline, IM_START, assistant, newline]
    );
    assert_eq!(
        tok.instruct_prompt_ids("ab"),
        [vec![IM_START], byte_ids("user"), vec![newline, token_id("ab"), IM_END, newline]].concat()
    );
    assert_eq!(
        (tok.im_start(), tok.im_end(), tok.assistant_token(), tok.newline(), tok.vocab_size()),
        (IM_START, IM_END, assistant, newline, 270)
    );
}

#[test]
fn vocabularies_the_prompts_cannot_be_built_from_are_rejected() {
    let error = |vocab: &BTreeMap<String, u32>, config: &str| from_vocab(vocab, config).err().unwrap().to_string();

    // A byte without a rank would have no id to fall back to.
    let mut vocab = hermetic_vocab();
    vocab.remove(&unicode_of(b'a').to_string());
    assert!(error(&vocab, ADDED_TOKENS_CONFIG).contains("lacks a single-byte token"));

    let mut vocab = hermetic_vocab();
    vocab.insert("a".into(), byte_id(b'b'));
    assert!(error(&vocab, ADDED_TOKENS_CONFIG).contains("duplicate rank"));

    // A token outside the byte-level alphabet.
    let mut vocab = hermetic_vocab();
    vocab.insert("€".into(), 1000);
    assert!(error(&vocab, ADDED_TOKENS_CONFIG).contains("\"€\" is not byte-level"));

    // Without the added tokens, the prompts' markers are not single tokens.
    let error = error(&hermetic_vocab(), r#"{"added_tokens_decoder": {}}"#);
    assert!(error.contains("\"<|im_start|>\" is not one token"), "{error}");
}

#[test_case::test_case(269, ""; "empty match")]
#[test_case::test_case(269, "<|im_start|>"; "duplicate spelling")]
#[test_case::test_case(42, "<tts_pad>"; "id overlaps ordinary vocabulary")]
fn rejects_ambiguous_added_tokens(id: u32, text: &str) {
    let config = ADDED_TOKENS_CONFIG.replace("269", &id.to_string()).replace("<tts_pad>", text);
    assert!(matches!(from_vocab(&hermetic_vocab(), &config), Err(Error::Tokenizer { .. })));
}

proptest! {
    /// Byte-level BPE is lossless on any text, whatever the pre-tokenizer
    /// makes of it, and canonically equivalent spellings encode alike.
    #[test]
    fn arbitrary_text_round_trips_through_its_nfc_form(text in ".{0,120}") {
        static TOK: LazyLock<TextTokenizer> = LazyLock::new(hermetic);
        let tok = &*TOK;
        let nfc: String = text.nfc().collect();
        for ids in [tok.encode(&text), tok.encode_ordinary(&text)] {
            prop_assert!(ids.iter().all(|&id| (id as usize) < tok.vocab_size()));
            prop_assert_eq!(tok.decode(&ids), nfc.as_str());
        }
        let decomposed: String = text.nfd().collect();
        prop_assert_eq!(tok.encode(&decomposed), tok.encode(&text));
    }
}

#[test]
fn dialects_are_inferred_from_the_speaker_not_requested_as_languages() {
    let mut config = super::talker::tiny_config().talker_config;
    config.codec_language_id.insert("chinese".into(), 28);
    config.codec_language_id.insert("unused_dialect".into(), 29);
    let dialects = [("Dylan", 31, "beijing_dialect", 33), ("Eric", 32, "sichuan_dialect", 34)];
    for (speaker, speaker_id, dialect, id) in dialects {
        config.spk_id.insert(speaker.to_lowercase(), speaker_id);
        config.spk_is_dialect.insert(speaker.to_lowercase(), Some(dialect.into()));
        config.codec_language_id.insert(dialect.into(), id);
        assert_eq!(config.language_id("Chinese", Some(speaker)).unwrap(), Some(id));
        assert_eq!(config.language_id("AUTO", Some(speaker)).unwrap(), Some(id));
        assert_eq!(config.language_id("English", Some(speaker)).unwrap(), Some(27));
        assert!(matches!(config.language_id(dialect, Some(speaker)), Err(Error::Language { .. })));
        assert!(matches!(config.language_id(&dialect.to_uppercase(), None), Err(Error::Language { .. })));
    }
    assert_eq!(config.languages(), ["chinese", "english", "Auto"]);
    assert!(matches!(config.language_id("unused_dialect", None), Err(Error::Language { .. })));
    assert_eq!(config.language_id("Auto", Some("Serena")).unwrap(), None);
    assert_eq!(config.language_id("Chinese", Some("Serena")).unwrap(), Some(28));
}

// ─── Reference goldens ──────────────────────────────────────────────────────

/// `tokenizer.json` of the goldens.
#[derive(Deserialize)]
struct Goldens {
    texts: Vec<String>,
    /// `tokenizer(text, add_special_tokens=False)` of `texts`.
    ids: Vec<Vec<u32>>,
    /// The assistant and instruct prompts of other texts.
    prompts: Vec<Prompt>,
    instructs: Vec<Prompt>,
    im_start: u32,
    im_end: u32,
    assistant: Vec<u32>,
    newline: Vec<u32>,
    text_ids_a: Vec<u32>,
    text_ids_b: Vec<u32>,
    instruct_ids_b: Vec<u32>,
}

/// An assistant or instruct prompt: its text and the reference's ids of the
/// full prompt.
#[derive(Deserialize)]
struct Prompt {
    text: String,
    ids: Vec<u32>,
}

/// The texts of `text_ids_a`, `text_ids_b` and `instruct_ids_b`.
const TEXT_A: &str = "我叫通义千问，是阿里云的开源大模型。很高兴认识你，今天天气不错，我们一起去公园散步吧。";
const TEXT_B: &str = "晚安，好梦。";
const INSTRUCT_B: &str = "用温柔的语气说";

fn goldens() -> Goldens {
    let path = golden_path("tokenizer.json");
    let file = std::fs::File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    serde_json::from_reader(file).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// The checkpoint's tokenizer, through the Hub loader.
fn reference() -> &'static TextTokenizer {
    static TOKENIZER: LazyLock<TextTokenizer> =
        LazyLock::new(|| TextTokenizer::from_hub(HUB_REPO, "main").expect("the checkpoint's tokenizer from the Hub"));
    &TOKENIZER
}

/// Panics on the first text whose ids differ from the reference's, naming it
/// and both id lists.
fn assert_ids(text: &str, got: &[u32], want: &[u32], what: &str) {
    if got != want {
        panic!("{what} of {text:?} differs from the reference\n  ours:      {got:?}\n  reference: {want:?}");
    }
}

#[test]
#[ignore = "heavy: the checkpoint's tokenizer from the HF cache + the reference goldens"]
fn ordinary_ids_match_the_reference() {
    let (tok, goldens) = (reference(), goldens());
    assert_eq!(goldens.texts.len(), goldens.ids.len(), "the goldens pair every text with its ids");
    for (text, ids) in goldens.texts.iter().zip(&goldens.ids) {
        // The texts hold no added tokens, so both encodings give the reference's ids.
        assert_ids(text, &tok.encode(text), ids, "encode");
        assert_ids(text, &tok.encode_ordinary(text), ids, "encode_ordinary");
    }
}

#[test]
#[ignore = "heavy: the checkpoint's tokenizer from the HF cache + the reference goldens"]
fn prompt_ids_match_the_reference() {
    let (tok, goldens) = (reference(), goldens());
    assert_eq!(goldens.prompts.len(), goldens.instructs.len(), "the goldens prompt and instruct the same texts");
    for (prompt, instruct) in goldens.prompts.iter().zip(&goldens.instructs) {
        assert_eq!(prompt.text, instruct.text, "the goldens prompt and instruct the same texts");
        assert_ids(&prompt.text, &tok.assistant_prompt_ids(&prompt.text), &prompt.ids, "the assistant prompt");
        assert_ids(&instruct.text, &tok.instruct_prompt_ids(&instruct.text), &instruct.ids, "the instruct prompt");
    }
}

#[test]
#[ignore = "heavy: the checkpoint's tokenizer from the HF cache + the reference goldens"]
fn prompt_pieces_match_the_reference() {
    let (tok, goldens) = (reference(), goldens());
    assert_eq!(tok.vocab_size(), 151_676);
    assert_eq!(tok.im_start(), goldens.im_start);
    assert_eq!(tok.im_end(), goldens.im_end);
    assert_eq!(tok.encode("assistant"), goldens.assistant);
    assert_eq!(tok.assistant_token(), goldens.assistant[0]);
    assert_eq!(tok.encode("\n"), goldens.newline);
    assert_eq!(tok.newline(), goldens.newline[0]);
    assert_ids(TEXT_A, &tok.assistant_prompt_ids(TEXT_A), &goldens.text_ids_a, "the assistant prompt");
    assert_ids(TEXT_B, &tok.assistant_prompt_ids(TEXT_B), &goldens.text_ids_b, "the assistant prompt");
    assert_ids(INSTRUCT_B, &tok.instruct_prompt_ids(INSTRUCT_B), &goldens.instruct_ids_b, "the instruct prompt");
}

#[test]
#[ignore = "heavy: the checkpoint's tokenizer from the HF cache"]
fn mixed_case_added_tokens_and_nfc_spellings_match_the_reference() {
    let tok = reference();
    // Ids from the checkpoint's unpatched `Qwen2TokenizerFast`.
    for (text, ids) in [
        ("iPhone", vec![44_740]),
        ("a<tool_call>b", vec![64, 151_657, 65]),
        ("x<tts_pad>y", vec![87, 151_671, 88]),
        ("e\u{301}<|im_end|>", vec![963, 151_645]),
        ("\u{1100}\u{1161}\u{11A8}", vec![126_317]),
        ("q\u{323}\u{301}", vec![80, 136, 96, 53_839]),
    ] {
        assert_ids(text, &tok.encode(text), &ids, "encode");
    }
}
