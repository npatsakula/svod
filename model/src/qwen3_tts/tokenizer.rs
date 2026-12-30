//! The Qwen2 byte-level BPE text tokenizer — the checkpoint's
//! `Qwen2TokenizerFast` (an NFC normalizer, a pre-tokenizer regex, the
//! `vocab.json` ranks and the added tokens of `tokenizer_config.json`) around
//! `tiktoken-rs` — and the chat prompts the talker is fed.

use std::borrow::Cow;
use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use snafu::{OptionExt, ResultExt};
use tiktoken_rs::CoreBPE;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use super::error::{HubSnafu, Result, TokenizerSnafu};

/// The canonical `Qwen2TokenizerFast` split used for both Hub and directory
/// goldens (`fix_mistral_regex=False`). The Mistral patch would split mixed
/// case words such as `iPhone`. BPE never merges across a split.
const PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

/// The checkpoint's text tokenizer: NFC, then the added tokens split out and
/// byte-level BPE over the rest, around `tiktoken-rs`'s `CoreBPE`.
pub struct TextTokenizer {
    bpe: CoreBPE,
    /// One past the highest id: the ids [`encode`](Self::encode) emits are below it.
    vocab_size: usize,
    im_start: u32,
    im_end: u32,
    assistant: u32,
    newline: u32,
}

impl TextTokenizer {
    /// Build the tokenizer from the checkpoint's `vocab.json` (byte-level
    /// token → id) and `tokenizer_config.json` (`added_tokens_decoder`: id →
    /// added token).
    pub fn from_json_str(vocab_json: &str, tokenizer_config_json: &str) -> Result<Self> {
        let vocab: BTreeMap<String, u32> = parse(vocab_json, "vocab.json")?;
        let config: TokenizerConfig = parse(tokenizer_config_json, "tokenizer_config.json")?;

        let mut ranks: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        // CoreBPE asserts that the inverse table has the same size.
        let mut seen = FxHashSet::with_capacity_and_hasher(vocab.len(), Default::default());
        for (token, &id) in &vocab {
            if !seen.insert(id) {
                return TokenizerSnafu { msg: format!("vocab.json: duplicate rank {id}") }.fail();
            }
            let bytes: Option<Vec<u8>> = token.chars().map(unicode_to_byte).collect();
            let bytes =
                bytes.with_context(|| TokenizerSnafu { msg: format!("vocab.json: {token:?} is not byte-level") })?;
            ranks.insert(bytes, id);
        }
        // Byte-level BPE: every pre-token it cannot merge further ends in single bytes.
        if !(0..=u8::MAX).all(|b| ranks.contains_key([b].as_slice())) {
            return TokenizerSnafu {
                msg: "vocab.json lacks a single-byte token: every byte must have a rank".to_owned(),
            }
            .fail();
        }

        let mut added = FxHashMap::default();
        for (id, token) in config.added_tokens_decoder {
            // CoreBPE resumes at the end of each match; an empty match never advances.
            if token.content.is_empty() || !seen.insert(id) || added.insert(token.content, id).is_some() {
                return TokenizerSnafu { msg: format!("empty or duplicate added token at id {id}") }.fail();
            }
        }
        let vocab_size = seen.into_iter().max().map_or(0, |id| id as usize + 1);
        let bpe = CoreBPE::new(ranks, added, PRETOKENIZE_REGEX)
            .map_err(|e| TokenizerSnafu { msg: format!("CoreBPE::new: {e:#}") }.build())?;

        // The pieces the prompts are built from and the model refers to by id.
        let single = |text: &str| match bpe.encode_with_special_tokens(text).as_slice() {
            [id] => Ok(*id),
            _ => TokenizerSnafu { msg: format!("{text:?} is not one token") }.fail(),
        };
        Ok(Self {
            im_start: single(IM_START)?,
            im_end: single(IM_END)?,
            assistant: single("assistant")?,
            newline: single("\n")?,
            vocab_size,
            bpe,
        })
    }

    /// `vocab.json` and `tokenizer_config.json` of `repo` at `revision`,
    /// resolved from the Hub cache.
    pub fn from_hub(repo: &str, revision: &str) -> Result<Self> {
        let hub =
            crate::hub::HubRepo::open(repo, revision).context(HubSnafu { context: format!("{repo}@{revision}") })?;
        let read = |file: &str| {
            let path = hub.get(file).context(HubSnafu { context: format!("{repo}@{revision}/{file}") })?;
            std::fs::read_to_string(&path)
                .map_err(|e| TokenizerSnafu { msg: format!("{}: {e}", path.display()) }.build())
        };
        Self::from_json_str(&read("vocab.json")?, &read("tokenizer_config.json")?)
    }

    // ─── Ids the model refers to ─────────────────────────────────────────────

    /// The vocab plus the added tokens (151,676 for the checkpoint): every id
    /// [`encode`](Self::encode) emits is below it.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// `<|im_start|>`.
    pub fn im_start(&self) -> u32 {
        self.im_start
    }

    /// `<|im_end|>`.
    pub fn im_end(&self) -> u32 {
        self.im_end
    }

    /// `assistant`, the word every talker prompt opens and closes with.
    pub fn assistant_token(&self) -> u32 {
        self.assistant
    }

    /// `\n`.
    pub fn newline(&self) -> u32 {
        self.newline
    }

    // ─── Encode / decode ─────────────────────────────────────────────────────

    /// `tokenizer(text)`: NFC, then the added tokens split out as their single
    /// ids wherever they occur and BPE over the rest.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_special_tokens(&nfc(text))
    }

    /// `tokenizer(text, add_special_tokens=False)` on text without added
    /// tokens: they are BPE-encoded as plain text.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_ordinary(&nfc(text))
    }

    /// The text `ids` encode, added tokens included — for round-trips and
    /// debugging. As in the reference's `decode`, an unknown id is skipped and
    /// a code point split across tokens reads as U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes = self
            .bpe
            .decode_bytes(ids)
            .unwrap_or_else(|_| ids.iter().filter_map(|&id| self.bpe.decode_bytes(&[id]).ok()).flatten().collect());
        String::from_utf8_lossy(&bytes).into_owned()
    }

    // ─── Prompts ─────────────────────────────────────────────────────────────

    /// The talker's prompt for `text`:
    /// `tokenizer("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")`.
    pub fn assistant_prompt_ids(&self, text: &str) -> Vec<u32> {
        self.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"))
    }

    /// The instruct prompt, `tokenizer("<|im_start|>user\n{text}<|im_end|>\n")`.
    pub fn instruct_prompt_ids(&self, text: &str) -> Vec<u32> {
        self.encode(&format!("<|im_start|>user\n{text}<|im_end|>\n"))
    }
}

fn parse<'a, T: serde::de::Deserialize<'a>>(json: &'a str, file: &str) -> Result<T> {
    serde_json::from_str(json).map_err(|e| TokenizerSnafu { msg: format!("{file}: {e}") }.build())
}

/// `text` in NFC, as the checkpoint's normalizer leaves it. The quick check
/// spares the copy of the already-normalized common case.
fn nfc(text: &str) -> Cow<'_, str> {
    if is_nfc_quick(text.chars()) == IsNormalized::Yes { Cow::Borrowed(text) } else { Cow::Owned(text.nfc().collect()) }
}

/// The byte a `vocab.json` character stands for: GPT-2's `bytes_to_unicode`
/// inverted. `!`..`~`, `¡`..`¬` and `®`..`ÿ` stand for themselves; the other
/// 68 bytes follow as `U+0100 + n` in byte order — 0..=32, then 127..=160,
/// then 173. `None` outside that alphabet.
fn unicode_to_byte(c: char) -> Option<u8> {
    match c as u32 {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(c as u8),
        0x100..=0x120 => Some((c as u32 - 0x100) as u8),
        0x121..=0x142 => Some((c as u32 - 0x121 + 127) as u8),
        0x143 => Some(173),
        _ => None,
    }
}

/// The parts of `tokenizer_config.json` the tokenizer reads.
#[derive(Deserialize)]
struct TokenizerConfig {
    /// Id → added token; each is split out as its single id wherever it
    /// occurs — the checkpoint's `lstrip`/`rstrip`/`single_word` flags are all
    /// `false`, so they match literally.
    added_tokens_decoder: BTreeMap<u32, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
}
