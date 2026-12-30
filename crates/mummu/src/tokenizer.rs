//! Tokenizer construction from non-`tokenizer.json` sources.
//!
//! **GGUF metadata** ([`tokenizer_from_gguf`]) — llama.cpp stores the
//! tokenizer as `tokenizer.ggml.*` metadata: the vocab (`tokens`, index =
//! token id), per-token types, BPE `merges`, and a `pre` identifier naming
//! the pre-tokenizer regex (the ecosystem hardcodes the regex per model
//! family, exactly as llama.cpp's `llama_vocab` does). Rebuilt as:
//! NFC → Split(pre regex) → `ByteLevel` → BPE, with control/user-defined
//! tokens re-added as special/non-special added tokens. Verified
//! byte-identical vs the checkpoint's `tokenizer.json` in `tests/real_gguf.rs`.
//! The other kinds a GGUF can name go to the assembly their own files use:
//! `llama` and `t5` to the `SentencePiece` one below, `bert` to `WordPiece`.
//!
//! **`SentencePiece` `tokenizer.model`** ([`tokenizer_from_spm`]) — the SPM
//! proto the Llama/Gemma/T5 families ship. A bounded hand-rolled protobuf
//! reader (the `gguf.rs` approach — the schema is tiny and frozen) feeds the
//! same pipeline HF's `convert_slow_tokenizer` assembles: Precompiled
//! charsmap (+ multi-space collapse) → Metaspace → **Unigram**. Verified
//! byte-identical vs the checkpoint's `tokenizer.json` in `tests/real_spm.rs`.

use std::fmt::Write as _;
use std::path::Path;

use tokenizers::models::bpe::{BPE, Merges, Vocab};
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::processors::template::TemplateProcessing;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

use crate::gguf::{GgufFile, GgufValue};
use crate::import::ImportError;
use crate::tok_config::{self, TokenizerConfig, ToolCallConvention};

/// llama.cpp token types (`llama_token_type`).
const TOKEN_TYPE_NORMAL: i64 = 1;
const TOKEN_TYPE_UNKNOWN: i64 = 2;
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;
const TOKEN_TYPE_UNUSED: i64 = 5;

/// Build an HF [`Tokenizer`] directly from a `.mummu` v2
/// [`mummu_format::TokenizerBlock`].
///
/// Supports BPE, `SentencePiece` (Unigram and BPE), and `WordPiece` tokenizers
/// serialized as HF `tokenizer.json` inside the `.mummu` v2 block. Validates
/// that any declared `bos_id` and `eos_ids` resolve inside the tokenizer's
/// vocabulary so a mismatched block fails loudly at load time.
///
/// # Errors
///
/// When `block.tokenizer_json` is empty (non-text model), fails to parse as a
/// `tokenizer.json`, or when `block.bos_id` / any entry in `block.eos_ids` is
/// absent from the tokenizer's vocabulary.
pub fn from_mummu_block(block: &mummu_format::TokenizerBlock) -> Result<Tokenizer, String> {
    if block.tokenizer_json.trim().is_empty() {
        return Err("mummu TokenizerBlock has empty tokenizer_json (non-text model)".into());
    }
    let tok = Tokenizer::from_bytes(block.tokenizer_json.as_bytes())
        .map_err(|e| format!("mummu TokenizerBlock: {e}"))?;
    if let Some(bos) = block.bos_id
        && tok.id_to_token(bos).is_none()
    {
        return Err(format!(
            "mummu TokenizerBlock: bos_id {bos} is not in tokenizer vocabulary"
        ));
    }
    for &eos in &block.eos_ids {
        if tok.id_to_token(eos).is_none() {
            return Err(format!(
                "mummu TokenizerBlock: eos_id {eos} is not in tokenizer vocabulary"
            ));
        }
    }
    Ok(tok)
}

/// Serialize an HF [`Tokenizer`] and its special-token / chat-template
/// metadata into a `.mummu` v2 [`mummu_format::TokenizerBlock`].
///
/// # Errors
///
/// When `bos_id` or any `eos_ids` entry is absent from `tok`, or when the
/// tokenizer fails to serialize to JSON.
pub fn to_mummu_block(
    tok: &Tokenizer,
    bos_id: Option<u32>,
    eos_ids: Vec<u32>,
    chat_template: Option<String>,
) -> Result<mummu_format::TokenizerBlock, String> {
    if let Some(bos) = bos_id
        && tok.id_to_token(bos).is_none()
    {
        return Err(format!(
            "to_mummu_block: bos_id {bos} is not in tokenizer vocabulary"
        ));
    }
    for &eos in &eos_ids {
        if tok.id_to_token(eos).is_none() {
            return Err(format!(
                "to_mummu_block: eos_id {eos} is not in tokenizer vocabulary"
            ));
        }
    }
    let tokenizer_json = tok
        .to_string(false)
        .map_err(|e| format!("serialize tokenizer to mummu TokenizerBlock: {e}"))?;
    Ok(mummu_format::TokenizerBlock {
        tokenizer_json,
        bos_id,
        eos_ids,
        chat_template,
    })
}

/// How a model family's byte-level BPE pipeline is configured — the part a
/// GGUF names by `tokenizer.ggml.pre` id instead of carrying explicitly.
struct PreSpec {
    /// The pre-tokenizer split regexes (from the family's `tokenizer.json`),
    /// each over the pieces the one before it left.
    regex: &'static [&'static str],
    /// Whether the pipeline NFC-normalizes first.
    nfc: bool,
    /// Whether a pre-token that is itself a vocabulary entry is taken whole,
    /// merges or not (`ignore_merges` in HF and llama.cpp).
    whole_words: bool,
}

/// The per-family registry, keyed by `tokenizer.ggml.pre` — the same registry
/// llama.cpp keeps in its vocab loader. Only families we actually run are
/// listed; unknown ids are a loud error (a wrong regex silently produces
/// wrong token ids).
fn pre_spec(pre: &str) -> Option<PreSpec> {
    match pre {
        // Qwen2/2.5 (matches the checkpoint's tokenizer.json byte for byte).
        "qwen2" | "deepseek-r1-qwen" => Some(PreSpec {
            regex: &[r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"],
            nfc: true,
            whole_words: false,
        }),
        // Qwen3.5/3.8: qwen2's pattern with combining marks (\p{M}) folded
        // into the letter class (llama.cpp PRE_TYPE_QWEN35, from the
        // family's tokenizer.json).
        // Qwen4 keeps the pattern but takes whole vocabulary words first
        // (llama.cpp: PRE_TYPE_QWEN35 with `ignore_merges`).
        "qwen35" | "qwen4" => Some(PreSpec {
            regex: &[r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"],
            nfc: true,
            whole_words: pre == "qwen4",
        }),
        // LFM2/LFM2.5, Llama 3 and the cl100k vocabularies (Phi-4): digits
        // split in groups of ≤3, no normalizer. Llama 3 takes whole
        // vocabulary words first.
        "lfm2" | "llama3" | "llama-v3" | "llama-bpe" | "dbrx" => Some(PreSpec {
            regex: &[r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"],
            nfc: false,
            whole_words: pre.starts_with("llama"),
        }),
        // OLMo/OLMoE (GPT-NeoX lineage): the stock GPT-2 regex, contractions
        // case-SENSITIVE — the family's tokenizer.json is ByteLevel with
        // `use_regex: true` (exactly this pattern) behind an NFC normalizer.
        "olmo" => Some(PreSpec {
            regex: &[r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"],
            nfc: true,
            whole_words: false,
        }),
        // The same regex behind a split into single digits (StarCoder's
        // vocabulary, which Granite uses, and EXAONE's).
        "refact" | "starcoder" | "exaone" => Some(PreSpec {
            regex: &[r"\p{N}", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"],
            nfc: false,
            whole_words: false,
        }),
        // llama.cpp's `PRE_TYPE_DEFAULT`: the stock GPT-2 regex, contractions
        // case-sensitive, no normalizer. A file that names it (or names no
        // `pre` at all) gets exactly this split — except a Mistral 3 file,
        // whose vocabulary is tekken's and whose converter left `default`
        // where `tekken` belongs; [`byte_level_from_gguf`] maps that one.
        "default" => Some(PreSpec {
            regex: &[r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"],
            nfc: false,
            whole_words: false,
        }),
        // Mistral's: words break where lower case turns to upper.
        "tekken" => Some(PreSpec {
            regex: &[
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            nfc: false,
            whole_words: true,
        }),
        _ => None,
    }
}

/// A required `tokenizer.ggml.*` metadata array.
fn required_array<'f>(f: &'f GgufFile, key: &str) -> Result<&'f [GgufValue], String> {
    f.get(key)
        .and_then(GgufValue::as_array)
        .ok_or_else(|| format!("missing or non-array GGUF metadata '{key}'"))
}

/// A control / user-defined token to re-add after BPE, as
/// `(id, content, is_special)`.
type GgufAddedToken = (u32, String, bool);

/// What [`gguf_vocab`] resolves: the BPE vocab plus the tokens to re-add.
type GgufVocab = (Vocab, Vec<GgufAddedToken>);

/// The BPE vocab from the `tokens` / `token_type` arrays — every non-padding
/// token at id = array index — plus the control / user-defined tokens to
/// re-add post-BPE, as `(id, content, is_special)`.
///
/// Control/user-defined tokens go in the vocab TOO — `add_tokens` then
/// reuses the model id it finds, which is what lets added tokens live at
/// LOW ids (LFM2 puts its 500+ specials at 0..) instead of only after the
/// vocab.
fn gguf_vocab(tokens: &[GgufValue], types: &[GgufValue]) -> Result<GgufVocab, String> {
    let mut vocab = Vocab::default();
    let mut added: Vec<GgufAddedToken> = Vec::new();
    for (index, (token, ty)) in tokens.iter().zip(types).enumerate() {
        let text = token
            .as_str()
            .ok_or_else(|| format!("token {index} is not a string"))?;
        let ty = ty
            .as_i64()
            .ok_or_else(|| format!("token_type {index} is not an integer"))?;
        let id = u32::try_from(index).map_err(|_| format!("token id {index} does not fit u32"))?;
        match ty {
            TOKEN_TYPE_NORMAL => {
                vocab.insert(text.to_string(), id);
            }
            TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED => {
                vocab.insert(text.to_string(), id);
                added.push((id, text.to_string(), ty != TOKEN_TYPE_USER_DEFINED));
            }
            TOKEN_TYPE_UNUSED => {} // vocab-padding entries ([PADn])
            other => return Err(format!("token {index} has unsupported type {other}")),
        }
    }
    Ok((vocab, added))
}

/// The BPE merge list from `tokenizer.ggml.merges` (`"left right"` strings).
fn gguf_merges(f: &GgufFile) -> Result<Merges, String> {
    let raw = required_array(f, "tokenizer.ggml.merges")?;
    let mut merges = Merges::with_capacity(raw.len());
    for (i, m) in raw.iter().enumerate() {
        let m = m
            .as_str()
            .ok_or_else(|| format!("merge {i} is not a string"))?;
        let (a, b) = m
            .split_once(' ')
            .ok_or_else(|| format!("merge {i} ('{m}') is not 'left right'"))?;
        merges.push((a.to_string(), b.to_string()));
    }
    Ok(merges)
}

/// Re-add control/user-defined tokens in id order, then verify every id
/// landed where the GGUF says it lives — a drifted id would silently
/// corrupt every prompt.
fn add_and_verify_gguf_specials(
    tok: &mut Tokenizer,
    added: &[(u32, String, bool)],
) -> Result<(), String> {
    for (_, text, special) in added {
        let t = AddedToken::from(text.clone(), *special);
        if *special {
            tok.add_special_tokens([t])
                .map_err(|e| format!("add special token '{text}': {e}"))?;
        } else {
            tok.add_tokens([t])
                .map_err(|e| format!("add token '{text}': {e}"))?;
        }
    }
    for (id, text, _) in added {
        let got = tok.token_to_id(text);
        if got != Some(*id) {
            return Err(format!(
                "added token '{text}' resolved to id {got:?}, GGUF says {id} — \
                 non-contiguous added-token ids are not supported"
            ));
        }
    }
    Ok(())
}

/// A flag of `tokenizer.ggml.*`, when the file has it.
fn flag(f: &GgufFile, key: &str) -> Option<bool> {
    match f.get(&format!("tokenizer.ggml.{key}")) {
        Some(GgufValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

/// How many of the file's tokens a model can read and answer with: those with
/// a row in its table. Some files list more, for what is put in place of a
/// token (an image's rows); a text never turns into those, so the tokenizer
/// is built without them and their letters are letters. Every token counts
/// in a file without a table.
///
/// # Errors
///
/// When a token past the table is a piece of ordinary text.
pub(crate) fn tokens_with_rows(f: &GgufFile) -> Result<usize, String> {
    let list = |key: &str| f.get(key).and_then(GgufValue::as_array).unwrap_or(&[]);
    let tokens = list("tokenizer.ggml.tokens");
    let rows = f.tensor("token_embd.weight").and_then(|t| usize::try_from(*t.dims.get(1)?).ok()).unwrap_or(tokens.len());
    let types = list("tokenizer.ggml.token_type");
    for (i, token) in tokens.iter().enumerate().skip(rows) {
        if !matches!(types.get(i).and_then(GgufValue::as_i64), Some(TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNUSED)) {
            return Err(format!("the tokenizer's {} tokens do not fit the table's {rows} rows: token {i} ('{}') is a piece of text", tokens.len(), token.as_str().unwrap_or_default()));
        }
    }
    Ok(tokens.len().min(rows))
}

/// `tokens`, `token_type` or `scores` of a file, without the entries that have
/// no row ([`tokens_with_rows`]).
fn token_array<'a>(f: &'a GgufFile, name: &str) -> Result<&'a [GgufValue], String> {
    let all = required_array(f, &format!("tokenizer.ggml.{name}"))?;
    let listed = required_array(f, "tokenizer.ggml.tokens")?.len();
    // Lengths that differ stay so, for the caller to refuse.
    Ok(if all.len() == listed { &all[..tokens_with_rows(f)?] } else { all })
}

/// Build an HF [`Tokenizer`] from a GGUF file's `tokenizer.ggml.*` metadata.
///
/// `tokenizer.ggml.model` names the kind: `gpt2` (byte-level BPE with a
/// known `pre` regex), `llama` (`SentencePiece` BPE, by the file's
/// own `merges` when it lists them), `gemma4` (the same, always listed), `t5` (`SentencePiece`
/// unigram) or `bert` (`WordPiece`). Some Mistral 3 files name the kind
/// `default`, which names nothing; their vocabulary is tekken's byte-level
/// BPE (a properly converted file says `gpt2` with `pre` `tekken`), so a
/// `default` file that lists `merges` is read as that, and one without
/// merges is refused by that reason. Token ids are the `tokens` array
/// indexes; control (type 3) tokens become special added tokens,
/// user-defined (type 4) become non-special added tokens. Every added
/// token's id is verified after construction — a drifted id would silently
/// corrupt every prompt, so it fails loudly instead. The tokens the file
/// puts around every text (`add_bos_token`, `add_eos_token`,
/// `add_sep_token`) go in a template.
///
/// # Errors
///
/// When `tokenizer.ggml.model` is missing or none of the above (`default`
/// without merges included); when `tokenizer.ggml.pre` names a family with
/// no registered regex (byte-level BPE only); when `tokens`, `token_type`, `merges` or
/// `scores` is missing, not an array, or malformed (lengths differ, a
/// non-string token, a non-integer or unsupported token type, a merge that
/// is not `"left right"`, an index past `u32`); when the model, normalizer,
/// split regex or template fails to build; when a token to put around a text
/// has no id inside the vocab; or when an added token resolves to an id
/// other than its array index.
///
/// # Panics
///
/// If no token has the NORMAL type — a vocabulary with no BPE tokens is not
/// a tokenizer.
pub fn tokenizer_from_gguf(f: &GgufFile) -> Result<Tokenizer, String> {
    let model = f
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .ok_or("missing GGUF metadata 'tokenizer.ggml.model'")?;
    // Whether the kind puts a start and an end token around a text when the
    // file does not say.
    let (mut tok, start, end) = match model {
        "gpt2" => {
            let (tok, start) = byte_level_from_gguf(f)?;
            (tok, start, false)
        }
        // `default` is no kind at all: infer byte-level BPE vs SentencePiece
        // from the file's merges, scores, pre-tokenizer hint, and vocabulary
        // markers instead of failing when a converter omits the model name.
        "default" => {
            let has_merges = f.get("tokenizer.ggml.merges").and_then(GgufValue::as_array).is_some_and(|m| !m.is_empty());
            let has_scores = f.get("tokenizer.ggml.scores").and_then(GgufValue::as_array).is_some_and(|s| !s.is_empty());
            let has_spm_metaspace = token_array(f, "tokens")
                .is_ok_and(|ts| ts.iter().filter_map(GgufValue::as_str).any(|s| s.starts_with('\u{2581}')));
            let has_byte_bpe_space = token_array(f, "tokens")
                .is_ok_and(|ts| ts.iter().filter_map(GgufValue::as_str).any(|s| s.starts_with('\u{0120}')));
            let explicit_pre = f.get("tokenizer.ggml.pre").and_then(GgufValue::as_str).is_some_and(|p| p != "default");
            let is_mistral_tekken = f
                .get("general.architecture")
                .and_then(GgufValue::as_str)
                .is_some_and(|a| a == "mistral3" || a.starts_with("ministral"));
            if has_merges {
                if !explicit_pre && !is_mistral_tekken && has_scores && has_spm_metaspace && !has_byte_bpe_space {
                    (sentence_pieces_from_gguf(f, SPM_MODEL_BPE, Some(gguf_merges(f)?))?, true, false)
                } else {
                    let (tok, start) = byte_level_from_gguf(f)?;
                    (tok, start, false)
                }
            } else if has_scores && has_spm_metaspace {
                (sentence_pieces_from_gguf(f, SPM_MODEL_BPE, None)?, true, false)
            } else {
                return Err("tokenizer model 'default' names no kind, and the file lists no merges or SentencePiece scores to infer BPE/SentencePiece by".into());
            }
        }
        // Merges the file writes out go before the pieces' scores, which may
        // then say nothing; `gemma4` has to have them.
        "llama" | "gemma4" => {
            let listed = f.get("tokenizer.ggml.merges").and_then(GgufValue::as_array).is_some_and(|m| !m.is_empty());
            let merges = (listed || model == "gemma4").then(|| gguf_merges(f)).transpose()?;
            (sentence_pieces_from_gguf(f, SPM_MODEL_BPE, merges)?, true, false)
        }
        "t5" => (sentence_pieces_from_gguf(f, SPM_MODEL_UNIGRAM, None)?, false, true),
        "bert" => (word_pieces_from_gguf(f)?, true, true),
        other => return Err(format!("tokenizer model '{other}' is not supported (gpt2, llama, gemma4, t5 and bert are)")),
    };
    // BERT ends a text with its separator (llama.cpp historically spelled it
    // `seperator_token_id`; accept the corrected spelling too).
    let last = if model == "bert" {
        let sep_key = if f.get("tokenizer.ggml.seperator_token_id").is_some() {
            "seperator_token_id"
        } else {
            "separator_token_id"
        };
        ("add_sep_token", sep_key)
    } else {
        ("add_eos_token", "eos_token_id")
    };
    let id = |on: bool, key: &str| -> Result<Option<(String, u32)>, String> {
        if !on {
            return Ok(None);
        }
        let id = f
            .get(&format!("tokenizer.ggml.{key}"))
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("the tokenizer puts '{key}' around a text, but tokenizer.ggml.{key} is missing"))?;
        let text = token_array(f, "tokens")?
            .get(id as usize)
            .and_then(GgufValue::as_str)
            .ok_or_else(|| format!("{key} {id} is out of vocab range"))?;
        Ok(Some((text.to_string(), id)))
    };
    let first = id(flag(f, "add_bos_token").unwrap_or(start), "bos_token_id")?;
    let last = id(flag(f, last.0).unwrap_or(end), last.1)?;
    if first.is_some() || last.is_some() {
        let name = |t: &Option<(String, u32)>| t.as_ref().map(|(s, _)| s.clone());
        let around: Vec<String> = [name(&first), Some("$A".into()), name(&last)].into_iter().flatten().collect();
        let template = TemplateProcessing::builder()
            .try_single(around.join(" "))
            .map_err(|e| format!("template: {e}"))?
            .special_tokens(first.into_iter().chain(last).collect::<Vec<_>>())
            .build()
            .map_err(|e| format!("template: {e}"))?;
        tok.with_post_processor(Some(template));
    }
    Ok(tok)
}

/// The byte-level BPE kind, and whether its family starts a text with a BOS
/// when the file does not say.
fn byte_level_from_gguf(f: &GgufFile) -> Result<(Tokenizer, bool), String> {
    // No `pre` named is llama.cpp's `default` split. A Mistral 3 file is
    // the exception both ways: its vocabulary is tekken's, so `default`
    // (or silence) there is a converter that never named the split it
    // used, and the split is tekken's — under the GPT-2 regex the same
    // text would merge across the case turns tekken breaks at.
    let named = f.get("tokenizer.ggml.pre").and_then(GgufValue::as_str);
    let mistral3 = f
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .is_some_and(|a| a == "mistral3" || a.starts_with("ministral"));
    let pre = match named {
        Some("default") | None if mistral3 => "tekken",
        Some(pre) => pre,
        None => "default",
    };
    let Some(spec) = pre_spec(pre) else {
        return Err(format!("unknown pre-tokenizer id '{pre}'"));
    };

    let tokens = token_array(f, "tokens")?;
    let types = token_array(f, "token_type")?;
    if tokens.len() != types.len() {
        return Err(format!(
            "tokens ({}) and token_type ({}) lengths differ",
            tokens.len(),
            types.len()
        ));
    }

    let (vocab, added) = gguf_vocab(tokens, types)?;
    assert!(!vocab.is_empty(), "a tokenizer must have normal tokens");
    let merges = gguf_merges(f)?;

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(spec.whole_words)
        .build()
        .map_err(|e| format!("BPE build: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    if spec.nfc {
        tok.with_normalizer(Some(NFC))
            .map_err(|e| format!("NFC normalizer: {e}"))?;
    }
    let mut stages = Vec::with_capacity(spec.regex.len() + 1);
    for regex in spec.regex {
        let split = Split::new(SplitPattern::Regex((*regex).to_string()), SplitDelimiterBehavior::Isolated, false);
        stages.push(split.map_err(|e| format!("pre-tokenizer regex: {e}"))?.into());
    }
    // ByteLevel exactly as the HF checkpoints configure it: no prefix space,
    // no offset trimming, regex handled by the Split stage above.
    let byte_level = ByteLevel::new(false, false, false);
    stages.push(byte_level.into());
    tok.with_pre_tokenizer(Some(Sequence::new(stages)));
    tok.with_decoder(Some(byte_level));

    // The offsets-only ByteLevel processor.
    tok.with_post_processor(Some(byte_level));
    add_and_verify_gguf_specials(&mut tok, &added)?;
    // For files from before `add_bos_token` was written.
    Ok((tok, pre.starts_with("llama") || pre == "tekken"))
}

/// The `SentencePiece` kinds: the proto's fields, as a GGUF carries them.
fn sentence_pieces_from_gguf(f: &GgufFile, model_type: i64, merges: Option<Merges>) -> Result<Tokenizer, String> {
    let tokens = token_array(f, "tokens")?;
    let types = token_array(f, "token_type")?;
    let scores = token_array(f, "scores")?;
    if tokens.len() != types.len() || tokens.len() != scores.len() {
        return Err(format!("tokens ({}), token_type ({}) and scores ({}) lengths differ", tokens.len(), types.len(), scores.len()));
    }
    let pieces = tokens.iter().zip(types).zip(scores).enumerate().map(|(i, ((token, ty), score))| {
        Ok(SpmPiece {
            text: token.as_str().ok_or_else(|| format!("token {i} is not a string"))?.to_string(),
            score: score.as_f32().map(f64::from).ok_or_else(|| format!("score {i} is not a float"))?,
            kind: ty.as_i64().ok_or_else(|| format!("token_type {i} is not an integer"))?,
        })
    });
    let charsmap = match f.get("tokenizer.ggml.precompiled_charsmap").and_then(GgufValue::as_array) {
        // Written as signed or unsigned bytes: the same eight bits.
        Some(bytes) => bytes.iter().map(|b| b.as_i64().map(|b| b.to_le_bytes()[0])).collect::<Option<Vec<u8>>>().ok_or("precompiled_charsmap is not bytes")?,
        None => Vec::new(),
    };
    let unk = f.get("tokenizer.ggml.unknown_token_id").and_then(GgufValue::as_i64);
    let proto = SpmProto {
        pieces: pieces.collect::<Result<_, String>>()?,
        model_type,
        unk_id: unk.unwrap_or(if model_type == SPM_MODEL_BPE { 0 } else { 2 }),
        precompiled_charsmap: charsmap,
        merges,
        add_dummy_prefix: flag(f, "add_space_prefix").unwrap_or_else(|| {
            let arch = f.get("general.architecture").and_then(GgufValue::as_str);
            crate::onboard::arch::facts(arch.unwrap_or_default()).space_before
        }),
        remove_extra_whitespaces: flag(f, "remove_extra_whitespaces").unwrap_or(false),
        escape_whitespaces: true,
    };
    tokenizer_from_proto(&proto)
}

/// The `WordPiece` kind. A GGUF writes a piece that starts a word as
/// `\u{2581}word` and one that continues it bare (llama.cpp WPM format), OR
/// directly in HF BERT form (`word` and `##word`). Both forms are accepted;
/// `max_input_chars_per_word` (default 100, counted in Unicode scalar values
/// so multi-byte scripts like Korean/Hindi are never truncated by byte length)
/// and `BertNormalizer` flags follow BERT/nomic rules.
fn word_pieces_from_gguf(f: &GgufFile) -> Result<Tokenizer, String> {
    use tokenizers::models::wordpiece::WordPiece;
    use tokenizers::normalizers::bert::BertNormalizer;
    use tokenizers::pre_tokenizers::bert::BertPreTokenizer;

    let (stored, added) = gguf_vocab(token_array(f, "tokens")?, token_array(f, "token_type")?)?;
    let special: std::collections::HashSet<u32> = added.iter().map(|t| t.0).collect();
    let uses_metaspace = stored
        .iter()
        .any(|(text, id)| !special.contains(id) && text.starts_with('\u{2581}'));
    let mut vocab = Vocab::default();
    for (text, id) in stored {
        let piece = if special.contains(&id) || !uses_metaspace {
            text
        } else if let Some(word) = text.strip_prefix('\u{2581}') {
            word.to_string()
        } else if text.starts_with("##") {
            text
        } else {
            format!("##{text}")
        };
        vocab.insert(piece, id);
    }
    // Without the key: a vocabulary with no upper-case word is of lower-cased
    // text (check Unicode chars, not just ASCII).
    let lower = flag(f, "normalizer.lowercase").unwrap_or_else(|| {
        !vocab
            .iter()
            .any(|(w, id)| !special.contains(id) && w.chars().any(char::is_uppercase))
    });
    let clean_text = flag(f, "normalizer.clean_text").unwrap_or(true);
    let handle_chinese_chars = flag(f, "normalizer.handle_chinese_chars").unwrap_or(true);
    let strip_accents = flag(f, "normalizer.strip_accents");
    let max_input_chars_per_word = f
        .get("tokenizer.ggml.max_input_chars_per_word")
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(100);
    let unk_id = f
        .get("tokenizer.ggml.unknown_token_id")
        .and_then(GgufValue::as_u64);
    let unk_text = added
        .iter()
        .find(|t| Some(u64::from(t.0)) == unk_id)
        .map(|t| t.1.clone())
        .or_else(|| {
            vocab
                .iter()
                .find(|&(_, &vid)| Some(u64::from(vid)) == unk_id)
                .map(|(w, _)| w.clone())
        })
        .ok_or("no token at tokenizer.ggml.unknown_token_id")?;
    let model = WordPiece::builder()
        .vocab(vocab)
        .unk_token(unk_text)
        .continuing_subword_prefix("##".into())
        .max_input_chars_per_word(max_input_chars_per_word)
        .build()
        .map_err(|e| format!("WordPiece build: {e}"))?;
    let mut tok = Tokenizer::new(model);
    tok.with_normalizer(Some(BertNormalizer::new(
        clean_text,
        handle_chinese_chars,
        strip_accents,
        lower,
    )))
    .map_err(|e| format!("normalizer: {e}"))?;
    tok.with_pre_tokenizer(Some(BertPreTokenizer));
    tok.with_decoder(Some(tokenizers::decoders::wordpiece::WordPiece::default()));
    add_and_verify_gguf_specials(&mut tok, &added)?;
    Ok(tok)
}

/// The HF fast-tokenizer file a checkpoint ships beside its weights.
pub const TOKENIZER_JSON: &str = "tokenizer.json";

/// Cap on the number of individual mismatches spelled out in an
/// [`ImportError::Inconsistent`] message — the rest are summarized as a count so
/// a pathologically-broken checkpoint can't produce an unbounded error string.
const MAX_LISTED_MISMATCHES: usize = 8;

/// The full checkpoint-metadata gate a safetensors loader runs after parsing
/// `config.json` and **before** reading any weight bytes.
///
/// It layers the tokenizer-opening id cross-check on top of the tokenizer-free
/// [`tok_config::validate_dir`] gate (EOS agreement + tool-call convention),
/// giving the loaders one call that fails loudly on *any* metadata
/// disagreement at load time rather than at generate time.
///
/// Both sibling files are optional, and each absence is "nothing to check", not
/// an error:
///   * no `tokenizer_config.json` (a GGUF-derived or minimal dir) → `Ok(None)`;
///   * a `tokenizer_config.json` present but no `tokenizer.json` beside it → the
///     EOS/convention checks still run, the id cross-check is skipped.
///
/// A present, well-formed `tokenizer_config.json` whose declared added-token ids
/// disagree with the real `tokenizer.json` is an [`ImportError::Inconsistent`]
/// (a repackaging bug a checked *weight* load cannot see). On success the parsed
/// config is returned so a loader can reuse it (e.g. future config-driven BOS).
///
/// # Errors
///
/// Whatever [`tok_config::validate_dir`] reports — an [`ImportError::Parse`]
/// for a `tokenizer_config.json` that is present but unreadable, oversize or
/// malformed, an [`ImportError::Inconsistent`] when its EOS ids disagree with
/// `config_eos_ids` or its chat template speaks a tool-call convention other
/// than `expected_convention` — plus, when a `tokenizer.json` sits beside it,
/// an [`ImportError::Parse`] if that file fails to load and an
/// [`ImportError::Inconsistent`] naming every added token whose declared id
/// differs from the one the tokenizer assigns.
///
/// # Panics
///
/// If `dir` is the empty path, or if `config_eos_ids` holds more than 256
/// ids (a `config.json` EOS set is a handful).
pub fn validate_checkpoint_dir(
    dir: &Path,
    config_eos_ids: &[u32],
    expected_convention: Option<ToolCallConvention>,
) -> Result<Option<TokenizerConfig>, ImportError> {
    assert!(
        !dir.as_os_str().is_empty(),
        "validate_checkpoint_dir: empty dir"
    );
    assert!(
        config_eos_ids.len() <= 256,
        "config.json eos_token_id sets are small; got {}",
        config_eos_ids.len()
    );
    let cfg = tok_config::validate_dir(dir, config_eos_ids, expected_convention)?;
    if let Some(cfg) = &cfg {
        check_added_token_ids(dir, cfg)?;
    }
    Ok(cfg)
}

/// The half of [`validate_checkpoint_dir`] that holds for every checkpoint,
/// generative or not.
///
/// The sibling `tokenizer_config.json` (optional) must parse, and every
/// added-token id it declares must match `tokenizer.json`.
///
/// What it leaves out is the generation contract — EOS agreement with
/// `config.json` and the chat-template's tool-call convention. An encoder
/// never stops on an EOS and never renders a chat, and real embedding
/// checkpoints do disagree there harmlessly: `Qwen3-Embedding-0.6B` declares
/// `<|endoftext|>` as EOS in `config.json` and `<|im_end|>` in its tokenizer
/// config. Refusing that would refuse a correct embedder over a field it
/// never reads; mis-numbered special tokens, by contrast, would corrupt every
/// input it tokenizes, and stay refused.
///
/// # Errors
///
/// [`ImportError::Parse`] when a present `tokenizer_config.json` or
/// `tokenizer.json` is malformed; [`ImportError::Inconsistent`] when a
/// declared added-token id disagrees with the tokenizer.
///
/// # Panics
///
/// When `dir` is the empty path.
pub fn validate_tokenizer_ids(dir: &Path) -> Result<Option<TokenizerConfig>, ImportError> {
    assert!(
        !dir.as_os_str().is_empty(),
        "validate_tokenizer_ids: empty dir"
    );
    let cfg = match TokenizerConfig::from_dir(dir) {
        Ok(cfg) => cfg,
        Err(ImportError::MissingFile(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    check_added_token_ids(dir, &cfg)?;
    Ok(Some(cfg))
}

/// Cross-check every added-token id `cfg` declares against the id the sibling
/// `dir/tokenizer.json` assigns that content. `Ok` when the tokenizer file is
/// absent (nothing to cross-check) or every id agrees; an
/// [`ImportError::Inconsistent`] naming the disagreements otherwise. A
/// `tokenizer.json` that is present but unreadable/malformed is a loud
/// [`ImportError::Parse`], never a panic.
fn check_added_token_ids(dir: &Path, cfg: &TokenizerConfig) -> Result<(), ImportError> {
    assert!(
        !dir.as_os_str().is_empty(),
        "check_added_token_ids: empty dir"
    );
    let path = dir.join(TOKENIZER_JSON);
    if !path.is_file() {
        return Ok(()); // no fast tokenizer beside the checkpoint — nothing to check
    }
    let tok = Tokenizer::from_file(&path).map_err(|e| ImportError::Parse {
        file: path.clone(),
        reason: format!("load {TOKENIZER_JSON}: {e}"),
    })?;
    let mismatches = match cfg.check_ids_against(|t| tok.token_to_id(t)) {
        Ok(()) => return Ok(()),
        Err(m) => m,
    };
    assert!(
        !mismatches.is_empty(),
        "the Err branch lists at least one mismatch"
    );
    debug_assert!(
        mismatches.len() <= cfg.added_tokens.len(),
        "at most one mismatch per declared added token"
    );
    let shown = mismatches.len().min(MAX_LISTED_MISMATCHES);
    let mut reason = format!(
        "{} added-token id(s) in {} disagree with {}:",
        mismatches.len(),
        tok_config::FILE_NAME,
        TOKENIZER_JSON,
    );
    for m in mismatches.iter().take(shown) {
        write!(
            reason,
            " {:?} (config={:?}, tokenizer={:?});",
            m.content, m.found, m.expected
        )
        .expect("formatting into a String cannot fail");
    }
    if mismatches.len() > shown {
        write!(reason, " (+{} more)", mismatches.len() - shown)
            .expect("formatting into a String cannot fail");
    }
    Err(ImportError::Inconsistent { file: path, reason })
}

// ---------------------------------------------------------------------------
// SentencePiece `tokenizer.model` import (Llama/Gemma/T5-family checkpoints
// that ship the SPM proto instead of — or beside — a `tokenizer.json`).
// ---------------------------------------------------------------------------

/// Largest `tokenizer.model` file the reader will load — an order of magnitude
/// past the largest real proto (Gemma's 256k-piece model is ~4 MiB).
const MAX_SPM_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Most pieces a proto may declare (Gemma: 256k; bound leaves headroom).
const MAX_SPM_PIECES: usize = 1_048_576;

/// `SentencePiece` `ModelProto.SentencePiece.Type` values.
const SPM_TYPE_NORMAL: i64 = 1;
const SPM_TYPE_UNKNOWN: i64 = 2;
const SPM_TYPE_CONTROL: i64 = 3;
const SPM_TYPE_USER_DEFINED: i64 = 4;
const SPM_TYPE_UNUSED: i64 = 5;
const SPM_TYPE_BYTE: i64 = 6;

/// `TrainerSpec.model_type` values.
const SPM_MODEL_UNIGRAM: i64 = 1;
const SPM_MODEL_BPE: i64 = 2;

/// One vocab piece out of the proto: `(text, score, type)` at index = id.
struct SpmPiece {
    text: String,
    score: f64,
    kind: i64,
}

/// The slice of a `SentencePiece` `ModelProto` that tokenizer assembly needs.
struct SpmProto {
    pieces: Vec<SpmPiece>,
    model_type: i64,
    unk_id: i64,
    precompiled_charsmap: Vec<u8>,
    /// In order of rank; `None`: read off the pieces' scores.
    merges: Option<Merges>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

/// A bounded protobuf wire-format reader (the same hand-rolled-parser approach
/// as `gguf.rs` — the proto schema is tiny and frozen, a protobuf codegen
/// dependency would be heavier than the format).
struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn done(&self) -> bool {
        debug_assert!(self.pos <= self.buf.len(), "pos never overshoots");
        self.pos >= self.buf.len()
    }

    /// A base-128 varint, bounded to 10 bytes (the u64 maximum).
    fn varint(&mut self) -> Result<u64, String> {
        let mut out: u64 = 0;
        for shift in 0..10u32 {
            let Some(&b) = self.buf.get(self.pos) else {
                return Err("varint runs past the end of the buffer".into());
            };
            self.pos += 1;
            out |= u64::from(b & 0x7f) << (7 * shift).min(63);
            if b & 0x80 == 0 {
                return Ok(out);
            }
        }
        Err("varint longer than 10 bytes".into())
    }

    /// The next field key as `(field_number, wire_type)`.
    fn key(&mut self) -> Result<(u64, u8), String> {
        let key = self.varint()?;
        Ok((key >> 3, (key & 0x7) as u8))
    }

    /// A length-delimited payload (wire type 2).
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = usize::try_from(self.varint()?).map_err(|_| "length overflows usize")?;
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| format!("length-delimited field of {len} B runs past the end"))?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    /// Skip one field of the given wire type (unknown/uninteresting fields).
    fn skip(&mut self, wire_type: u8) -> Result<(), String> {
        match wire_type {
            0 => self.varint().map(|_| ()),
            1 => self.advance(8),
            2 => self.bytes().map(|_| ()),
            5 => self.advance(4),
            other => Err(format!("unsupported protobuf wire type {other}")),
        }
    }

    fn advance(&mut self, n: usize) -> Result<(), String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or("fixed-width field runs past the end")?;
        self.pos = end;
        Ok(())
    }

    /// A fixed32 float (wire type 5).
    fn float32(&mut self) -> Result<f32, String> {
        let end = self.pos + 4;
        let bytes: [u8; 4] = self
            .buf
            .get(self.pos..end)
            .and_then(|s| s.try_into().ok())
            .ok_or("float32 runs past the end")?;
        self.pos = end;
        Ok(f32::from_le_bytes(bytes))
    }
}

/// Parse one `ModelProto.SentencePiece` message: `piece`(1), `score`(2),
/// `type`(3, default NORMAL).
fn parse_spm_piece(buf: &[u8]) -> Result<SpmPiece, String> {
    let mut r = ProtoReader::new(buf);
    let mut piece = SpmPiece {
        text: String::new(),
        score: 0.0,
        kind: SPM_TYPE_NORMAL,
    };
    while !r.done() {
        let (field, wire) = r.key()?;
        match (field, wire) {
            (1, 2) => {
                piece.text = String::from_utf8(r.bytes()?.to_vec())
                    .map_err(|_| "piece text is not UTF-8".to_string())?;
            }
            (2, 5) => piece.score = f64::from(r.float32()?),
            (3, 0) => {
                piece.kind = i64::try_from(r.varint()?).map_err(|_| "piece type overflows")?;
            }
            (_, w) => r.skip(w)?,
        }
    }
    Ok(piece)
}

/// Parse a `SentencePiece` `ModelProto`: `pieces`(1, repeated),
/// `trainer_spec`(2) for `model_type`(3)/`unk_id`(40), `normalizer_spec`(3)
/// for `precompiled_charsmap`(2)/`add_dummy_prefix`(3)/
/// `remove_extra_whitespaces`(4). Unknown fields are skipped, truncation is a
/// loud error, and the piece count is bounded.
fn parse_model_proto(buf: &[u8]) -> Result<SpmProto, String> {
    let mut proto = SpmProto {
        pieces: Vec::new(),
        model_type: SPM_MODEL_UNIGRAM,
        // The sentencepiece defaults (overridden by every real trainer_spec).
        unk_id: 0,
        precompiled_charsmap: Vec::new(),
        merges: None,
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        escape_whitespaces: true,
    };
    let mut r = ProtoReader::new(buf);
    while !r.done() {
        let (field, wire) = r.key()?;
        match (field, wire) {
            (1, 2) => {
                if proto.pieces.len() >= MAX_SPM_PIECES {
                    return Err(format!("more than {MAX_SPM_PIECES} pieces"));
                }
                proto.pieces.push(parse_spm_piece(r.bytes()?)?);
            }
            (2, 2) => {
                let mut t = ProtoReader::new(r.bytes()?);
                while !t.done() {
                    let (f, w) = t.key()?;
                    match (f, w) {
                        (3, 0) => {
                            proto.model_type =
                                i64::try_from(t.varint()?).map_err(|_| "model_type overflows")?;
                        }
                        (40, 0) => {
                            proto.unk_id =
                                i64::try_from(t.varint()?).map_err(|_| "unk_id overflows")?;
                        }
                        (_, w) => t.skip(w)?,
                    }
                }
            }
            (3, 2) => {
                let mut n = ProtoReader::new(r.bytes()?);
                while !n.done() {
                    let (f, w) = n.key()?;
                    match (f, w) {
                        (2, 2) => proto.precompiled_charsmap = n.bytes()?.to_vec(),
                        (3, 0) => proto.add_dummy_prefix = n.varint()? != 0,
                        (4, 0) => proto.remove_extra_whitespaces = n.varint()? != 0,
                        (5, 0) => proto.escape_whitespaces = n.varint()? != 0,
                        (_, w) => n.skip(w)?,
                    }
                }
            }
            (_, w) => r.skip(w)?,
        }
    }
    if proto.pieces.is_empty() {
        return Err("proto declares no pieces".into());
    }
    Ok(proto)
}

/// Build an HF [`Tokenizer`] from a `SentencePiece` `tokenizer.model` proto
/// (the Llama/Gemma/T5-family format).
///
/// The same pipelines HF's own `convert_slow_tokenizer` assembles,
/// dispatched on the proto's `model_type`:
///
/// - **UNIGRAM** (T5/ALBERT/Gemma): `Precompiled` charsmap normalizer (+ a
///   `{2,}`-space collapse and no trailing space when
///   `remove_extra_whitespaces`), a Metaspace
///   pre-tokenizer/decoder driven by `add_dummy_prefix`, and a `Unigram`
///   model over the proto's pieces (index = token id).
/// - **BPE** (Llama-2 family): merges reconstructed from the vocab + scores
///   (HF's `SentencePieceExtractor` algorithm, literally), a `▁`-prepend +
///   space→`▁` normalizer, no pre-tokenizer, and the
///   Replace/ByteFallback/Fuse/Strip decoder chain.
///
/// In both, CONTROL/UNKNOWN pieces become special added tokens, `USER_DEFINED`
/// become plain added tokens, and every added id is verified post-build
/// exactly like the GGUF path. Tokens a checkpoint adds *beyond* the proto
/// (T5's `<extra_id_*>`, chat specials) live in sibling metadata
/// (`tokenizer_config.json`), not the proto — add them via
/// [`Tokenizer::add_special_tokens`] after this returns.
///
/// Faithfulness is verified against the same checkpoints' `tokenizer.json`
/// (byte-identical ids over a battery of prompts) in `tests/real_spm.rs`.
///
/// # Errors
///
/// When `path` cannot be stat'ed or read or is larger than the 64 MiB
/// bound; when the bytes are not a well-formed `ModelProto` (truncated or
/// over-long varints, fields past the end, an unsupported wire type, a
/// non-UTF-8 piece, more than 1M pieces, or no pieces at all); when
/// `model_type` is neither UNIGRAM nor BPE, `unk_id` is outside the pieces,
/// a piece has an unsupported type, or (BPE) two pieces share a text; when
/// the HF model, normalizer or replace pattern fails to build; or when an
/// added special/user-defined piece resolves to an id other than its index.
pub fn tokenizer_from_spm(path: &Path) -> Result<Tokenizer, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    if meta.len() > MAX_SPM_FILE_BYTES {
        return Err(format!(
            "{} is {} B — over the {MAX_SPM_FILE_BYTES} B tokenizer.model bound",
            path.display(),
            meta.len()
        ));
    }
    let buf = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let proto = parse_model_proto(&buf).map_err(|e| format!("{}: {e}", path.display()))?;
    tokenizer_from_proto(&proto)
}

/// The tokenizer a proto describes, whichever file its fields came from.
fn tokenizer_from_proto(proto: &SpmProto) -> Result<Tokenizer, String> {
    let mut tok = match proto.model_type {
        SPM_MODEL_UNIGRAM => assemble_spm_unigram(proto)?,
        SPM_MODEL_BPE => assemble_spm_bpe(proto)?,
        other => {
            return Err(format!(
                "SentencePiece model_type {other} is not supported (UNIGRAM and BPE are)"
            ));
        }
    };
    add_and_verify_spm_specials(&mut tok, proto)?;
    Ok(tok)
}

/// The proto's declared `unk_id`, range-checked against the pieces.
fn spm_unk_index(proto: &SpmProto) -> Result<usize, String> {
    debug_assert!(!proto.pieces.is_empty(), "parse rejects empty protos");
    usize::try_from(proto.unk_id)
        .ok()
        .filter(|&u| u < proto.pieces.len())
        .ok_or_else(|| format!("unk_id {} is out of vocab range", proto.unk_id))
}

/// The UNIGRAM assembly (T5/ALBERT/Gemma family) — see [`tokenizer_from_spm`].
fn assemble_spm_unigram(proto: &SpmProto) -> Result<Tokenizer, String> {
    use tokenizers::decoders::metaspace::{Metaspace, PrependScheme};
    use tokenizers::models::unigram::Unigram;
    use tokenizers::normalizers::replace::ReplacePattern;
    use tokenizers::normalizers::{Precompiled, Replace, Sequence as NormSequence};

    let unk = spm_unk_index(proto)?;
    let byte_fallback = proto.pieces.iter().any(|p| p.kind == SPM_TYPE_BYTE);
    let vocab: Vec<(String, f64)> = proto
        .pieces
        .iter()
        .map(|p| (p.text.clone(), p.score))
        .collect();
    debug_assert!(vocab.len() == proto.pieces.len(), "vocab keeps every index");
    let model =
        Unigram::from(vocab, Some(unk), byte_fallback).map_err(|e| format!("unigram: {e}"))?;
    let mut tok = Tokenizer::new(model);

    let mut normalizers: Vec<tokenizers::normalizers::NormalizerWrapper> = Vec::with_capacity(3);
    if !proto.precompiled_charsmap.is_empty() {
        let pre = Precompiled::from(&proto.precompiled_charsmap)
            .map_err(|e| format!("precompiled charsmap: {e}"))?;
        normalizers.push(pre.into());
    }
    if proto.remove_extra_whitespaces {
        // A REGEX pattern (multi-space collapse), exactly as the reference
        // tokenizer.json spells it — a string pattern would match literally.
        let collapse = Replace::new(ReplacePattern::Regex(" {2,}".into()), " ")
            .map_err(|e| format!("replace: {e}"))?;
        normalizers.push(collapse.into());
        // At the end of a text too; at its start the pre-tokenizer does it.
        normalizers.push(tokenizers::normalizers::Strip::new(false, true).into());
    }
    if !normalizers.is_empty() {
        tok.with_normalizer(Some(NormSequence::new(normalizers)))
            .map_err(|e| format!("normalizer: {e}"))?;
    }

    let prepend = if proto.add_dummy_prefix {
        PrependScheme::Always
    } else {
        PrependScheme::Never
    };
    let metaspace = Metaspace::new('\u{2581}', prepend, true);
    tok.with_pre_tokenizer(Some(metaspace.clone()));
    tok.with_decoder(Some(metaspace));
    Ok(tok)
}

/// The BPE assembly (Llama-2 family) — see [`tokenizer_from_spm`]. The
/// pipeline shape is pinned by the family's own `tokenizer.json`:
/// `Prepend(▁)` + `Replace(" "→"▁")` normalizers, NO pre-tokenizer, and the
/// `Replace("▁"→" ")` / `ByteFallback` / `Fuse` / `Strip(" ")` decoder chain.
fn assemble_spm_bpe(proto: &SpmProto) -> Result<Tokenizer, String> {
    use tokenizers::decoders::byte_fallback::ByteFallback;
    use tokenizers::decoders::fuse::Fuse;
    use tokenizers::decoders::sequence::Sequence as DecoderSequence;
    use tokenizers::decoders::strip::Strip;
    use tokenizers::normalizers::replace::ReplacePattern;
    use tokenizers::normalizers::{Precompiled, Prepend, Replace, Sequence as NormSequence};

    let unk = spm_unk_index(proto)?;
    let byte_fallback = proto.pieces.iter().any(|p| p.kind == SPM_TYPE_BYTE);
    let mut vocab = Vocab::default();
    for (index, p) in proto.pieces.iter().enumerate() {
        let id = u32::try_from(index).map_err(|_| format!("piece id {index} does not fit u32"))?;
        vocab.insert(p.text.clone(), id);
    }
    if vocab.len() != proto.pieces.len() {
        return Err("duplicate piece text in the proto".into());
    }
    let merges = proto.merges.clone().unwrap_or_else(|| extract_spm_merges(&proto.pieces, &vocab));
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .unk_token(proto.pieces[unk].text.clone())
        .fuse_unk(true)
        .byte_fallback(byte_fallback)
        .build()
        .map_err(|e| format!("BPE build: {e}"))?;
    let mut tok = Tokenizer::new(bpe);

    let mut normalizers: Vec<tokenizers::normalizers::NormalizerWrapper> = Vec::with_capacity(3);
    if !proto.precompiled_charsmap.is_empty() {
        let pre = Precompiled::from(&proto.precompiled_charsmap)
            .map_err(|e| format!("precompiled charsmap: {e}"))?;
        normalizers.push(pre.into());
    }
    if proto.add_dummy_prefix {
        normalizers.push(Prepend::new("\u{2581}".into()).into());
    }
    if proto.escape_whitespaces {
        let escape = Replace::new(ReplacePattern::String(" ".into()), "\u{2581}")
            .map_err(|e| format!("replace: {e}"))?;
        normalizers.push(escape.into());
    }
    if !normalizers.is_empty() {
        tok.with_normalizer(Some(NormSequence::new(normalizers)))
            .map_err(|e| format!("normalizer: {e}"))?;
    }

    let unescape = Replace::new(ReplacePattern::String("\u{2581}".into()), " ")
        .map_err(|e| format!("replace: {e}"))?;
    let mut decoders: Vec<tokenizers::DecoderWrapper> = vec![unescape.into()];
    if byte_fallback {
        decoders.push(ByteFallback::new().into());
    }
    decoders.push(Fuse::new().into());
    if proto.add_dummy_prefix {
        // Strip the ONE leading space the dummy prefix injected.
        decoders.push(Strip::new(' ', 1, 0).into());
    }
    tok.with_decoder(Some(DecoderSequence::new(decoders)));
    Ok(tok)
}

/// Reconstruct BPE merges from a `SentencePiece` BPE proto's vocab + scores —
/// HF's `SentencePieceExtractor.extract(vocab_scores)`, literally: every
/// piece contributes each split `(l, r)` whose halves are both pieces, local
/// candidates ordered by `(id(l), id(r))`; the whole list is then
/// STABLE-sorted by score **descending** (a higher score is an earlier
/// merge; ties keep piece-id order, exactly like Python's stable sort over
/// an insertion-ordered dict).
fn extract_spm_merges(pieces: &[SpmPiece], vocab: &Vocab) -> Merges {
    debug_assert!(!pieces.is_empty(), "parse rejects empty protos");
    debug_assert!(vocab.len() == pieces.len(), "one vocab entry per piece");
    let mut scored: Vec<(String, String, f64)> = Vec::new();
    for p in pieces {
        let mut local: Vec<(&str, &str)> = Vec::new();
        for (split, _) in p.text.char_indices().skip(1) {
            let (l, r) = p.text.split_at(split);
            if vocab.contains_key(l) && vocab.contains_key(r) {
                local.push((l, r));
            }
        }
        local.sort_by_key(|&(l, r)| (vocab[l], vocab[r]));
        scored.extend(
            local
                .into_iter()
                .map(|(l, r)| (l.to_string(), r.to_string(), p.score)),
        );
    }
    scored.sort_by(|a, b| b.2.total_cmp(&a.2));
    scored.into_iter().map(|(l, r, _)| (l, r)).collect()
}

/// CONTROL/UNKNOWN pieces are the proto's specials (`<s>`, `</s>`, `<unk>`,
/// …); `USER_DEFINED` are plain added tokens. Re-add + verify every id like
/// the GGUF path — a drifted id would silently corrupt every prompt.
fn add_and_verify_spm_specials(tok: &mut Tokenizer, proto: &SpmProto) -> Result<(), String> {
    let mut added: Vec<(u32, &str, bool)> = Vec::new();
    for (index, p) in proto.pieces.iter().enumerate() {
        let special = match p.kind {
            SPM_TYPE_CONTROL | SPM_TYPE_UNKNOWN => true,
            SPM_TYPE_USER_DEFINED => false,
            SPM_TYPE_NORMAL | SPM_TYPE_UNUSED | SPM_TYPE_BYTE => continue,
            other => return Err(format!("piece {index} has unsupported type {other}")),
        };
        let id = u32::try_from(index).map_err(|_| format!("piece id {index} does not fit u32"))?;
        added.push((id, &p.text, special));
    }
    for &(_, text, special) in &added {
        let t = AddedToken::from(text.to_string(), special);
        if special {
            tok.add_special_tokens([t])
                .map_err(|e| format!("add special token '{text}': {e}"))?;
        } else {
            tok.add_tokens([t])
                .map_err(|e| format!("add token '{text}': {e}"))?;
        }
    }
    for &(index, text, _) in &added {
        let got = tok.token_to_id(text);
        if got != Some(index) {
            return Err(format!(
                "added token '{text}' resolved to id {got:?}, the proto says {index}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufValue;

    /// A minimal synthetic GGUF header carrying a 4-token BPE tokenizer.
    fn toy_gguf() -> GgufFile {
        let strs = |v: &[&str]| {
            GgufValue::Array(v.iter().map(|s| GgufValue::Str((*s).to_string())).collect())
        };
        let ints = |v: &[i32]| GgufValue::Array(v.iter().map(|&i| GgufValue::I32(i)).collect());
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata: vec![
                ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), GgufValue::Str("qwen2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    strs(&["a", "b", "ab", "<|stop|>", "[PAD4]"]),
                ),
                ("tokenizer.ggml.token_type".into(), ints(&[1, 1, 1, 3, 5])),
                ("tokenizer.ggml.merges".into(), strs(&["a b"])),
            ],
            tensors: vec![],
            alignment: 32,
            data_offset: 0,
            // Single-file fixture: no split set behind it.
            shards: Vec::new(),
        }
    }

    #[test]
    fn toy_gguf_tokenizer_encodes_merges_and_specials() {
        let tok = tokenizer_from_gguf(&toy_gguf()).expect("builds");
        let ids = tok.encode("ab", true).expect("encodes");
        assert_eq!(ids.get_ids(), &[2], "the merge applies");
        assert_eq!(tok.token_to_id("<|stop|>"), Some(3), "control token id");
        let ids = tok.encode("<|stop|>ab", true).expect("encodes");
        assert_eq!(ids.get_ids(), &[3, 2], "special token is never split");
        // Unused padding entries are skipped, not part of the vocab.
        assert_eq!(tok.token_to_id("[PAD4]"), None);
    }

    /// [`toy_gguf`] as another kind of tokenizer.
    fn toy_kind(model: &str, tokens: &[(&str, i32)], more: Vec<(&str, GgufValue)>) -> GgufFile {
        let array = |v: Vec<GgufValue>| GgufValue::Array(v);
        let mut f = toy_gguf();
        f.metadata = vec![
            ("tokenizer.ggml.model".into(), GgufValue::Str(model.into())),
            ("tokenizer.ggml.tokens".into(), array(tokens.iter().map(|t| GgufValue::Str(t.0.into())).collect())),
            ("tokenizer.ggml.token_type".into(), array(tokens.iter().map(|t| GgufValue::I32(t.1)).collect())),
            ("tokenizer.ggml.unknown_token_id".into(), GgufValue::U32(0)),
            ("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(1)),
        ];
        f.metadata.extend(more.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)));
        f
    }

    #[test]
    fn toy_gguf_word_pieces_continue_words_and_wrap_the_text() {
        let tokens = [("[UNK]", 3), ("[CLS]", 3), ("[SEP]", 3), ("\u{2581}play", 1), ("ing", 1), ("\u{2581}ing", 1), ("\u{2581}!", 1)];
        let mut f = toy_kind("bert", &tokens, vec![("seperator_token_id", GgufValue::U32(2))]);
        let ids = |f: &GgufFile, text: &str| tokenizer_from_gguf(f).expect("builds").encode(text, true).expect("encodes").get_ids().to_vec();
        assert_eq!(ids(&f, "Playing ing! x"), [1, 3, 4, 5, 6, 0, 2], "lower-cased, `ing` inside and at the start of a word");
        f.metadata.push(("tokenizer.ggml.normalizer.lowercase".into(), GgufValue::Bool(false)));
        assert_eq!(ids(&f, "Playing"), [1, 0, 2], "a cased vocabulary keeps the case");
    }

    #[test]
    fn toy_gguf_sentence_pieces_build_both_kinds() {
        let tokens = [("<unk>", 2), ("<s>", 3), ("</s>", 3), ("\u{2581}", 1), ("a", 1), ("b", 1), ("ab", 1), ("\u{2581}ab", 1)];
        let scores = || GgufValue::Array([0.0, 0.0, 0.0, -4.0, -5.0, -5.0, -3.0, -2.0].map(GgufValue::F32).to_vec());
        for (model, around) in [("llama", (true, false)), ("t5", (false, true))] {
            let f = toy_kind(model, &tokens, vec![("scores", scores()), ("eos_token_id", GgufValue::U32(2))]);
            let ids = tokenizer_from_gguf(&f).expect("builds").encode("ab ab", true).expect("encodes").get_ids().to_vec();
            let want: Vec<u32> = around.0.then_some(1).into_iter().chain([7, 7]).chain(around.1.then_some(2)).collect();
            assert_eq!(ids, want, "{model}");
        }
    }

    /// Merges by the file's own rank, not the pieces' scores; spaces kept as
    /// they are, a character nobody knows as its bytes.
    #[test]
    fn toy_gguf_sentence_pieces_merge_by_rank() {
        let tokens = [("<unk>", 3), ("<s>", 3), ("\u{2581}", 1), ("a", 1), ("b", 1), ("ab", 1), ("\u{2581}a", 1), ("\n", 1), ("\n\n", 1), ("<0xC3>", 6), ("<0xA9>", 6)];
        let array = |v: &[&str]| GgufValue::Array(v.iter().map(|s| GgufValue::Str((*s).into())).collect());
        let more = |merges: &[&str]| {
            let scores = GgufValue::Array(vec![GgufValue::F32(0.0); tokens.len()]);
            vec![("scores", scores), ("merges", array(merges)), ("add_space_prefix", GgufValue::Bool(false))]
        };
        // Whatever the kind is called: the scores, all alike, say nothing.
        let cases = [(["a b", "\u{2581} a", "\n \n"], vec![1, 5, 2, 5, 8, 9, 10]), (["\u{2581} a", "a b", "\n \n"], vec![1, 5, 6, 4, 8, 9, 10])];
        for (model, (merges, want)) in ["gemma4", "llama"].into_iter().flat_map(|m| cases.clone().map(|c| (m, c))) {
            let f = toy_kind(model, &tokens, more(&merges));
            let tok = tokenizer_from_gguf(&f).expect("builds");
            let ids = tok.encode("ab ab\n\n\u{e9}", true).expect("encodes").get_ids().to_vec();
            assert_eq!(ids, want, "{model}");
            assert_eq!(tok.decode(&ids, true).expect("decodes"), "ab ab\n\n\u{e9}");
        }
    }

    /// A file that does not say whether a text starts with a space: its
    /// architecture does.
    #[test]
    fn a_space_before_a_text_is_the_architectures_when_the_file_is_silent() {
        let tokens = [("<unk>", 2), ("<s>", 3), ("\u{2581}", 1), ("a", 1), ("\u{2581}a", 1)];
        for (arch, want) in [("llama", [1, 4]), ("gemma3", [1, 3])] {
            let scores = GgufValue::Array(vec![GgufValue::F32(0.0); tokens.len()]);
            let mut f = toy_kind("llama", &tokens, vec![("scores", scores)]);
            f.metadata.push(("general.architecture".into(), GgufValue::Str(arch.into())));
            let tok = tokenizer_from_gguf(&f).expect("builds");
            assert_eq!(tok.encode("a", true).expect("encodes").get_ids(), want, "{arch}");
        }
    }

    #[test]
    fn unknown_model_pre_and_bad_merges_fail_loudly() {
        let mut f = toy_gguf();
        f.metadata[0].1 = GgufValue::Str("rwkv".into());
        assert!(tokenizer_from_gguf(&f).unwrap_err().contains("gpt2"));

        let mut f = toy_gguf();
        f.metadata[1].1 = GgufValue::Str("nobodys-bpe".into());
        assert!(
            tokenizer_from_gguf(&f)
                .unwrap_err()
                .contains("pre-tokenizer")
        );

        let mut f = toy_gguf();
        f.metadata[4].1 = GgufValue::Array(vec![GgufValue::Str("nospace".into())]);
        assert!(tokenizer_from_gguf(&f).unwrap_err().contains("merge"));
    }

    /// The Mistral 3 files that name their tokenizer `default`: the merges
    /// say byte-level BPE and the architecture says the split is tekken's,
    /// which breaks a word where lower case turns to upper — under the
    /// GPT-2 split `abCd` would merge whole, and no BOS would be put
    /// around the text. The same `default` split on any other architecture
    /// is llama.cpp's, and a `default` kind with no merges is refused by
    /// that reason.
    #[test]
    fn a_default_tokenizer_is_mapped_by_its_merges_and_architecture() {
        let tokens = [("<unk>", 3), ("<s>", 3), ("a", 1), ("b", 1), ("C", 1), ("d", 1), ("ab", 1), ("Cd", 1), ("abCd", 1)];
        let array = |v: &[&str]| GgufValue::Array(v.iter().map(|s| GgufValue::Str((*s).into())).collect());
        let merges = || array(&["a b", "C d", "ab Cd"]);
        let ids = |f: &GgufFile| tokenizer_from_gguf(f).expect("builds").encode("abCd", true).expect("encodes").get_ids().to_vec();

        // Kind and split both `default`, architecture mistral3: tekken.
        let mut f = toy_kind("default", &tokens, vec![("pre", GgufValue::Str("default".into())), ("merges", merges())]);
        f.metadata.push(("general.architecture".into(), GgufValue::Str("mistral3".into())));
        assert_eq!(ids(&f), [1, 6, 7], "tekken breaks at the case turn, BOS around the text");

        // No split named at all, same architecture: still tekken.
        let mut f = toy_kind("default", &tokens, vec![("merges", merges())]);
        f.metadata.push(("general.architecture".into(), GgufValue::Str("mistral3".into())));
        assert_eq!(ids(&f), [1, 6, 7], "silence on a Mistral 3 file is tekken too");

        // The `default` split on any other architecture is llama.cpp's.
        let mut f = toy_kind("gpt2", &tokens, vec![("pre", GgufValue::Str("default".into())), ("merges", merges())]);
        assert_eq!(ids(&f), [8], "the default split merges the word whole, no BOS");
        f.metadata.push(("general.architecture".into(), GgufValue::Str("mistral3".into())));
        assert_eq!(ids(&f), [1, 6, 7], "but on mistral3 `default` means the converter never named tekken");

        // No merges: nothing tells the kind, refused by that reason.
        let f = toy_kind("default", &tokens, vec![("pre", GgufValue::Str("default".into()))]);
        assert!(tokenizer_from_gguf(&f).unwrap_err().contains("no merges"), "refused by name");
    }

    // ---- SentencePiece proto reader + assembly ----------------------------

    fn pb_varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                return out;
            }
            out.push(byte | 0x80);
        }
    }

    fn pb_field(field: u64, wire: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = pb_varint((field << 3) | u64::from(wire));
        if wire == 2 {
            out.extend(pb_varint(payload.len() as u64));
        }
        out.extend_from_slice(payload);
        out
    }

    /// One `SentencePiece` message: piece(1)=text, score(2)=f32, type(3).
    fn pb_piece(text: &str, score: f32, kind: Option<i64>) -> Vec<u8> {
        let mut msg = pb_field(1, 2, text.as_bytes());
        msg.extend(pb_field(2, 5, &score.to_le_bytes()));
        if let Some(k) = kind {
            let k = u64::try_from(k).expect("proto enum values are non-negative");
            msg.extend(pb_field(3, 0, &pb_varint(k)));
        }
        msg
    }

    /// A tiny UNIGRAM proto: `<unk>`(UNKNOWN) `<s>`(CONTROL) then normal
    /// pieces, `unk_id = 0`, `add_dummy_prefix` + `remove_extra_whitespaces`.
    fn toy_spm(model_type: i64) -> Vec<u8> {
        let mut buf = Vec::new();
        for msg in [
            pb_piece("<unk>", 0.0, Some(SPM_TYPE_UNKNOWN)),
            pb_piece("<s>", 0.0, Some(SPM_TYPE_CONTROL)),
            pb_piece("\u{2581}", -2.0, None),
            pb_piece("\u{2581}hello", -1.0, None),
            pb_piece("hello", -3.0, None),
        ] {
            buf.extend(pb_field(1, 2, &msg));
        }
        let model_type = u64::try_from(model_type).expect("proto enum values are non-negative");
        let mut trainer = pb_field(3, 0, &pb_varint(model_type));
        trainer.extend(pb_field(40, 0, &pb_varint(0))); // unk_id
        buf.extend(pb_field(2, 2, &trainer));
        let mut norm = pb_field(3, 0, &pb_varint(1)); // add_dummy_prefix
        norm.extend(pb_field(4, 0, &pb_varint(1))); // remove_extra_whitespaces
        buf.extend(pb_field(3, 2, &norm));
        buf
    }

    fn spm_file(bytes: &[u8]) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Unique per call: parallel tests in this process must never share a
        // file (same-length protos would otherwise collide and race).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mummu-spm-test-{}-{n}.model", std::process::id()));
        std::fs::write(&path, bytes).expect("temp proto writes");
        path
    }

    #[test]
    fn toy_spm_tokenizer_encodes_with_metaspace_and_specials() {
        let path = spm_file(&toy_spm(SPM_MODEL_UNIGRAM));
        let tok = tokenizer_from_spm(&path).expect("builds");
        let _ = std::fs::remove_file(&path);

        // add_dummy_prefix: "hello" → "▁hello" → piece 3.
        let ids = tok.encode("hello", false).expect("encodes");
        assert_eq!(ids.get_ids(), &[3], "metaspace prefix + unigram pick");
        // remove_extra_whitespaces collapses the run before metaspace.
        let ids = tok.encode("hello  hello", false).expect("encodes");
        assert_eq!(ids.get_ids(), &[3, 3], "space run collapses to one");
        // The CONTROL piece is a special added token at its proto index.
        assert_eq!(tok.token_to_id("<s>"), Some(1));
        let ids = tok.encode("<s>hello", false).expect("encodes");
        assert_eq!(ids.get_ids()[0], 1, "special token is never split");
    }

    #[test]
    fn spm_rejects_unknown_type_truncation_and_bad_unk() {
        // model_type 3 = WORD — neither UNIGRAM nor BPE.
        let path = spm_file(&toy_spm(3));
        let err = tokenizer_from_spm(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.contains("not supported"),
            "WORD protos are a loud error: {err}"
        );

        let full = toy_spm(SPM_MODEL_UNIGRAM);
        let path = spm_file(&full[..full.len() - 3]);
        let err = tokenizer_from_spm(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.contains("end") || err.contains("varint"),
            "truncation is a loud error, not a panic: {err}"
        );

        // unk_id past the vocab is rejected.
        let mut buf = Vec::new();
        buf.extend(pb_field(1, 2, &pb_piece("x", 0.0, None)));
        let mut trainer = pb_field(3, 0, &pb_varint(SPM_MODEL_UNIGRAM as u64));
        trainer.extend(pb_field(40, 0, &pb_varint(7)));
        buf.extend(pb_field(2, 2, &trainer));
        let path = spm_file(&buf);
        let err = tokenizer_from_spm(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("unk_id"), "out-of-range unk_id: {err}");
    }

    /// A BPE-shaped toy proto: single chars + the merged pieces, scores
    /// encoding merge order (higher = earlier merge, the SPM convention).
    fn toy_spm_bpe() -> Vec<u8> {
        let mut buf = Vec::new();
        for msg in [
            pb_piece("<unk>", 0.0, Some(SPM_TYPE_UNKNOWN)),
            pb_piece("<s>", 0.0, Some(SPM_TYPE_CONTROL)),
            pb_piece("\u{2581}", 0.0, None),
            pb_piece("h", 0.0, None),
            pb_piece("e", 0.0, None),
            pb_piece("l", 0.0, None),
            pb_piece("o", 0.0, None),
            pb_piece("he", -1.0, None),
            pb_piece("ll", -2.0, None),
            pb_piece("llo", -3.0, None),
            pb_piece("hello", -4.0, None),
            pb_piece("\u{2581}hello", -5.0, None),
        ] {
            buf.extend(pb_field(1, 2, &msg));
        }
        let mut trainer = pb_field(3, 0, &pb_varint(SPM_MODEL_BPE as u64));
        trainer.extend(pb_field(40, 0, &pb_varint(0)));
        buf.extend(pb_field(2, 2, &trainer));
        let mut norm = pb_field(3, 0, &pb_varint(1)); // add_dummy_prefix
        norm.extend(pb_field(5, 0, &pb_varint(1))); // escape_whitespaces
        buf.extend(pb_field(3, 2, &norm));
        buf
    }

    #[test]
    fn toy_spm_bpe_merges_chain_and_decode_round_trips() {
        let path = spm_file(&toy_spm_bpe());
        let tok = tokenizer_from_spm(&path).expect("BPE proto builds");
        let _ = std::fs::remove_file(&path);

        // "hello" → prepend+escape "▁hello" → chars merge all the way up the
        // score-ordered chain (h+e, l+l, ll+o, he+llo, ▁+hello) → one piece.
        let ids = tok.encode("hello", false).expect("encodes");
        assert_eq!(ids.get_ids(), &[11], "the merge chain reaches ▁hello");
        // Decode chain strips the dummy prefix back off.
        let text = tok.decode(&[11], true).expect("decodes");
        assert_eq!(text, "hello", "Replace/Fuse/Strip decode chain");
        // The CONTROL piece is a special added token at its proto index.
        assert_eq!(tok.token_to_id("<s>"), Some(1));
    }

    #[test]
    fn spm_proto_reader_skips_unknown_fields() {
        // An unknown length-delimited field (99) + an unknown varint field
        // (98) must be skipped, leaving the known fields intact.
        let mut buf = pb_field(99, 2, b"ignored");
        buf.extend(pb_field(98, 0, &pb_varint(12345)));
        buf.extend(toy_spm(SPM_MODEL_UNIGRAM));
        let proto = parse_model_proto(&buf).expect("parses around unknown fields");
        assert_eq!(proto.pieces.len(), 5);
        assert_eq!(proto.unk_id, 0);
        assert!(proto.add_dummy_prefix);
    }

    #[test]
    fn mummu_v2_tokenizer_block_round_trips_bpe_spm_and_wordpiece() {
        // 1. Byte-level BPE
        let bpe = tokenizer_from_gguf(&toy_gguf()).expect("bpe builds");
        let bpe_block = to_mummu_block(&bpe, None, vec![3], Some("<|stop|>".into())).expect("bpe block");
        let bpe_rt = from_mummu_block(&bpe_block).expect("bpe round-trips");
        assert_eq!(
            bpe_rt.encode("<|stop|>ab", true).unwrap().get_ids(),
            bpe.encode("<|stop|>ab", true).unwrap().get_ids(),
            "BPE round-trip matches"
        );

        // 2. SentencePiece Unigram & BPE
        for (label, bytes) in [("spm-unigram", toy_spm(SPM_MODEL_UNIGRAM)), ("spm-bpe", toy_spm_bpe())] {
            let path = spm_file(&bytes);
            let spm = tokenizer_from_spm(&path).expect("spm builds");
            let _ = std::fs::remove_file(&path);
            let block = to_mummu_block(&spm, Some(1), vec![], None).expect("spm block");
            let rt = from_mummu_block(&block).expect("spm round-trips");
            assert_eq!(
                rt.encode("<s>hello", false).unwrap().get_ids(),
                spm.encode("<s>hello", false).unwrap().get_ids(),
                "{label} round-trip matches"
            );
        }

        // 3. WordPiece (BERT / nomic)
        let wp_tokens = [("[UNK]", 2), ("[CLS]", 3), ("[SEP]", 3), ("\u{2581}play", 1), ("ing", 1)];
        let wp_gguf = toy_kind("bert", &wp_tokens, vec![("seperator_token_id", GgufValue::U32(2))]);
        let wp = tokenizer_from_gguf(&wp_gguf).expect("wp builds");
        let wp_block = to_mummu_block(&wp, Some(1), vec![2], None).expect("wp block");
        let wp_rt = from_mummu_block(&wp_block).expect("wp round-trips");
        assert_eq!(
            wp_rt.encode("Playing", true).unwrap().get_ids(),
            wp.encode("Playing", true).unwrap().get_ids(),
            "WordPiece round-trip matches"
        );
    }

    #[test]
    fn mummu_v2_tokenizer_block_rejects_empty_and_out_of_vocab_ids() {
        let empty = mummu_format::TokenizerBlock {
            tokenizer_json: String::new(),
            bos_id: None,
            eos_ids: vec![],
            chat_template: None,
        };
        assert!(from_mummu_block(&empty).unwrap_err().contains("empty"));

        let bpe = tokenizer_from_gguf(&toy_gguf()).expect("bpe builds");
        let mut block = to_mummu_block(&bpe, None, vec![3], None).expect("valid block");
        block.bos_id = Some(9999);
        assert!(from_mummu_block(&block).unwrap_err().contains("bos_id"));

        block.bos_id = None;
        block.eos_ids = vec![8888];
        assert!(from_mummu_block(&block).unwrap_err().contains("eos_id"));
    }

    #[test]
    fn mistral_default_tokenizer_infers_sentencepiece_without_merges() {
        // A Mistral/Llama GGUF whose converter wrote model="default" without merges
        // but with SentencePiece scores and metaspace vocabulary falls back cleanly
        // to SentencePiece BPE instead of failing.
        let tokens = [
            ("<unk>", 2),
            ("<s>", 3),
            ("</s>", 3),
            ("\u{2581}", 1),
            ("a", 1),
            ("b", 1),
            ("ab", 1),
            ("\u{2581}ab", 1),
        ];
        let scores = GgufValue::Array(
            [0.0, 0.0, 0.0, -4.0, -5.0, -5.0, -3.0, -2.0]
                .map(GgufValue::F32)
                .to_vec(),
        );
        let f = toy_kind("default", &tokens, vec![("scores", scores), ("eos_token_id", GgufValue::U32(2))]);
        let tok = tokenizer_from_gguf(&f).expect("default with SPM scores builds");
        assert_eq!(tok.encode("ab ab", true).unwrap().get_ids(), &[1, 7, 7]);
    }

    #[test]
    fn wordpiece_handles_hf_format_multilingual_korean_hindi_and_long_words() {
        // HF-style WordPiece vocab (no U+2581 prefix, `##` continuations),
        // TOKEN_TYPE_UNKNOWN (2) for [UNK], Korean (Hangul) + Hindi (Devanagari),
        // and explicit max_input_chars_per_word.
        let tokens = [
            ("[UNK]", 2),
            ("[CLS]", 3),
            ("[SEP]", 3),
            ("한", 1),
            ("##글", 1),
            ("नम", 1),
            ("##स्ते", 1),
            ("a", 1),
            ("##a", 1),
        ];
        let f = toy_kind(
            "bert",
            &tokens,
            vec![
                ("separator_token_id", GgufValue::U32(2)),
                ("normalizer.strip_accents", GgufValue::Bool(false)),
                ("max_input_chars_per_word", GgufValue::U32(10)),
            ],
        );
        let tok = tokenizer_from_gguf(&f).expect("multilingual WordPiece builds");
        // Korean "한글" -> [CLS], "한"(3), "##글"(4), [SEP]
        assert_eq!(tok.encode("한글", true).unwrap().get_ids(), &[1, 3, 4, 2]);
        // Hindi "नमस्ते" (6 Unicode chars, 18 UTF-8 bytes) -> [CLS], "नम"(5), "##स्ते"(6), [SEP]
        assert_eq!(tok.encode("नमस्ते", true).unwrap().get_ids(), &[1, 5, 6, 2]);
        // 10-char word fits max_input_chars_per_word=10 -> splits cleanly into "a" + 9x "##a"
        let ten_a = "a".repeat(10);
        let ids_10 = tok.encode(ten_a.as_str(), false).unwrap().get_ids().to_vec();
        assert_eq!(ids_10.len(), 10);
        assert_eq!(ids_10[0], 7);
        assert!(ids_10[1..].iter().all(|&id| id == 8));
        // 11-char word exceeds max_input_chars_per_word=10 -> [UNK] (id 0)
        let eleven_a = "a".repeat(11);
        assert_eq!(tok.encode(eleven_a.as_str(), false).unwrap().get_ids(), &[0]);
    }
}
