//! Native Rust intelligence-at-sparsity evaluation judge for converted MoE
//! models (v2).
//!
//! Every converted model and sparsity level is judged strictly on task
//! intelligence — never perplexity or byte-for-byte parity:
//! - **Causal LMs:** Full 17,590 multiple-choice questions
//!   (`MMLU-test-full`, `ARC-Easy-test-full`, `ARC-Challenge-test-full`) in
//!   native prompt format, reporting accuracy, binomial standard error
//!   `SE = sqrt(p * (1 - p) / n)`, relative intelligence
//!   `I_rel = I_converted / I_original`, and bidirectional flips
//!   (`right_to_wrong`, `wrong_to_right`, `both_right`, `both_wrong`).
//! - **Retrieval (encoders, embedders, rerankers):** Top-1 accuracy and Mean
//!   Reciprocal Rank (`MRR = (1 / |Q|) * sum(1 / rank_q)`) across sparsity
//!   levels.
//! - **Speech:** Word Error Rate (`WER = (S + D + I) / N_ref` via Levenshtein
//!   word edit distance) for Whisper on LibriSpeech `test-clean` and for
//!   Kokoro end-to-end (synthesized audio transcribed by converted MoE Whisper
//!   against the input text).
//!
//! Sparsity `S` is always measured as the fraction of FFN neurons turned off
//! (`neurons_off / total_neurons`) or active FFN bytes turned off
//! (`bytes_off / total_bytes`) — never raw expert count, because v2 experts
//! have ragged `2^a` / `2^a + 2^b` widths.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::gguf::{GgufFile, GgufValue};

// ---------------------------------------------------------------------------
// Existing public multiple-choice prompt / asking API (preserved)
// ---------------------------------------------------------------------------

/// One multiple-choice question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    pub q: String,
    pub choices: Vec<String>,
    pub answer: usize,
}

/// Named sets of questions, in a fixed order.
pub type Sets = BTreeMap<String, Vec<Question>>;

/// Read `{"set": [{"q", "choices", "answer"}]}`.
///
/// # Errors
/// The file cannot be read or parsed.
pub fn read_sets(path: &Path) -> Result<Sets, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| e.to_string())
}

const LETTERS: [&str; 5] = ["A", "B", "C", "D", "E"];

/// The question as a user turn, ready for the model's answer.
#[must_use]
pub fn ask(q: &Question) -> String {
    let mut s = format!("Question: {}\n", q.q);
    for (l, c) in LETTERS.iter().zip(&q.choices) {
        s.push_str(&format!("{l}. {c}\n"));
    }
    s.push_str("Answer with the letter only.");
    s
}

/// Asking a model: its tokenizer, its start token and its chat turn.
pub struct Asker {
    tok: Tokenizer,
    bos: Option<u32>,
    arch: String,
    letters: Vec<u32>,
}

impl Asker {
    /// From the model file's own tokenizer.
    ///
    /// # Errors
    /// The tokenizer cannot be built, or a letter is not one token.
    pub fn new(f: &GgufFile) -> Result<Self, String> {
        let tok = crate::tokenizer::tokenizer_from_gguf(f)?;
        let arch = f
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or_default()
            .to_string();
        let bos = f.get("tokenizer.ggml.bos_token_id").and_then(|v| match v {
            GgufValue::U32(x) => Some(*x),
            GgufValue::I32(x) => u32::try_from(*x).ok(),
            _ => None,
        });
        let add_bos = f
            .get("tokenizer.ggml.add_bos_token")
            .is_none_or(|v| matches!(v, GgufValue::Bool(true)));
        let mut a = Self { tok, bos: bos.filter(|_| add_bos), arch, letters: Vec::new() };
        for l in LETTERS {
            let ids = a.encode(l)?;
            if ids.len() != 1 {
                return Err(format!("letter {l} is {} tokens", ids.len()));
            }
            a.letters.push(ids[0]);
        }
        Ok(a)
    }

    /// Token ids of a text, nothing added.
    ///
    /// # Errors
    /// The tokenizer fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.tok.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    }

    /// The chat turn this family is trained on.
    #[must_use]
    pub fn turn(&self, user: &str) -> String {
        match self.arch.as_str() {
            a if a.starts_with("gemma") => {
                format!("<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
            }
            "lfm2" => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
            "qwen35" | "qwen3" => {
                format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            }
            _ => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
        }
    }

    /// What ends the model's turn.
    #[must_use]
    pub fn end(&self) -> &'static str {
        if self.arch.starts_with("gemma") { "<end_of_turn>\n" } else { "<|im_end|>\n" }
    }

    /// The start token, if the family puts one before a text.
    #[must_use]
    pub const fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// Token ids of a question, start token first.
    ///
    /// # Errors
    /// The tokenizer fails.
    #[allow(clippy::cast_possible_wrap)]
    pub fn ids(&self, q: &Question) -> Result<Vec<i32>, String> {
        let mut v: Vec<i32> = self.bos.map(|b| b as i32).into_iter().collect();
        v.extend(self.encode(&self.turn(&ask(q)))?.into_iter().map(|i| i as i32));
        Ok(v)
    }

    /// The letter a model picks from its next-token log-probabilities.
    #[must_use]
    pub fn pick(&self, q: &Question, logprobs: &[f32]) -> usize {
        (0..q.choices.len())
            .max_by(|&a, &b| {
                logprobs[self.letters[a] as usize].total_cmp(&logprobs[self.letters[b] as usize])
            })
            .unwrap_or(0)
    }
}

/// Every set's answers from `model` (next-token log-probabilities of ids);
/// `only`: a set name, or several separated by commas.
///
/// # Errors
/// The tokenizer fails.
pub fn answers(
    asker: &Asker,
    sets: &Sets,
    only: Option<&str>,
    mut model: impl FnMut(&[i32]) -> Vec<f32>,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let mut out = BTreeMap::new();
    for (name, qs) in sets {
        if only.is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let mut v = Vec::with_capacity(qs.len());
        for q in qs {
            v.push(asker.pick(q, &model(&asker.ids(q)?)));
        }
        out.insert(name.clone(), v);
    }
    Ok(out)
}

/// Right answers a set, and agreement with `whole` when given.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn score(
    sets: &Sets,
    got: &BTreeMap<String, Vec<usize>>,
    whole: Option<&BTreeMap<String, Vec<usize>>>,
) -> String {
    let mut s = String::new();
    for (name, a) in got {
        let qs = &sets[name];
        let right = a.iter().zip(qs).filter(|(x, q)| **x == q.answer).count();
        s.push_str(&format!("{name} {right}/{}", qs.len()));
        if let Some(w) = whole.and_then(|w| w.get(name)) {
            let same = a.iter().zip(w).filter(|(x, y)| x == y).count();
            let denom = a.len().max(1) as f64;
            s.push_str(&format!(" (same as whole {:.1}%)", 100.0 * same as f64 / denom));
        }
        s.push_str("; ");
    }
    s
}

/// Right answers in one set.
#[must_use]
pub fn right(sets: &Sets, got: &BTreeMap<String, Vec<usize>>, name: &str) -> usize {
    got.get(name)
        .map_or(0, |a| a.iter().zip(&sets[name]).filter(|(x, q)| **x == q.answer).count())
}

// ---------------------------------------------------------------------------
// Sparsity metric S (strictly FFN neurons off or active FFN bytes off)
// ---------------------------------------------------------------------------

/// Basis on which sparsity `S` is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SparsityBasis {
    /// Fraction of FFN neurons turned off: `neurons_off / total_neurons`.
    #[default]
    Neurons,
    /// Fraction of active FFN weight bytes turned off: `bytes_off / total_bytes`.
    Bytes,
}

/// Sparsity accounting strictly over FFN neurons and active FFN bytes — never
/// raw expert count, since v2 experts have ragged `2^a` / `2^a + 2^b` widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SparsityStats {
    pub neurons_off: u64,
    pub total_neurons: u64,
    pub bytes_off: u64,
    pub total_bytes: u64,
}

impl SparsityStats {
    /// Build directly from turned-off and total neuron/byte counts.
    #[must_use]
    pub const fn new(
        neurons_off: u64,
        total_neurons: u64,
        bytes_off: u64,
        total_bytes: u64,
    ) -> Self {
        Self { neurons_off, total_neurons, bytes_off, total_bytes }
    }

    /// Build from active neuron/byte counts and totals.
    #[must_use]
    pub const fn from_active(
        active_neurons: u64,
        total_neurons: u64,
        active_bytes: u64,
        total_bytes: u64,
    ) -> Self {
        Self {
            neurons_off: total_neurons.saturating_sub(active_neurons),
            total_neurons,
            bytes_off: total_bytes.saturating_sub(active_bytes),
            total_bytes,
        }
    }

    /// Aggregate true neuron and byte sparsity across ragged experts whose
    /// widths (`2^a` or `2^a + 2^b`) and byte sizes vary per expert.
    ///
    /// # Errors
    /// Returns an error if the three slices do not have equal length.
    pub fn from_ragged_experts(
        widths: &[usize],
        bytes_per_expert: &[u64],
        active: &[bool],
    ) -> Result<Self, String> {
        if widths.len() != bytes_per_expert.len() || widths.len() != active.len() {
            return Err(format!(
                "ragged expert slice mismatch: widths={}, bytes={}, active={}",
                widths.len(),
                bytes_per_expert.len(),
                active.len()
            ));
        }
        let mut neurons_off = 0u64;
        let mut total_neurons = 0u64;
        let mut bytes_off = 0u64;
        let mut total_bytes = 0u64;
        for ((&w, &b), &is_on) in widths.iter().zip(bytes_per_expert).zip(active) {
            let w64 = w as u64;
            total_neurons = total_neurons.saturating_add(w64);
            total_bytes = total_bytes.saturating_add(b);
            if !is_on {
                neurons_off = neurons_off.saturating_add(w64);
                bytes_off = bytes_off.saturating_add(b);
            }
        }
        Ok(Self { neurons_off, total_neurons, bytes_off, total_bytes })
    }

    /// Accumulate counts across multiple tokens or layers.
    pub const fn accumulate(&mut self, other: Self) {
        self.neurons_off = self.neurons_off.saturating_add(other.neurons_off);
        self.total_neurons = self.total_neurons.saturating_add(other.total_neurons);
        self.bytes_off = self.bytes_off.saturating_add(other.bytes_off);
        self.total_bytes = self.total_bytes.saturating_add(other.total_bytes);
    }

    /// Fraction of FFN neurons turned off (`neurons_off / total_neurons`) in `[0, 1]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn neuron_sparsity(&self) -> f64 {
        if self.total_neurons == 0 {
            0.0
        } else {
            (self.neurons_off as f64 / self.total_neurons as f64).clamp(0.0, 1.0)
        }
    }

    /// Fraction of active FFN bytes turned off (`bytes_off / total_bytes`) in `[0, 1]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn byte_sparsity(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.bytes_off as f64 / self.total_bytes as f64).clamp(0.0, 1.0)
        }
    }

    /// Fraction of FFN neurons currently active (`1 - neuron_sparsity`).
    #[must_use]
    pub fn active_neuron_fraction(&self) -> f64 {
        1.0 - self.neuron_sparsity()
    }

    /// Fraction of FFN bytes currently active (`1 - byte_sparsity`).
    #[must_use]
    pub fn active_byte_fraction(&self) -> f64 {
        1.0 - self.byte_sparsity()
    }

    /// Sparsity `S` under the requested basis.
    #[must_use]
    pub fn sparsity(&self, basis: SparsityBasis) -> f64 {
        match basis {
            SparsityBasis::Neurons => self.neuron_sparsity(),
            SparsityBasis::Bytes => self.byte_sparsity(),
        }
    }
}

// ---------------------------------------------------------------------------
// Causal LM Multiple-Choice Suite (17,590 full questions) & Statistics
// ---------------------------------------------------------------------------

/// Canonical set name for full MMLU test split (14,042 questions).
pub const MMLU_TEST_FULL_NAME: &str = "MMLU-test-full";
/// Canonical set name for full ARC-Easy test split (2,376 questions).
pub const ARC_EASY_TEST_FULL_NAME: &str = "ARC-Easy-test-full";
/// Canonical set name for full ARC-Challenge test split (1,172 questions).
pub const ARC_CHALLENGE_TEST_FULL_NAME: &str = "ARC-Challenge-test-full";
/// Total questions across the full Causal LM evaluation suite.
pub const CAUSAL_LM_FULL_TOTAL: usize = 17_590;

/// Canonical datasets comprising the 17,590-question Causal LM suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum McDataset {
    MmluTestFull,
    ArcEasyTestFull,
    ArcChallengeTestFull,
}

impl McDataset {
    /// All three canonical Causal LM test splits in standard order.
    pub const ALL: [Self; 3] =
        [Self::MmluTestFull, Self::ArcEasyTestFull, Self::ArcChallengeTestFull];

    /// Canonical set name in [`Sets`].
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::MmluTestFull => MMLU_TEST_FULL_NAME,
            Self::ArcEasyTestFull => ARC_EASY_TEST_FULL_NAME,
            Self::ArcChallengeTestFull => ARC_CHALLENGE_TEST_FULL_NAME,
        }
    }

    /// Expected full test-set question count.
    #[must_use]
    pub const fn expected_count(self) -> usize {
        match self {
            Self::MmluTestFull => 14_042,
            Self::ArcEasyTestFull => 2_376,
            Self::ArcChallengeTestFull => 1_172,
        }
    }

    /// Candidate per-dataset filenames checked during local auto-detection.
    #[must_use]
    pub const fn candidate_filenames(self) -> &'static [&'static str] {
        match self {
            Self::MmluTestFull => &[
                "MMLU-test-full.json",
                "MMLU-test-full.jsonl",
                "mmlu_test_full.json",
                "mmlu_test_full.jsonl",
                "mmlu-test-full.json",
                "mmlu-test-full.jsonl",
            ],
            Self::ArcEasyTestFull => &[
                "ARC-Easy-test-full.json",
                "ARC-Easy-test-full.jsonl",
                "arc_easy_test_full.json",
                "arc_easy_test_full.jsonl",
                "arc-easy-test-full.json",
                "arc-easy-test-full.jsonl",
            ],
            Self::ArcChallengeTestFull => &[
                "ARC-Challenge-test-full.json",
                "ARC-Challenge-test-full.jsonl",
                "arc_challenge_test_full.json",
                "arc_challenge_test_full.jsonl",
                "arc-challenge-test-full.json",
                "arc-challenge-test-full.jsonl",
            ],
        }
    }
}

const COMBINED_SUITE_FILENAMES: &[&str] =
    &["causal_lm_full.json", "eval_17590.json", "questions.json", "mc_suite.json"];

/// Default local directories searched for evaluation datasets, in priority
/// order: `$MUMMU_CACHE_DIR/eval`, `~/.cache/mummu/eval`, `/mnt/deepmem`,
/// and workspace `scratch/`.
#[must_use]
pub fn default_eval_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(cache) = std::env::var("MUMMU_CACHE_DIR")
        && !cache.is_empty()
    {
        dirs.push(PathBuf::from(cache).join("eval"));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        dirs.push(PathBuf::from(xdg).join("mummu").join("eval"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        dirs.push(PathBuf::from(home).join(".cache").join("mummu").join("eval"));
    }
    dirs.push(PathBuf::from("/mnt/deepmem/eval"));
    dirs.push(PathBuf::from("/mnt/deepmem/datasets/eval"));
    dirs.push(PathBuf::from("/mnt/deepmem"));
    dirs.push(PathBuf::from("scratch/eval"));
    dirs.push(PathBuf::from("scratch"));
    dirs
}

/// Read a single dataset file formatted either as a JSON array of [`Question`]
/// or as newline-delimited JSON (JSONL, one [`Question`] per non-empty line).
///
/// # Errors
/// Returns an error if the file cannot be read or parsed.
pub fn read_question_file(path: &Path) -> Result<Vec<Question>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        serde_json::from_str(trimmed).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        let mut out = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let q: Question = serde_json::from_str(line)
                .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
            out.push(q);
        }
        Ok(out)
    }
}

/// Download a dataset file from `url` to `dest` via HTTP(S), writing
/// atomically through a sibling `.part` file.
///
/// Intended as a building block for the optional download-fallback hook passed
/// to [`load_or_fetch_causal_lm_suite`].
///
/// # Errors
/// Returns an error if the HTTP request fails, the status is non-success, or
/// the file cannot be written.
pub fn download_dataset_from_url(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let response = ureq::get(url)
        .call()
        .map_err(|e| format!("download {url}: {e}"))?;
    let mut body = Vec::new();
    response
        .into_body()
        .into_reader()
        .read_to_end(&mut body)
        .map_err(|e| format!("read response {url}: {e}"))?;
    let tmp = dest.with_extension("part");
    std::fs::write(&tmp, &body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dest).map_err(|e| format!("rename to {}: {e}", dest.display()))?;
    Ok(())
}

/// Load the full Causal LM multiple-choice suite (`MMLU-test-full`,
/// `ARC-Easy-test-full`, `ARC-Challenge-test-full`) by auto-detecting local
/// dataset files across `search_dirs` (and `cache_dir`) first, invoking the
/// optional `fetch` fallback hook only for missing datasets.
///
/// Checks both combined [`Sets`] JSON files (e.g. `causal_lm_full.json`,
/// `questions.json`) and per-dataset JSON/JSONL files.
///
/// # Errors
/// Returns an error if any dataset cannot be located locally (and `fetch` is
/// `None` or fails), or if a located file fails to parse.
pub fn load_or_fetch_causal_lm_suite<F>(
    search_dirs: &[PathBuf],
    cache_dir: &Path,
    mut fetch: Option<F>,
) -> Result<Sets, String>
where
    F: FnMut(McDataset, &Path) -> Result<(), String>,
{
    let mut dirs: Vec<PathBuf> = search_dirs.to_vec();
    if !dirs.iter().any(|d| d == cache_dir) {
        dirs.push(cache_dir.to_path_buf());
    }

    let mut out = Sets::new();

    // 1. Check combined Sets JSON files first.
    for dir in &dirs {
        for name in COMBINED_SUITE_FILENAMES {
            let candidate = dir.join(name);
            if candidate.is_file()
                && let Ok(sets) = read_sets(&candidate)
            {
                for ds in McDataset::ALL {
                    if !out.contains_key(ds.name())
                        && let Some(qs) = sets.get(ds.name())
                    {
                        out.insert(ds.name().to_string(), qs.clone());
                    }
                }
            }
        }
    }

    // 2. Check per-dataset JSON / JSONL files for anything still missing.
    for ds in McDataset::ALL {
        if out.contains_key(ds.name()) {
            continue;
        }
        'dir_loop: for dir in &dirs {
            for fname in ds.candidate_filenames() {
                let candidate = dir.join(fname);
                if candidate.is_file() {
                    let qs = read_question_file(&candidate)?;
                    out.insert(ds.name().to_string(), qs);
                    break 'dir_loop;
                }
            }
        }
    }

    // 3. Optional download-fallback hook for any dataset still missing.
    let mut missing = Vec::new();
    for ds in McDataset::ALL {
        if out.contains_key(ds.name()) {
            continue;
        }
        if let Some(hook) = fetch.as_mut() {
            let dest = cache_dir.join(format!("{}.json", ds.name()));
            hook(ds, &dest)?;
            let qs = read_question_file(&dest)?;
            out.insert(ds.name().to_string(), qs);
        } else {
            missing.push(ds.name());
        }
    }

    if !missing.is_empty() {
        let searched: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        return Err(format!(
            "missing Causal LM evaluation sets [{}] in [{}]",
            missing.join(", "),
            searched.join(", ")
        ));
    }

    Ok(out)
}

/// Binomial standard error `SE = sqrt(p * (1 - p) / n)` for an accuracy `p`
/// measured over `n` independent trials.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn binomial_se(accuracy: f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let p = accuracy.clamp(0.0, 1.0);
    (p * (1.0 - p) / n as f64).sqrt()
}

/// Relative intelligence ratio `I_rel = I_converted / I_original`.
///
/// If `original <= 0.0`, returns `1.0` when `converted >= original` and `0.0`
/// otherwise so zero-baseline edge cases never produce `NaN` or `inf`.
#[must_use]
pub fn relative_intelligence(converted: f64, original: f64) -> f64 {
    if original <= 0.0 {
        if converted >= original { 1.0 } else { 0.0 }
    } else {
        converted / original
    }
}

/// Bidirectional correctness flip counts comparing a converted model against
/// the original dense model on identical questions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BidirectionalFlips {
    pub both_right: usize,
    pub both_wrong: usize,
    pub right_to_wrong: usize,
    pub wrong_to_right: usize,
}

impl BidirectionalFlips {
    /// Record a single question's correctness transition from original to
    /// converted.
    pub const fn record(&mut self, orig_right: bool, conv_right: bool) {
        match (orig_right, conv_right) {
            (true, true) => self.both_right += 1,
            (false, false) => self.both_wrong += 1,
            (true, false) => self.right_to_wrong += 1,
            (false, true) => self.wrong_to_right += 1,
        }
    }

    /// Accumulate another flip table into `self`.
    pub const fn accumulate(&mut self, other: Self) {
        self.both_right += other.both_right;
        self.both_wrong += other.both_wrong;
        self.right_to_wrong += other.right_to_wrong;
        self.wrong_to_right += other.wrong_to_right;
    }

    /// Total questions compared.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.both_right + self.both_wrong + self.right_to_wrong + self.wrong_to_right
    }

    /// Net accuracy gain in question count (`wrong_to_right - right_to_wrong`).
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn net_gain(&self) -> isize {
        self.wrong_to_right as isize - self.right_to_wrong as isize
    }

    /// Fraction of questions whose correctness flipped in either direction.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn flip_rate(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            (self.right_to_wrong + self.wrong_to_right) as f64 / total as f64
        }
    }

    /// Fraction of questions where both models had the same correctness outcome.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn correctness_agreement(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            (self.both_right + self.both_wrong) as f64 / total as f64
        }
    }
}

/// Evaluation report for one multiple-choice dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McSetReport {
    pub name: String,
    pub total: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub se: f64,
    pub original_accuracy: Option<f64>,
    pub relative_intelligence: Option<f64>,
    pub flips: Option<BidirectionalFlips>,
    pub choice_agreement: Option<f64>,
}

/// Aggregate evaluation report across a full multiple-choice suite at a single
/// sparsity level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McSuiteReport {
    pub sets: BTreeMap<String, McSetReport>,
    pub total: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub se: f64,
    pub original_accuracy: Option<f64>,
    pub relative_intelligence: Option<f64>,
    pub flips: Option<BidirectionalFlips>,
    pub sparsity: SparsityStats,
}

/// Evaluate one multiple-choice set, computing accuracy, binomial SE, relative
/// intelligence ratio `I_rel`, bidirectional flips, and exact choice agreement.
///
/// # Errors
/// Returns an error if `got` or `original` length does not match `questions`.
#[allow(clippy::cast_precision_loss)]
pub fn evaluate_mc_set(
    name: &str,
    questions: &[Question],
    got: &[usize],
    original: Option<&[usize]>,
) -> Result<McSetReport, String> {
    if got.len() != questions.len() {
        return Err(format!(
            "{name}: got {} answers for {} questions",
            got.len(),
            questions.len()
        ));
    }
    if let Some(orig) = original
        && orig.len() != questions.len()
    {
        return Err(format!(
            "{name}: original has {} answers for {} questions",
            orig.len(),
            questions.len()
        ));
    }

    let total = questions.len();
    let correct = got.iter().zip(questions).filter(|(g, q)| **g == q.answer).count();
    let accuracy = if total == 0 { 0.0 } else { correct as f64 / total as f64 };
    let se = binomial_se(accuracy, total);

    let (original_accuracy, rel_intel, flips, choice_agreement) = if let Some(orig) = original {
        let mut orig_correct = 0usize;
        let mut same_choice = 0usize;
        let mut f = BidirectionalFlips::default();
        for ((&g, &o), q) in got.iter().zip(orig).zip(questions) {
            let orig_right = o == q.answer;
            let conv_right = g == q.answer;
            if orig_right {
                orig_correct += 1;
            }
            if g == o {
                same_choice += 1;
            }
            f.record(orig_right, conv_right);
        }
        let orig_acc = if total == 0 { 0.0 } else { orig_correct as f64 / total as f64 };
        let agree = if total == 0 { 0.0 } else { same_choice as f64 / total as f64 };
        (
            Some(orig_acc),
            Some(relative_intelligence(accuracy, orig_acc)),
            Some(f),
            Some(agree),
        )
    } else {
        (None, None, None, None)
    };

    Ok(McSetReport {
        name: name.to_string(),
        total,
        correct,
        accuracy,
        se,
        original_accuracy,
        relative_intelligence: rel_intel,
        flips,
        choice_agreement,
    })
}

/// Evaluate all answered sets in a multiple-choice suite and compute aggregate
/// accuracy, SE, `I_rel`, and bidirectional flips across all questions.
///
/// # Errors
/// Returns an error if a set in `got` is absent from `sets` or has mismatched
/// answer counts.
#[allow(clippy::cast_precision_loss)]
pub fn evaluate_mc_suite(
    sets: &Sets,
    got: &BTreeMap<String, Vec<usize>>,
    original: Option<&BTreeMap<String, Vec<usize>>>,
    sparsity: SparsityStats,
) -> Result<McSuiteReport, String> {
    let mut reports = BTreeMap::new();
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut orig_correct_total = 0usize;
    let mut all_have_original = original.is_some() && !got.is_empty();
    let mut agg_flips = BidirectionalFlips::default();

    for (name, answers_vec) in got {
        let qs = sets
            .get(name)
            .ok_or_else(|| format!("set '{name}' present in answers but missing from suite"))?;
        let orig_slice = original.and_then(|o| o.get(name)).map(Vec::as_slice);
        if orig_slice.is_none() {
            all_have_original = false;
        }
        let rep = evaluate_mc_set(name, qs, answers_vec, orig_slice)?;
        total += rep.total;
        correct += rep.correct;
        if let Some(f) = rep.flips {
            orig_correct_total += f.both_right + f.right_to_wrong;
            agg_flips.accumulate(f);
        }
        reports.insert(name.clone(), rep);
    }

    let accuracy = if total == 0 { 0.0 } else { correct as f64 / total as f64 };
    let se = binomial_se(accuracy, total);
    let (original_accuracy, rel_intel, flips) = if all_have_original {
        let orig_acc = if total == 0 { 0.0 } else { orig_correct_total as f64 / total as f64 };
        (Some(orig_acc), Some(relative_intelligence(accuracy, orig_acc)), Some(agg_flips))
    } else {
        (None, None, None)
    };

    Ok(McSuiteReport {
        sets: reports,
        total,
        correct,
        accuracy,
        se,
        original_accuracy,
        relative_intelligence: rel_intel,
        flips,
        sparsity,
    })
}

// ---------------------------------------------------------------------------
// Retrieval Benchmark (Encoders, Embedders, Rerankers)
// ---------------------------------------------------------------------------

/// One retrieval or reranking query with candidate similarity/relevance scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalQuery {
    /// Index of the relevant (ground-truth) document in `scores`.
    pub relevant_idx: usize,
    /// Relevance scores per candidate document (higher is better).
    pub scores: Vec<f32>,
}

/// Evaluation report for an encoder, embedder, or reranker at a single
/// sparsity level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalReport {
    pub queries: usize,
    pub top1_hits: usize,
    pub top1_accuracy: f64,
    pub top1_se: f64,
    pub mrr: f64,
    pub original_top1_accuracy: Option<f64>,
    pub original_mrr: Option<f64>,
    pub relative_top1: Option<f64>,
    pub relative_mrr: Option<f64>,
    pub sparsity: SparsityStats,
}

impl RetrievalReport {
    /// Conservative relative intelligence across retrieval metrics: minimum of
    /// relative Top-1 and relative MRR when an original baseline is attached.
    #[must_use]
    pub fn relative_intelligence(&self) -> Option<f64> {
        match (self.relative_top1, self.relative_mrr) {
            (Some(t1), Some(mrr)) => Some(t1.min(mrr)),
            _ => None,
        }
    }
}

/// Compute the 1-based rank of `relevant_idx` in `scores` (higher score =
/// better rank).
///
/// Uses pessimistic tie-breaking (`other >= target` ranks ahead of `target`)
/// so a collapsed constant-output model cannot receive rank 1. Non-finite target
/// scores receive worst rank (`scores.len()`).
#[must_use]
pub fn retrieval_rank(scores: &[f32], relevant_idx: usize) -> Option<usize> {
    let &target = scores.get(relevant_idx)?;
    if !target.is_finite() {
        return Some(scores.len());
    }
    let ahead = scores
        .iter()
        .enumerate()
        .filter(|&(i, &s)| i != relevant_idx && s.is_finite() && s >= target)
        .count();
    Some(ahead + 1)
}

/// Evaluate Top-1 accuracy and Mean Reciprocal Rank
/// (`MRR = (1 / |Q|) * sum(1 / rank_q)`) across retrieval queries.
///
/// # Errors
/// Returns an error if any query has an out-of-bounds `relevant_idx`.
#[allow(clippy::cast_precision_loss)]
pub fn evaluate_retrieval(
    queries: &[RetrievalQuery],
    original: Option<&RetrievalReport>,
    sparsity: SparsityStats,
) -> Result<RetrievalReport, String> {
    let mut top1_hits = 0usize;
    let mut rr_sum = 0.0f64;

    for (idx, q) in queries.iter().enumerate() {
        let rank = retrieval_rank(&q.scores, q.relevant_idx).ok_or_else(|| {
            format!(
                "retrieval query {idx}: relevant_idx {} out of bounds for {} candidates",
                q.relevant_idx,
                q.scores.len()
            )
        })?;
        if rank == 1 {
            top1_hits += 1;
        }
        rr_sum += 1.0 / rank as f64;
    }

    let n = queries.len();
    let top1_accuracy = if n == 0 { 0.0 } else { top1_hits as f64 / n as f64 };
    let top1_se = binomial_se(top1_accuracy, n);
    let mrr = if n == 0 { 0.0 } else { rr_sum / n as f64 };

    let (original_top1_accuracy, original_mrr, relative_top1, relative_mrr) =
        if let Some(orig) = original {
            (
                Some(orig.top1_accuracy),
                Some(orig.mrr),
                Some(relative_intelligence(top1_accuracy, orig.top1_accuracy)),
                Some(relative_intelligence(mrr, orig.mrr)),
            )
        } else {
            (None, None, None, None)
        };

    Ok(RetrievalReport {
        queries: n,
        top1_hits,
        top1_accuracy,
        top1_se,
        mrr,
        original_top1_accuracy,
        original_mrr,
        relative_top1,
        relative_mrr,
        sparsity,
    })
}

// ---------------------------------------------------------------------------
// Speech Benchmarks (Whisper LibriSpeech test-clean & Kokoro End-to-End WER)
// ---------------------------------------------------------------------------

/// Normalize text into lowercased word tokens for standard speech WER scoring.
#[must_use]
pub fn normalize_words(text: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '\'' {
            for lc in ch.to_lowercase() {
                cleaned.push(lc);
            }
        } else {
            cleaned.push(' ');
        }
    }
    cleaned
        .split_whitespace()
        .map(|w| w.trim_matches('\''))
        .filter(|w| !w.is_empty())
        .map(ToString::to_string)
        .collect()
}

/// Word-level Levenshtein edit counts `(S, D, I)` against `N_ref` reference
/// words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WordEditCounts {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_words: usize,
}

impl WordEditCounts {
    /// Accumulate another utterance's edit counts into `self`.
    pub const fn accumulate(&mut self, other: Self) {
        self.substitutions += other.substitutions;
        self.deletions += other.deletions;
        self.insertions += other.insertions;
        self.reference_words += other.reference_words;
    }

    /// Total edit operations `S + D + I`.
    #[must_use]
    pub const fn total_edits(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }

    /// Word Error Rate `WER = (S + D + I) / N_ref`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn wer(&self) -> f64 {
        if self.reference_words == 0 {
            if self.total_edits() == 0 { 0.0 } else { 1.0 }
        } else {
            self.total_edits() as f64 / self.reference_words as f64
        }
    }

    /// Word accuracy `max(0, 1 - WER)` in `[0, 1]` for relative intelligence
    /// gating.
    #[must_use]
    pub fn word_accuracy(&self) -> f64 {
        (1.0 - self.wer()).clamp(0.0, 1.0)
    }
}

/// Exact Levenshtein word edit distance decomposing into substitutions `S`,
/// deletions `D`, and insertions `I`.
#[must_use]
pub fn word_edit_distance<R: AsRef<str>, H: AsRef<str>>(
    reference: &[R],
    hypothesis: &[H],
) -> WordEditCounts {
    let n = reference.len();
    let m = hypothesis.len();
    // DP state per cell: (total_edits, S, D, I).
    let mut prev: Vec<(usize, usize, usize, usize)> =
        (0..=m).map(|j| (j, 0, 0, j)).collect();
    let mut curr = vec![(0usize, 0usize, 0usize, 0usize); m + 1];

    for i in 1..=n {
        curr[0] = (i, 0, i, 0);
        let r_word = reference[i - 1].as_ref();
        for j in 1..=m {
            let h_word = hypothesis[j - 1].as_ref();
            let sub_cost = usize::from(r_word != h_word);
            let diag = (
                prev[j - 1].0 + sub_cost,
                prev[j - 1].1 + sub_cost,
                prev[j - 1].2,
                prev[j - 1].3,
            );
            let del = (prev[j].0 + 1, prev[j].1, prev[j].2 + 1, prev[j].3);
            let ins = (curr[j - 1].0 + 1, curr[j - 1].1, curr[j - 1].2, curr[j - 1].3 + 1);
            curr[j] = if diag.0 <= del.0 && diag.0 <= ins.0 {
                diag
            } else if del.0 <= ins.0 {
                del
            } else {
                ins
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let (_, substitutions, deletions, insertions) = prev[m];
    WordEditCounts { substitutions, deletions, insertions, reference_words: n }
}

/// One speech evaluation utterance (reference text and transcribed hypothesis).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechSample {
    pub id: String,
    pub reference: String,
    pub hypothesis: String,
}

/// Which speech benchmark produced a [`SpeechReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechBenchmarkKind {
    /// Whisper ASR evaluated on LibriSpeech `test-clean`.
    WhisperLibriSpeechTestClean,
    /// Kokoro TTS evaluated end-to-end by transcribing synthesized audio via
    /// converted MoE Whisper against the input text.
    KokoroEndToEnd,
}

/// Speech WER and intelligence report at a single sparsity level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechReport {
    pub kind: SpeechBenchmarkKind,
    pub utterances: usize,
    pub edits: WordEditCounts,
    pub wer: f64,
    pub word_accuracy: f64,
    pub original_wer: Option<f64>,
    pub relative_intelligence: Option<f64>,
    pub sparsity: SparsityStats,
}

fn evaluate_speech(
    kind: SpeechBenchmarkKind,
    samples: &[SpeechSample],
    original_wer: Option<f64>,
    sparsity: SparsityStats,
) -> SpeechReport {
    let mut edits = WordEditCounts::default();
    for s in samples {
        let ref_words = normalize_words(&s.reference);
        let hyp_words = normalize_words(&s.hypothesis);
        edits.accumulate(word_edit_distance(&ref_words, &hyp_words));
    }
    let wer = edits.wer();
    let word_accuracy = edits.word_accuracy();
    let rel_intel = original_wer.map(|orig_wer| {
        let orig_acc = (1.0 - orig_wer).clamp(0.0, 1.0);
        relative_intelligence(word_accuracy, orig_acc)
    });

    SpeechReport {
        kind,
        utterances: samples.len(),
        edits,
        wer,
        word_accuracy,
        original_wer,
        relative_intelligence: rel_intel,
        sparsity,
    }
}

/// Evaluate Whisper ASR on LibriSpeech `test-clean` reference/hypothesis pairs.
#[must_use]
pub fn evaluate_whisper_librispeech(
    samples: &[SpeechSample],
    original_wer: Option<f64>,
    sparsity: SparsityStats,
) -> SpeechReport {
    evaluate_speech(SpeechBenchmarkKind::WhisperLibriSpeechTestClean, samples, original_wer, sparsity)
}

/// Evaluate Kokoro TTS from pre-transcribed `(input_text, whisper_transcript)`
/// samples.
#[must_use]
pub fn evaluate_kokoro_transcripts(
    samples: &[SpeechSample],
    original_wer: Option<f64>,
    sparsity: SparsityStats,
) -> SpeechReport {
    evaluate_speech(SpeechBenchmarkKind::KokoroEndToEnd, samples, original_wer, sparsity)
}

/// Evaluate Kokoro TTS end-to-end by invoking `synthesize_and_transcribe`
/// (Kokoro synthesis followed by converted MoE Whisper transcription) on each
/// `(id, input_text)` pair and computing corpus WER against the input text.
///
/// # Errors
/// Returns an error if `synthesize_and_transcribe` fails on any utterance.
pub fn evaluate_kokoro_e2e(
    inputs: &[(String, String)],
    mut synthesize_and_transcribe: impl FnMut(&str) -> Result<String, String>,
    original_wer: Option<f64>,
    sparsity: SparsityStats,
) -> Result<SpeechReport, String> {
    let mut samples = Vec::with_capacity(inputs.len());
    for (id, text) in inputs {
        let transcript = synthesize_and_transcribe(text)
            .map_err(|e| format!("kokoro e2e '{id}': {e}"))?;
        samples.push(SpeechSample {
            id: id.clone(),
            reference: text.clone(),
            hypothesis: transcript,
        });
    }
    Ok(evaluate_kokoro_transcripts(&samples, original_wer, sparsity))
}

// ---------------------------------------------------------------------------
// Naturally Driven Pass / Target Intelligence-at-Sparsity Gate
// ---------------------------------------------------------------------------

/// One evaluated point on a model's `(S, I_rel)` Pareto curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparsityPoint {
    pub sparsity: SparsityStats,
    pub relative_intelligence: f64,
}

impl SparsityPoint {
    /// Construct a point from measured [`SparsityStats`] and `I_rel`.
    #[must_use]
    pub const fn new(sparsity: SparsityStats, relative_intelligence: f64) -> Self {
        Self { sparsity, relative_intelligence }
    }
}

/// Estimated Pareto knee on an `(S, I_rel)` curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParetoKnee {
    /// Sparsity `S_knee` at the detected knee.
    pub sparsity: f64,
    /// Relative intelligence `I_rel(S_knee)` at the detected knee.
    pub relative_intelligence: f64,
    /// Maximum-curvature elbow sparsity (Kneedle perpendicular distance), when
    /// the curve has at least 3 distinct points.
    pub curvature_elbow_sparsity: Option<f64>,
}

/// Estimate the Pareto knee `S_knee` from an `(S, I_rel)` curve.
///
/// Primary knee: the largest sparsity `S` in the contiguous low-sparsity
/// passing prefix where `I_rel >= threshold` (i.e. largest `S` before `I_rel`
/// drops below `threshold`). Also computes the maximum-curvature elbow
/// (maximum perpendicular distance above the endpoint chord in normalized
/// `[0, 1]^2` space), which is used as fallback if no point meets `threshold`.
#[must_use]
pub fn estimate_pareto_knee(curve: &[(f64, f64)], threshold: f64) -> Option<ParetoKnee> {
    if curve.is_empty() {
        return None;
    }
    let mut pts: Vec<(f64, f64)> = curve
        .iter()
        .copied()
        .filter(|(s, i)| s.is_finite() && i.is_finite())
        .collect();
    if pts.is_empty() {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Curvature elbow via Kneedle (max signed distance above the chord from
    // first to last point in normalized [0, 1]^2 coordinates).
    let curvature_elbow = if pts.len() >= 3 {
        let (s_min, s_max) = (pts[0].0, pts[pts.len() - 1].0);
        let i_min = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let i_max = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let ds = s_max - s_min;
        let di = i_max - i_min;
        if ds > 1e-12 && di > 1e-12 {
            let norm = |p: (f64, f64)| ((p.0 - s_min) / ds, (p.1 - i_min) / di);
            let p0 = norm(pts[0]);
            let p1 = norm(pts[pts.len() - 1]);
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let chord_len = dx.hypot(dy);
            if chord_len > 1e-12 {
                let mut best: Option<(usize, f64)> = None;
                for (idx, &pt) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
                    let pn = norm(pt);
                    // Signed perpendicular distance above the chord (positive
                    // when the curve stays high and bends downward at `pt`).
                    let signed = ((pn.1 - p0.1) * dx - (pn.0 - p0.0) * dy) / chord_len;
                    if best.is_none_or(|(_, b)| signed > b) {
                        best = Some((idx, signed));
                    }
                }
                best.and_then(|(idx, dist)| (dist > 0.0).then_some(pts[idx]))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // Largest sparsity before I_rel drops below `threshold`.
    let mut threshold_knee: Option<(f64, f64)> = None;
    for &(s, i_rel) in &pts {
        if i_rel >= threshold {
            threshold_knee = Some((s, i_rel));
        } else if threshold_knee.is_some() {
            break;
        }
    }

    let (sparsity, relative_intelligence) = threshold_knee
        .or(curvature_elbow)
        .unwrap_or(pts[0]);

    Some(ParetoKnee {
        sparsity,
        relative_intelligence,
        curvature_elbow_sparsity: curvature_elbow.map(|p| p.0),
    })
}

/// Gate classification tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateTier {
    /// Failed all-on fidelity or fell below hardware speed break-even sparsity.
    Fail,
    /// "Good": `I_rel(0) >= 0.97` and `I_rel(S_knee) >= 0.97` with `S_knee > S_min`.
    Pass,
    /// "Great": `Pass`, `I_rel(S) >= 0.97` at `S >= 0.50`, and (when supplied)
    /// strictly beats the next-smaller dense reference model at `S >= 0.75`.
    Target,
}

/// Detailed verdict from [`IntelligenceGate::evaluate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    pub tier: GateTier,
    pub all_on_relative_intelligence: Option<f64>,
    pub all_on_ok: bool,
    pub knee: Option<ParetoKnee>,
    pub knee_ok: bool,
    pub target_sparsity_ok: bool,
    pub beats_smaller_dense: Option<bool>,
    pub reasons: Vec<String>,
}

/// Naturally driven Pass / Target intelligence-at-sparsity gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IntelligenceGate {
    /// Minimum relative intelligence required at all-on and at `S_knee` (default `0.97`).
    pub min_relative_intelligence: f64,
    /// Hardware speed break-even sparsity `S_min` vs. unmodified dense (default `0.35`).
    pub min_break_even_sparsity: f64,
    /// Target sparsity for the "Great" tier (default `0.50`).
    pub target_sparsity: f64,
    /// High-sparsity checkpoint for beating the next-smaller dense model (default `0.75`).
    pub beat_smaller_sparsity: f64,
    /// Basis used to read sparsity `S` from [`SparsityStats`].
    pub sparsity_basis: SparsityBasis,
}

impl Default for IntelligenceGate {
    fn default() -> Self {
        Self {
            min_relative_intelligence: 0.97,
            min_break_even_sparsity: 0.35,
            target_sparsity: 0.50,
            beat_smaller_sparsity: 0.75,
            sparsity_basis: SparsityBasis::Neurons,
        }
    }
}

impl IntelligenceGate {
    /// Create a gate with a specific hardware speed break-even `S_min` (e.g. `0.35..=0.50`).
    #[must_use]
    pub fn with_break_even(min_break_even_sparsity: f64) -> Self {
        Self { min_break_even_sparsity, ..Self::default() }
    }

    /// Evaluate a model's `(S, I_rel)` curve against the Pass ("Good") and
    /// Target ("Great") criteria.
    ///
    /// `next_smaller_dense_rel_intel` is the next-smaller dense model's
    /// intelligence expressed relative to the original full model
    /// (`I_smaller_dense / I_original`). When `Some`, achieving `Target`
    /// requires `I_rel(S) > next_smaller_dense_rel_intel` at some evaluated
    /// `S >= self.beat_smaller_sparsity`.
    #[must_use]
    pub fn evaluate(
        &self,
        curve: &[SparsityPoint],
        next_smaller_dense_rel_intel: Option<f64>,
    ) -> GateVerdict {
        let mut pts: Vec<(f64, f64)> = curve
            .iter()
            .map(|p| (p.sparsity.sparsity(self.sparsity_basis), p.relative_intelligence))
            .filter(|(s, i)| s.is_finite() && i.is_finite())
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut reasons = Vec::new();

        // 1. All-on fidelity: I_rel(0) >= 0.97.
        let all_on = pts.first().filter(|(s, _)| *s <= 1e-6).map(|(_, i)| *i);
        let all_on_ok = all_on.is_some_and(|i| i >= self.min_relative_intelligence);
        match all_on {
            None => reasons.push("missing all-on (S = 0) evaluation point".to_string()),
            Some(i) if !all_on_ok => reasons.push(format!(
                "all-on fidelity I_rel(0) = {i:.4} < {:.4}",
                self.min_relative_intelligence
            )),
            Some(_) => {}
        }

        // 2. Pareto knee: I_rel(S_knee) >= 0.97 with S_knee > S_min.
        let knee = estimate_pareto_knee(&pts, self.min_relative_intelligence);
        let knee_ok = knee.is_some_and(|k| {
            k.relative_intelligence >= self.min_relative_intelligence
                && k.sparsity > self.min_break_even_sparsity
        });
        match knee {
            None => reasons.push("empty sparsity curve: cannot estimate Pareto knee".to_string()),
            Some(k) if !knee_ok => reasons.push(format!(
                "Pareto knee S_knee = {:.4} (I_rel = {:.4}) fails S_knee > {:.4} at I_rel >= {:.4}",
                k.sparsity,
                k.relative_intelligence,
                self.min_break_even_sparsity,
                self.min_relative_intelligence
            )),
            Some(_) => {}
        }

        // 3. Target ("Great") tier: I_rel(S) >= 0.97 at S >= 0.50.
        let target_sparsity_ok = pts.iter().any(|&(s, i)| {
            s >= self.target_sparsity && i >= self.min_relative_intelligence
        });

        // 4. Optional high-sparsity check: strictly beats next-smaller dense at S >= 0.75.
        let beats_smaller_dense = next_smaller_dense_rel_intel.map(|smaller_ref| {
            pts.iter()
                .any(|&(s, i)| s >= self.beat_smaller_sparsity && i > smaller_ref)
        });

        let pass = all_on_ok && knee_ok;
        let target = pass
            && target_sparsity_ok
            && beats_smaller_dense.unwrap_or(true);

        let tier = if target {
            GateTier::Target
        } else if pass {
            if !target_sparsity_ok {
                reasons.push(format!(
                    "passed Good gate, but did not reach I_rel >= {:.4} at S >= {:.2}",
                    self.min_relative_intelligence, self.target_sparsity
                ));
            }
            if beats_smaller_dense == Some(false) {
                reasons.push(format!(
                    "passed Good gate, but did not beat next-smaller dense reference at S >= {:.2}",
                    self.beat_smaller_sparsity
                ));
            }
            GateTier::Pass
        } else {
            GateTier::Fail
        };

        GateVerdict {
            tier,
            all_on_relative_intelligence: all_on,
            all_on_ok,
            knee,
            knee_ok,
            target_sparsity_ok,
            beats_smaller_dense,
            reasons,
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "expected {a} ≈ {b} (tol {tol})");
    }

    #[test]
    fn sparsity_stats_uses_ragged_neurons_and_bytes_not_expert_count() {
        // 4 experts with ragged 2^a / 2^a + 2^b widths: [512, 256, 128, 64+32=96].
        // Total neurons = 992, total bytes = 9920.
        // Turning off only expert 0 (1 of 4 experts = 25% of experts) actually
        // turns off 512 / 992 ≈ 51.61% of neurons!
        let widths = [512, 256, 128, 96];
        let bytes = [5120, 2560, 1280, 960];
        let active = [false, true, true, true];
        let s = SparsityStats::from_ragged_experts(&widths, &bytes, &active).unwrap();
        assert_eq!(s.neurons_off, 512);
        assert_eq!(s.total_neurons, 992);
        assert_eq!(s.bytes_off, 5120);
        assert_eq!(s.total_bytes, 9920);
        approx_eq(s.neuron_sparsity(), 512.0 / 992.0, 1e-12);
        approx_eq(s.byte_sparsity(), 5120.0 / 9920.0, 1e-12);
        approx_eq(s.active_neuron_fraction(), 480.0 / 992.0, 1e-12);
        // Distinct byte vs neuron sparsity when experts have different quantization precisions.
        let mixed_bytes = [2560, 2560, 1280, 960]; // Q4 on expert 0, Q8 on others
        let s_mixed = SparsityStats::from_ragged_experts(&widths, &mixed_bytes, &active).unwrap();
        approx_eq(s_mixed.neuron_sparsity(), 512.0 / 992.0, 1e-12);
        approx_eq(s_mixed.byte_sparsity(), 2560.0 / 7360.0, 1e-12);
        assert!((s_mixed.neuron_sparsity() - s_mixed.byte_sparsity()).abs() > 0.15);

        // Accumulation across layers/tokens.
        let mut acc = SparsityStats::from_active(300, 1000, 600, 2000);
        acc.accumulate(SparsityStats::from_active(500, 1000, 1000, 2000));
        approx_eq(acc.neuron_sparsity(), 1200.0 / 2000.0, 1e-12);
        approx_eq(acc.byte_sparsity(), 2400.0 / 4000.0, 1e-12);

        // Zero-total safety.
        let empty = SparsityStats::default();
        approx_eq(empty.neuron_sparsity(), 0.0, 1e-12);
        approx_eq(empty.byte_sparsity(), 0.0, 1e-12);
    }

    #[test]
    fn binomial_se_and_relative_intelligence_math() {
        approx_eq(binomial_se(0.5, 100), 0.05, 1e-12);
        approx_eq(binomial_se(0.8, 1000), (0.8 * 0.2 / 1000.0_f64).sqrt(), 1e-12);
        approx_eq(binomial_se(1.0, 500), 0.0, 1e-12);
        approx_eq(binomial_se(0.0, 500), 0.0, 1e-12);
        approx_eq(binomial_se(0.5, 0), 0.0, 1e-12);

        approx_eq(relative_intelligence(0.776, 0.8), 0.97, 1e-12);
        approx_eq(relative_intelligence(0.0, 0.0), 1.0, 1e-12);
    }

    #[test]
    fn bidirectional_flips_and_mc_suite_evaluation() {
        let qs_a = vec![
            Question { q: "q0".into(), choices: vec!["a".into(), "b".into()], answer: 0 },
            Question { q: "q1".into(), choices: vec!["a".into(), "b".into()], answer: 1 },
            Question { q: "q2".into(), choices: vec!["a".into(), "b".into()], answer: 0 },
            Question { q: "q3".into(), choices: vec!["a".into(), "b".into()], answer: 1 },
        ];
        let qs_b = vec![
            Question { q: "q4".into(), choices: vec!["a".into(), "b".into()], answer: 0 },
            Question { q: "q5".into(), choices: vec!["a".into(), "b".into()], answer: 1 },
        ];
        let mut sets = Sets::new();
        sets.insert("ARC-Easy-test-full".into(), qs_a);
        sets.insert("ARC-Challenge-test-full".into(), qs_b);

        // Original:
        // ARC-Easy: [0(R), 1(R), 1(W), 0(W)] -> 2/4
        // ARC-Chal: [0(R), 0(W)] -> 1/2
        // Total original: 3/6 = 0.50
        let mut orig = BTreeMap::new();
        orig.insert("ARC-Easy-test-full".into(), vec![0, 1, 1, 0]);
        orig.insert("ARC-Challenge-test-full".into(), vec![0, 0]);

        // Converted:
        // ARC-Easy: [0(R->R), 0(R->W), 0(W->R), 0(W->W)] -> 2/4
        // ARC-Chal: [0(R->R), 1(W->R)] -> 2/2
        // Total converted: 4/6
        let mut got = BTreeMap::new();
        got.insert("ARC-Easy-test-full".into(), vec![0, 0, 0, 0]);
        got.insert("ARC-Challenge-test-full".into(), vec![0, 1]);

        let sparsity = SparsityStats::from_active(500, 1000, 5000, 10_000);
        let rep = evaluate_mc_suite(&sets, &got, Some(&orig), sparsity).unwrap();

        assert_eq!(rep.total, 6);
        assert_eq!(rep.correct, 4);
        approx_eq(rep.accuracy, 4.0 / 6.0, 1e-12);
        approx_eq(rep.se, binomial_se(4.0 / 6.0, 6), 1e-12);
        approx_eq(rep.original_accuracy.unwrap(), 0.5, 1e-12);
        approx_eq(rep.relative_intelligence.unwrap(), (4.0 / 6.0) / 0.5, 1e-12);

        let flips = rep.flips.unwrap();
        assert_eq!(flips.both_right, 2);
        assert_eq!(flips.both_wrong, 1);
        assert_eq!(flips.right_to_wrong, 1);
        assert_eq!(flips.wrong_to_right, 2);
        assert_eq!(flips.total(), 6);
        assert_eq!(flips.net_gain(), 1);
        approx_eq(flips.flip_rate(), 3.0 / 6.0, 1e-12);
        approx_eq(flips.correctness_agreement(), 3.0 / 6.0, 1e-12);

        // Verify legacy helpers stay intact.
        assert_eq!(right(&sets, &got, "ARC-Easy-test-full"), 2);
        let summary = score(&sets, &got, Some(&orig));
        assert!(summary.contains("ARC-Easy-test-full 2/4"));
        assert!(ask(&sets["ARC-Easy-test-full"][0]).contains("Answer with the letter only."));
    }

    #[test]
    fn canonical_causal_lm_counts_sum_to_17590_and_loader_falls_back_cleanly() {
        let sum: usize = McDataset::ALL.iter().map(|d| d.expected_count()).sum();
        assert_eq!(sum, CAUSAL_LM_FULL_TOTAL);
        assert_eq!(sum, 17_590);

        let tmp = std::env::temp_dir().join(format!(
            "mummu-judge-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let local_dir = tmp.join("local");
        let cache_dir = tmp.join("cache");
        std::fs::create_dir_all(&local_dir).unwrap();

        // Put MMLU as JSON array and ARC-Easy as JSONL locally; leave ARC-Challenge to fetch hook.
        let sample_q = Question {
            q: "2+2?".into(),
            choices: vec!["3".into(), "4".into()],
            answer: 1,
        };
        std::fs::write(
            local_dir.join("mmlu_test_full.json"),
            serde_json::to_string(&vec![sample_q.clone()]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            local_dir.join("ARC-Easy-test-full.jsonl"),
            format!("{}\n", serde_json::to_string(&sample_q).unwrap()),
        )
        .unwrap();

        let mut fetched = Vec::new();
        let suite = load_or_fetch_causal_lm_suite(
            std::slice::from_ref(&local_dir),
            &cache_dir,
            Some(|ds: McDataset, dest: &Path| {
                fetched.push(ds);
                if let Some(p) = dest.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::write(
                    dest,
                    serde_json::to_string(&vec![sample_q.clone()]).unwrap(),
                )
                .map_err(|e| e.to_string())
            }),
        )
        .unwrap();

        assert_eq!(fetched, vec![McDataset::ArcChallengeTestFull]);
        assert_eq!(suite.len(), 3);
        assert_eq!(suite[MMLU_TEST_FULL_NAME].len(), 1);
        assert_eq!(suite[ARC_EASY_TEST_FULL_NAME].len(), 1);
        assert_eq!(suite[ARC_CHALLENGE_TEST_FULL_NAME].len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn retrieval_top1_mrr_and_tie_pessimism() {
        let orig_queries = vec![
            RetrievalQuery { relevant_idx: 0, scores: vec![0.9, 0.5, 0.1] }, // rank 1
            RetrievalQuery { relevant_idx: 1, scores: vec![0.8, 0.6, 0.2] }, // rank 2
            RetrievalQuery { relevant_idx: 2, scores: vec![0.7, 0.5, 0.4] }, // rank 3
        ];
        let orig = evaluate_retrieval(&orig_queries, None, SparsityStats::default()).unwrap();
        assert_eq!(orig.top1_hits, 1);
        approx_eq(orig.top1_accuracy, 1.0 / 3.0, 1e-12);
        approx_eq(orig.mrr, (1.0 + 0.5 + 1.0 / 3.0) / 3.0, 1e-12);

        // Degenerate all-equal scores must NOT get rank 1 (pessimistic tie-breaking).
        assert_eq!(retrieval_rank(&[0.0, 0.0, 0.0], 0), Some(3));
        assert_eq!(retrieval_rank(&[f32::NAN, 0.5, 0.1], 0), Some(3));

        let conv_queries = vec![
            RetrievalQuery { relevant_idx: 0, scores: vec![0.9, 0.5, 0.1] }, // rank 1
            RetrievalQuery { relevant_idx: 1, scores: vec![0.6, 0.8, 0.2] }, // rank 1
            RetrievalQuery { relevant_idx: 2, scores: vec![0.7, 0.5, 0.4] }, // rank 3
        ];
        let sparsity = SparsityStats::from_active(400, 1000, 4000, 10_000);
        let conv = evaluate_retrieval(&conv_queries, Some(&orig), sparsity).unwrap();
        assert_eq!(conv.top1_hits, 2);
        approx_eq(conv.mrr, (1.0 + 1.0 + 1.0 / 3.0) / 3.0, 1e-12);
        approx_eq(conv.relative_mrr.unwrap(), conv.mrr / orig.mrr, 1e-12);
        assert!(conv.relative_intelligence().unwrap() > 1.0);
    }

    #[test]
    fn levenshtein_wer_and_speech_benchmarks() {
        assert_eq!(
            normalize_words("Hello, world! Don't stop."),
            vec!["hello", "world", "don't", "stop"]
        );

        // Exact match -> 0 edits.
        let e0 = word_edit_distance(&["the", "cat", "sat"], &["the", "cat", "sat"]);
        assert_eq!(e0.total_edits(), 0);
        approx_eq(e0.wer(), 0.0, 1e-12);
        approx_eq(e0.word_accuracy(), 1.0, 1e-12);

        // Unique optimal alignment with 1 substitution + 1 deletion + 1 insertion
        // on 5 ref words -> WER = 3/5 = 0.60:
        // ref: [a, b, c, d, e] -> hyp: [a, x, d, e, y]
        // a==a, b->x (S=1), c deleted (D=1), d==d, e==e, y inserted (I=1).
        let e1 = word_edit_distance(&["a", "b", "c", "d", "e"], &["a", "x", "d", "e", "y"]);
        assert_eq!(e1.substitutions, 1);
        assert_eq!(e1.deletions, 1);
        assert_eq!(e1.insertions, 1);
        assert_eq!(e1.reference_words, 5);
        approx_eq(e1.wer(), 0.6, 1e-12);
        approx_eq(e1.word_accuracy(), 0.4, 1e-12);

        // Whisper LibriSpeech report.
        let whisper_samples = vec![
            SpeechSample {
                id: "utt-1".into(),
                reference: "The quick brown fox.".into(),
                hypothesis: "the quick brown fox".into(),
            },
            SpeechSample {
                id: "utt-2".into(),
                reference: "jumps over the lazy dog".into(),
                hypothesis: "jumps over a lazy dog".into(),
            },
        ];
        // 1 sub across 9 words -> WER = 1/9, word_accuracy = 8/9.
        let w_rep = evaluate_whisper_librispeech(
            &whisper_samples,
            Some(0.10), // orig word_accuracy = 0.90
            SparsityStats::from_active(500, 1000, 500, 1000),
        );
        assert_eq!(w_rep.kind, SpeechBenchmarkKind::WhisperLibriSpeechTestClean);
        assert_eq!(w_rep.utterances, 2);
        approx_eq(w_rep.wer, 1.0 / 9.0, 1e-12);
        approx_eq(w_rep.relative_intelligence.unwrap(), (8.0 / 9.0) / 0.90, 1e-12);

        // Kokoro end-to-end callback.
        let inputs = vec![("k1".into(), "Good morning everyone".into())];
        let k_rep = evaluate_kokoro_e2e(
            &inputs,
            |txt| Ok(txt.to_lowercase()),
            Some(0.02),
            SparsityStats::from_active(400, 1000, 400, 1000),
        )
        .unwrap();
        assert_eq!(k_rep.kind, SpeechBenchmarkKind::KokoroEndToEnd);
        approx_eq(k_rep.wer, 0.0, 1e-12);
        approx_eq(k_rep.relative_intelligence.unwrap(), 1.0 / 0.98, 1e-12);
    }

    fn pt(s: f64, i_rel: f64) -> SparsityPoint {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let off = (s * 10_000.0).round() as u64;
        SparsityPoint::new(SparsityStats::new(off, 10_000, off, 10_000), i_rel)
    }

    #[test]
    fn pareto_knee_and_gate_verdicts_fail_pass_target() {
        let gate = IntelligenceGate::with_break_even(0.35);

        // 1. Fail: all-on fidelity below 0.97.
        let bad_all_on = vec![pt(0.0, 0.95), pt(0.40, 0.97), pt(0.55, 0.97)];
        let v_bad_all_on = gate.evaluate(&bad_all_on, None);
        assert_eq!(v_bad_all_on.tier, GateTier::Fail);
        assert!(!v_bad_all_on.all_on_ok);

        // 2. Fail: all-on passes, but Pareto knee S_knee = 0.25 <= S_min (0.35).
        let early_drop = vec![
            pt(0.0, 1.00),
            pt(0.25, 0.98),
            pt(0.40, 0.94),
            pt(0.60, 0.80),
        ];
        let v_early = gate.evaluate(&early_drop, None);
        assert_eq!(v_early.tier, GateTier::Fail);
        assert!(v_early.all_on_ok);
        assert!(!v_early.knee_ok);
        approx_eq(v_early.knee.unwrap().sparsity, 0.25, 1e-6);

        // 3. Pass ("Good"): all-on >= 0.97 and S_knee = 0.42 > 0.35, but drops before 0.50.
        let good_curve = vec![
            pt(0.0, 0.995),
            pt(0.20, 0.992),
            pt(0.42, 0.975),
            pt(0.50, 0.950),
            pt(0.75, 0.820),
        ];
        let v_good = gate.evaluate(&good_curve, None);
        assert_eq!(v_good.tier, GateTier::Pass);
        assert!(v_good.all_on_ok);
        assert!(v_good.knee_ok);
        assert!(!v_good.target_sparsity_ok);
        approx_eq(v_good.knee.unwrap().sparsity, 0.42, 1e-6);
        assert!(v_good.knee.unwrap().curvature_elbow_sparsity.is_some());

        // 4. Target ("Great"): Pass + >= 0.97 at S >= 0.50 + beats next-smaller dense at S >= 0.75.
        let great_curve = vec![
            pt(0.0, 0.998),
            pt(0.25, 0.995),
            pt(0.50, 0.982),
            pt(0.60, 0.971),
            pt(0.75, 0.910),
            pt(0.85, 0.780),
        ];
        // Without smaller-dense reference -> Target.
        let v_great_no_ref = gate.evaluate(&great_curve, None);
        assert_eq!(v_great_no_ref.tier, GateTier::Target);
        assert_eq!(v_great_no_ref.beats_smaller_dense, None);
        approx_eq(v_great_no_ref.knee.unwrap().sparsity, 0.60, 1e-6);

        // With smaller-dense reference at 0.88 -> 0.91 > 0.88 -> Target.
        let v_great_beats = gate.evaluate(&great_curve, Some(0.88));
        assert_eq!(v_great_beats.tier, GateTier::Target);
        assert_eq!(v_great_beats.beats_smaller_dense, Some(true));

        // With smaller-dense reference at 0.92 -> 0.91 <= 0.92 -> downgraded to Pass.
        let v_great_misses_smaller = gate.evaluate(&great_curve, Some(0.92));
        assert_eq!(v_great_misses_smaller.tier, GateTier::Pass);
        assert_eq!(v_great_misses_smaller.beats_smaller_dense, Some(false));
    }

    #[test]
    fn gate_supports_byte_sparsity_basis() {
        let gate = IntelligenceGate {
            sparsity_basis: SparsityBasis::Bytes,
            ..IntelligenceGate::with_break_even(0.40)
        };
        let curve = vec![
            SparsityPoint::new(SparsityStats::new(0, 1000, 0, 10_000), 1.0),
            // Neuron sparsity 0.30, but byte sparsity 0.55 (e.g. heavier Q8 experts off).
            SparsityPoint::new(SparsityStats::new(300, 1000, 5500, 10_000), 0.98),
        ];
        let verdict = gate.evaluate(&curve, None);
        assert_eq!(verdict.tier, GateTier::Target);
        approx_eq(verdict.knee.unwrap().sparsity, 0.55, 1e-12);
    }
}
