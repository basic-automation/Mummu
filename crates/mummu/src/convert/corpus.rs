//! Clean-licensed mixed calibration corpus and deterministic streaming
//! iterators for AESB Stage 1 tracing.
//!
//! Every built-in passage in this module was authored fresh under the crate's
//! MIT license, with zero copyrighted excerpts and strict disjointness from
//! benchmark evaluation suites (ARC-Easy, ARC-Challenge, MMLU, `LibriSpeech`,
//! and retrieval evaluation corpora).
//!
//! Out of the box, [`CalibrationCorpus::load_default`] works completely
//! offline using the bundled 50-passage corpus (10 passages across each of the
//! five [`Domain`] categories). When a local calibration directory is present
//! (via `MUMMU_CALIB_DIR` or the standard cache directory), `.jsonl` and `.txt`
//! shards on disk are automatically discovered, deduplicated by SHA-256
//! content hash, and merged so Stage 1 scales up seamlessly.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Environment variable overriding the local calibration corpus directory.
pub const CALIB_DIR_ENV: &str = "MUMMU_CALIB_DIR";

/// Default number of passages yielded per stratified batch (2 per domain).
pub const DEFAULT_BATCH_SIZE: usize = 10;

/// Default deterministic PRNG seed for corpus splitting and streaming.
pub const DEFAULT_SEED: u64 = 42;

/// Default fraction of each domain reserved for the disjoint validation stream.
pub const DEFAULT_VAL_FRACTION: f32 = 0.2;

/// Content domain of a calibration passage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    /// Technical, scientific, and literary prose.
    Prose,
    /// Multi-turn user/assistant conversations.
    Conversation,
    /// Source code and shell/SQL snippets across languages.
    Code,
    /// Step-by-step mathematical and logical derivations.
    MathQa,
    /// Non-English passages across diverse scripts and language families.
    Multilingual,
}

impl Domain {
    /// All five domains in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Prose,
        Self::Conversation,
        Self::Code,
        Self::MathQa,
        Self::Multilingual,
    ];

    /// Canonical `snake_case` identifier for this domain.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::Conversation => "conversation",
            Self::Code => "code",
            Self::MathQa => "math_qa",
            Self::Multilingual => "multilingual",
        }
    }

    /// Zero-based index into [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Prose => 0,
            Self::Conversation => 1,
            Self::Code => 2,
            Self::MathQa => 3,
            Self::Multilingual => 4,
        }
    }

    /// Parse a domain label case-insensitively, accepting common aliases.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prose" | "text" | "wiki" | "articles" => Some(Self::Prose),
            "conversation" | "chat" | "dialog" | "dialogue" => Some(Self::Conversation),
            "code" | "source" | "programming" => Some(Self::Code),
            "math_qa" | "math-qa" | "mathqa" | "math" | "reasoning" => Some(Self::MathQa),
            "multilingual" | "multi" | "i18n" | "intl" => Some(Self::Multilingual),
            _ => None,
        }
    }

    /// Domain-specific salt for deterministic per-domain PRNG streams.
    const fn salt(self) -> u64 {
        match self {
            Self::Prose => 0x517C_C1B7_2722_0A95,
            Self::Conversation => 0x9E37_79B9_7F4A_7C15,
            Self::Code => 0xBF58_476D_1CE4_E5B9,
            Self::MathQa => 0x94D0_49BB_1331_11EB,
            Self::Multilingual => 0xD6E8_FEB8_6659_FD93,
        }
    }
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single calibration passage tagged with a stable identifier and [`Domain`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Passage {
    /// Stable passage identifier (e.g. `builtin:prose:00`).
    pub id: String,
    /// Domain category used for stratified batching.
    pub domain: Domain,
    /// Raw passage text to be tokenized by the target model's tokenizer.
    pub text: String,
}

impl Passage {
    /// SHA-256 digest of the trimmed passage text, used for deduplication and
    /// verifying strict train/validation disjointness.
    #[must_use]
    pub fn content_hash(&self) -> [u8; 32] {
        content_hash_str(&self.text)
    }

    /// Lowercase hexadecimal SHA-256 digest of the trimmed passage text.
    #[must_use]
    pub fn content_hash_hex(&self) -> String {
        let digest = self.content_hash();
        let mut out = String::with_capacity(64);
        for byte in digest {
            let _ = fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"));
        }
        out
    }
}

/// Compute the SHA-256 digest of normalized (trimmed) passage text.
#[must_use]
fn content_hash_str(text: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(text.trim().as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Self-contained deterministic xorshift64* PRNG (matching `convert::util::Rng`).
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    const fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let bound = u64::try_from(i).unwrap_or(u64::MAX).saturating_add(1);
            let j = usize::try_from(self.next() % bound).unwrap_or(0);
            items.swap(i, j);
        }
    }
}

/// Provenance of a loaded [`CalibrationCorpus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorpusSource {
    /// Only the bundled clean-licensed corpus was used.
    Builtin,
    /// Loaded exclusively from a local directory on disk.
    LocalDir(PathBuf),
    /// Loaded from a local directory and supplemented with the bundled corpus
    /// (deduplicated by content hash) so all five domains remain represented.
    Hybrid {
        dir: PathBuf,
        external_count: usize,
        builtin_count: usize,
    },
}

/// Configuration for [`CalibrationStream`] batching and train/validation split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamConfig {
    /// Number of passages yielded per batch (default: 10; clamped to `>= 1`).
    pub batch_size: usize,
    /// Deterministic PRNG seed controlling both the train/val split and batch order.
    pub seed: u64,
    /// Fraction of each domain reserved for the disjoint validation stream
    /// (default: 0.2, clamped to `[0.0, 0.5]`).
    pub val_fraction: f32,
    /// When `true`, the training stream cycles across epochs (re-shuffling each
    /// epoch deterministically) instead of terminating after one pass.
    pub repeat: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            seed: DEFAULT_SEED,
            val_fraction: DEFAULT_VAL_FRACTION,
            repeat: false,
        }
    }
}

/// A deduplicated collection of calibration [`Passage`]s supporting
/// deterministic train/validation splitting and stratified batch streaming.
#[derive(Debug, Clone)]
pub struct CalibrationCorpus {
    passages: Vec<Passage>,
    source: CorpusSource,
}

impl CalibrationCorpus {
    /// Load the default calibration corpus: auto-detects a local calibration
    /// directory (via `MUMMU_CALIB_DIR` or standard cache paths), merges any
    /// discovered `.jsonl`/`.txt` passages with the bundled clean corpus, and
    /// falls back cleanly to the bundled corpus when offline or no local data
    /// exists.
    #[must_use]
    pub fn load_default() -> Self {
        if let Some(dir) = detect_local_dir()
            && let Ok(external) = load_from_dir(&dir)
            && !external.is_empty()
        {
            let mut combined = Vec::with_capacity(external.len() + BUILTIN_PASSAGES.len());
            let mut seen = HashSet::new();
            let mut external_count = 0usize;
            for p in external {
                if seen.insert(p.content_hash()) {
                    combined.push(p);
                    external_count += 1;
                }
            }
            let mut builtin_count = 0usize;
            for p in builtin_corpus() {
                if seen.insert(p.content_hash()) {
                    combined.push(p);
                    builtin_count += 1;
                }
            }
            return Self {
                passages: combined,
                source: CorpusSource::Hybrid {
                    dir,
                    external_count,
                    builtin_count,
                },
            };
        }
        Self::from_builtin()
    }

    /// Construct a corpus containing only the bundled clean-licensed passages.
    #[must_use]
    pub fn from_builtin() -> Self {
        Self::from_passages(builtin_corpus(), CorpusSource::Builtin)
    }

    /// Load a corpus exclusively from `.jsonl` and `.txt` files inside `dir`.
    ///
    /// # Errors
    /// Returns an error if `dir` cannot be read, contains malformed JSONL, or
    /// yields no valid non-empty passages.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let passages = load_from_dir(dir)?;
        if passages.is_empty() {
            return Err(format!(
                "no calibration passages found in {}",
                dir.display()
            ));
        }
        Ok(Self::from_passages(
            passages,
            CorpusSource::LocalDir(dir.to_path_buf()),
        ))
    }

    /// Construct a corpus from an explicit list of passages, deduplicating by
    /// SHA-256 content hash and dropping empty entries.
    #[must_use]
    pub fn from_passages(passages: Vec<Passage>, source: CorpusSource) -> Self {
        let mut seen = HashSet::with_capacity(passages.len());
        let mut unique = Vec::with_capacity(passages.len());
        for p in passages {
            if p.text.trim().is_empty() {
                continue;
            }
            if seen.insert(p.content_hash()) {
                unique.push(p);
            }
        }
        Self {
            passages: unique,
            source,
        }
    }

    /// Provenance of the loaded corpus.
    #[must_use]
    pub const fn source(&self) -> &CorpusSource {
        &self.source
    }

    /// Total number of unique passages in the corpus.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.passages.len()
    }

    /// Returns `true` if the corpus contains no passages.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.passages.is_empty()
    }

    /// Borrow all unique passages in the corpus.
    #[must_use]
    pub fn passages(&self) -> &[Passage] {
        &self.passages
    }

    /// Passage count per [`Domain`], indexed by [`Domain::index`].
    #[must_use]
    pub fn domain_counts(&self) -> [usize; 5] {
        let mut counts = [0usize; 5];
        for p in &self.passages {
            counts[p.domain.index()] += 1;
        }
        counts
    }

    /// Deterministically partition the corpus into `(train, validation)` sets,
    /// stratified by [`Domain`] and guaranteed content-hash disjoint.
    ///
    /// Any domain with at least two passages contributes at least one passage
    /// to validation (when `val_fraction > 0.0`) and at least one to train.
    #[must_use]
    pub fn split(&self, seed: u64, val_fraction: f32) -> (Vec<Passage>, Vec<Passage>) {
        let frac = f64::from(val_fraction.clamp(0.0, 0.5));
        let mut buckets: [Vec<Passage>; 5] = Default::default();
        for p in &self.passages {
            buckets[p.domain.index()].push(p.clone());
        }

        let mut train = Vec::with_capacity(self.passages.len());
        let mut val = Vec::new();
        for (domain, mut items) in Domain::ALL.into_iter().zip(buckets) {
            if items.is_empty() {
                continue;
            }
            let mut rng = Rng::new(seed ^ domain.salt());
            rng.shuffle(&mut items);

            let val_count = compute_val_count(items.len(), frac);
            let split_at = items.len().saturating_sub(val_count);
            val.extend(items.drain(split_at..));
            train.extend(items);
        }

        debug_assert!(
            are_disjoint(&train, &val),
            "train and validation splits must be strictly content-hash disjoint"
        );
        (train, val)
    }

    /// Deterministic, domain-stratified training/trace stream over the train
    /// partition of this corpus.
    #[must_use]
    pub fn train_stream(&self, cfg: StreamConfig) -> CalibrationStream {
        let (train, _) = self.split(cfg.seed, cfg.val_fraction);
        CalibrationStream::new(train, cfg.batch_size, cfg.seed, cfg.repeat)
    }

    /// Deterministic, domain-stratified validation stream ($\mathcal{V}$) over
    /// the held-out partition.
    ///
    /// Guaranteed never to overlap with [`Self::train_stream`] for the same
    /// `seed` and `val_fraction`, verified by SHA-256 content-hash
    /// disjointness. Always terminates after one pass (`repeat = false`).
    #[must_use]
    pub fn validation_stream(&self, cfg: StreamConfig) -> CalibrationStream {
        let (_, val) = self.split(cfg.seed, cfg.val_fraction);
        CalibrationStream::new(
            val,
            cfg.batch_size,
            cfg.seed ^ 0xA5A5_5A5A_F0F0_0F0F,
            false,
        )
    }
}

/// Compute how many passages of a single domain go to validation.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn compute_val_count(total: usize, frac: f64) -> usize {
    if total < 2 || frac <= 0.0 {
        return 0;
    }
    let desired = ((total as f64) * frac).round() as usize;
    desired.clamp(1, total - 1)
}

/// Verify that two passage slices share zero SHA-256 content hashes.
#[must_use]
pub fn are_disjoint(a: &[Passage], b: &[Passage]) -> bool {
    let hashes_a: HashSet<[u8; 32]> = a.iter().map(Passage::content_hash).collect();
    b.iter().all(|p| !hashes_a.contains(&p.content_hash()))
}

/// Deterministic, domain-stratified batch iterator over calibration passages.
///
/// Each call to [`Iterator::next`] yields a balanced batch of up to
/// `batch_size` passages interleaved round-robin across all active [`Domain`]s.
#[derive(Debug, Clone)]
pub struct CalibrationStream {
    source_by_domain: [Vec<Passage>; 5],
    queues: [VecDeque<Passage>; 5],
    domain_epochs: [u64; 5],
    batch_size: usize,
    seed: u64,
    repeat: bool,
    next_domain: usize,
}

impl CalibrationStream {
    /// Build a stratified stream directly from a passage list.
    #[must_use]
    pub fn new(passages: Vec<Passage>, batch_size: usize, seed: u64, repeat: bool) -> Self {
        let mut source_by_domain: [Vec<Passage>; 5] = Default::default();
        for p in passages {
            source_by_domain[p.domain.index()].push(p);
        }

        let mut queues: [VecDeque<Passage>; 5] = Default::default();
        for (idx, domain) in Domain::ALL.into_iter().enumerate() {
            if !source_by_domain[idx].is_empty() {
                queues[idx] = shuffled_queue(&source_by_domain[idx], seed, domain, 0);
            }
        }

        Self {
            source_by_domain,
            queues,
            domain_epochs: [0; 5],
            batch_size: batch_size.max(1),
            seed,
            repeat,
            next_domain: 0,
        }
    }

    /// Configured target batch size.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Total number of unique backing passages across all domains in this stream.
    #[must_use]
    pub fn total_passages(&self) -> usize {
        self.source_by_domain.iter().map(Vec::len).sum()
    }

    fn refill_if_needed(&mut self, domain_idx: usize) {
        if self.repeat
            && self.queues[domain_idx].is_empty()
            && !self.source_by_domain[domain_idx].is_empty()
        {
            self.domain_epochs[domain_idx] = self.domain_epochs[domain_idx].wrapping_add(1);
            let epoch = self.domain_epochs[domain_idx];
            let domain = Domain::ALL[domain_idx];
            self.queues[domain_idx] =
                shuffled_queue(&self.source_by_domain[domain_idx], self.seed, domain, epoch);
        }
    }
}

fn shuffled_queue(
    source: &[Passage],
    seed: u64,
    domain: Domain,
    epoch: u64,
) -> VecDeque<Passage> {
    let mut items = source.to_vec();
    let epoch_mix = epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = Rng::new(seed ^ domain.salt() ^ epoch_mix);
    rng.shuffle(&mut items);
    VecDeque::from(items)
}

impl Iterator for CalibrationStream {
    type Item = Vec<Passage>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.total_passages() == 0 {
            return None;
        }

        let mut batch = Vec::with_capacity(self.batch_size);
        let mut empty_probes = 0usize;

        while batch.len() < self.batch_size && empty_probes < Domain::ALL.len() {
            let idx = self.next_domain;
            self.next_domain = (self.next_domain + 1) % Domain::ALL.len();
            self.refill_if_needed(idx);

            if let Some(passage) = self.queues[idx].pop_front() {
                batch.push(passage);
                empty_probes = 0;
            } else {
                empty_probes += 1;
            }
        }

        if batch.is_empty() { None } else { Some(batch) }
    }
}

/// Candidate local directories checked by [`detect_local_dir`], in priority order.
#[must_use]
pub fn candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var(CALIB_DIR_ENV) {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed).join("mummu").join("calibration"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            dirs.push(
                PathBuf::from(trimmed)
                    .join(".cache")
                    .join("mummu")
                    .join("calibration"),
            );
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            dirs.push(
                PathBuf::from(trimmed)
                    .join("mummu")
                    .join("calibration"),
            );
        }
    }
    dirs
}

/// Return the first existing candidate directory containing at least one
/// `.jsonl` or `.txt` calibration file.
#[must_use]
pub fn detect_local_dir() -> Option<PathBuf> {
    candidate_dirs()
        .into_iter()
        .find(|dir| dir.is_dir() && has_corpus_files(dir))
}

fn has_corpus_files(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && is_supported_file(&path) {
            return true;
        }
        if path.is_dir() && has_corpus_files(&path) {
            return true;
        }
    }
    false
}

fn is_supported_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("jsonl") || ext.eq_ignore_ascii_case("txt")
        })
}

/// Load and deduplicate all `.jsonl` and `.txt` calibration passages under
/// `dir` (including nested subdirectories, sorted deterministically by path).
///
/// For `.jsonl` files, each non-empty line is parsed as a JSON object with a
/// required `text` field and optional `id` and `domain` fields. For `.txt`
/// files, blank-line-separated paragraphs become individual passages. When
/// `domain` is omitted, it is inferred from the parent directory or file stem,
/// defaulting to [`Domain::Prose`].
///
/// # Errors
/// Returns an error if `dir` cannot be traversed or a `.jsonl`/`.txt` file
/// cannot be read or parsed.
pub fn load_from_dir(dir: &Path) -> Result<Vec<Passage>, String> {
    let mut files = Vec::new();
    collect_corpus_files(dir, &mut files)?;
    files.sort();

    let mut seen = HashSet::new();
    let mut passages = Vec::new();

    for path in files {
        let inferred_domain = infer_domain_from_path(&path).unwrap_or(Domain::Prose);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        let loaded = match ext.as_str() {
            "jsonl" => load_jsonl_file(&path, inferred_domain)?,
            "txt" => load_txt_file(&path, inferred_domain)?,
            _ => Vec::new(),
        };

        for p in loaded {
            if !p.text.trim().is_empty() && seen.insert(p.content_hash()) {
                passages.push(p);
            }
        }
    }

    Ok(passages)
}

fn collect_corpus_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read calibration directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("directory entry error in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_corpus_files(&path, out)?;
        } else if path.is_file() && is_supported_file(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn infer_domain_from_path(path: &Path) -> Option<Domain> {
    if let Some(parent_name) = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        && let Some(d) = Domain::parse(parent_name)
    {
        return Some(d);
    }
    let stem = path.file_stem().and_then(|s| s.to_str())?;
    if let Some(d) = Domain::parse(stem) {
        return Some(d);
    }
    for token in stem.split(['-', '_', '.']) {
        if let Some(d) = Domain::parse(token) {
            return Some(d);
        }
    }
    None
}

#[derive(Deserialize)]
struct JsonlRecord {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    text: String,
}

fn load_jsonl_file(path: &Path, default_domain: Domain) -> Result<Vec<Passage>, String> {
    let file = fs::File::open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("shard");

    let mut out = Vec::new();
    for (idx, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("read error in {}:{}: {e}", path.display(), idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(trimmed).map_err(|e| {
            format!("invalid JSONL at {}:{}: {e}", path.display(), idx + 1)
        })?;
        if rec.text.trim().is_empty() {
            continue;
        }
        let domain = rec
            .domain
            .as_deref()
            .and_then(Domain::parse)
            .unwrap_or(default_domain);
        let id = rec
            .id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("ext:{stem}:{idx:05}"));
        out.push(Passage {
            id,
            domain,
            text: rec.text,
        });
    }
    Ok(out)
}

fn load_txt_file(path: &Path, domain: Domain) -> Result<Vec<Passage>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("text");

    let normalized = content.replace("\r\n", "\n");
    let mut out = Vec::new();
    for (idx, block) in normalized.split("\n\n").enumerate() {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(Passage {
            id: format!("ext:{stem}:{idx:05}"),
            domain,
            text: trimmed.to_owned(),
        });
    }
    Ok(out)
}

/// Optional helper to download an external `.jsonl` or `.txt` calibration
/// shard into `dest_dir/filename` atomically (write to `.tmp`, then rename).
///
/// Conversion never requires calling this function: [`CalibrationCorpus::load_default`]
/// works fully offline with the bundled clean corpus.
///
/// # Errors
/// Returns an error if the HTTP request fails, the directory cannot be created,
/// or the file cannot be written.
pub fn download_corpus(url: &str, dest_dir: &Path, filename: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("failed to create {}: {e}", dest_dir.display()))?;

    let mut resp = ureq::get(url)
        .call()
        .map_err(|e| format!("HTTP GET {url} failed: {e}"))?;

    let dest = dest_dir.join(filename);
    let tmp = dest.with_extension("tmp");
    let mut file = fs::File::create(&tmp)
        .map_err(|e| format!("failed to create {}: {e}", tmp.display()))?;

    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 32 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("stream error reading {url}: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("write error on {}: {e}", tmp.display()))?;
    }
    file.flush()
        .map_err(|e| format!("flush error on {}: {e}", tmp.display()))?;
    drop(file);

    fs::rename(&tmp, &dest)
        .map_err(|e| format!("failed to move {} to {}: {e}", tmp.display(), dest.display()))?;
    Ok(dest)
}

/// Return a freshly owned vector of the 50 bundled clean-licensed passages
/// (10 per [`Domain`]).
#[must_use]
pub fn builtin_corpus() -> Vec<Passage> {
    BUILTIN_PASSAGES
        .iter()
        .map(|&(id, domain, text)| Passage {
            id: id.to_owned(),
            domain,
            text: text.to_owned(),
        })
        .collect()
}

/// Write a slice of passages out as a `.jsonl` calibration shard.
///
/// # Errors
/// Returns an `io::Error` if the file cannot be created or written.
pub fn write_jsonl(path: &Path, passages: &[Passage]) -> io::Result<()> {
    let mut writer = io::BufWriter::new(fs::File::create(path)?);
    for p in passages {
        let line = serde_json::to_string(p).map_err(io::Error::other)?;
        writeln!(writer, "{line}")?;
    }
    writer.flush()
}

/// 50 original, MIT-licensed calibration passages (10 per domain), strictly
/// disjoint from ARC-Easy, ARC-Challenge, MMLU, `LibriSpeech`, and retrieval
/// evaluation benchmarks.
const BUILTIN_PASSAGES: &[(&str, Domain, &str)] = &[
    // -------------------------------------------------------------------------
    // Prose (10 passages)
    // -------------------------------------------------------------------------
    (
        "builtin:prose:00",
        Domain::Prose,
        "Karst aquifers store groundwater inside networks of dissolved limestone conduits rather than uniform pore spaces. After a heavy autumn storm, water levels in a monitoring well can climb several meters within hours because rainfall funnels directly through sinkholes and vertical shafts. Yet the same rapid drainage leaves surrounding clay-rich strata nearly dry by late summer. Hydrogeologists therefore pair continuous conductivity loggers with dye-tracing experiments to map how surface catchments connect to springs emerging miles away along valley floors.",
    ),
    (
        "builtin:prose:01",
        Domain::Prose,
        "When grinding a parabolic mirror by hand, the optician spends more time measuring than removing glass. A Foucault knife-edge tester placed near the center of curvature turns sub-wavelength surface errors into bright and dark shadows across the aperture. By recording the longitudinal offset where each annular zone nulls out evenly, the maker plots a transverse aberration curve and decides whether to deepen the center with a narrow stroke or smooth a turned-down edge using a star-shaped pitch lap.",
    ),
    (
        "builtin:prose:02",
        Domain::Prose,
        "Coastal mariners navigating fog-bound straits rely on overlapping cues rather than any single instrument. A depth sounder traces the contour of submerged sandbars against the chart, while radar sweeps reveal the hard edges of headlands and anchored freighters. Even the rhythm of the swell shifts subtly when a vessel crosses from deep channel water onto a shoaling bank, reminding the watch officer to verify electronic fixes against dead reckoning every fifteen minutes.",
    ),
    (
        "builtin:prose:03",
        Domain::Prose,
        "Urban acousticians measuring courtyard reverberation often discover that low-frequency traffic rumble behaves very differently from midday speech. Brick facades reflect mid-band voices cleanly, producing flutter echoes between parallel walls unless broken up by recessed balconies or slatted timber screens. Meanwhile, long wavelengths bend effortlessly over perimeter rooftops, so quiet pockets depend less on height alone than on absorbent ground cover, porous paving, and continuous planted berms.",
    ),
    (
        "builtin:prose:04",
        Domain::Prose,
        "In temperate cloud forests, epiphytic mosses act like suspended sponges high in the canopy. During dry spells between frontal systems, mist condenses onto fine hairlike leaf tips and drips steadily down bark fissures to the root mats below. Field botanists weighing sample branches before and after dawn fog events have documented moisture retention exceeding four times the dry mass of the bryophyte colony, buffering understory ferns against abrupt afternoon humidity drops.",
    ),
    (
        "builtin:prose:05",
        Domain::Prose,
        "Heat-treating a high-carbon tool blade balances hardness against toughness through controlled crystal transformations. Heating the steel above its critical austenitizing temperature dissolves carbides evenly into the iron lattice, and a rapid oil quench locks that carbon into a strained martensitic structure. Left untempered, the edge would chip at the first impact, so the smith reheats the blade gently to a straw-colored oxide film, relieving internal stress while preserving a crisp cutting bevel.",
    ),
    (
        "builtin:prose:06",
        Domain::Prose,
        "Relief shading on topographic maps translates elevation grids into intuitive three-dimensional form by simulating an oblique light source from the northwest. Automated hillshade algorithms compute surface slope and aspect at every pixel, yet cartographers still refine the output manually to avoid darkening narrow valleys where contour labels and stream names must remain legible. A restrained warm highlight on sun-facing ridges paired with cool slate shadows preserves clarity even at dense contour intervals.",
    ),
    (
        "builtin:prose:07",
        Domain::Prose,
        "Book typography rewards quiet consistency over novelty. When setting long technical prose, a designer chooses a typeface with generous counters and sturdy hairlines so footnotes remain readable on uncoated stock. Line lengths hovering around sixty-five characters let the eye swing back to the left margin without losing its place, while subtle optical margin alignment nudges hyphens and quotation marks slightly past the text block to create a clean visual edge.",
    ),
    (
        "builtin:prose:08",
        Domain::Prose,
        "Katabatic winds form on clear winter nights when air over an elevated plateau cools rapidly by radiating heat into space. Denser than the valley air below, the chilled layer accelerates downslope along ravines and glacial troughs, occasionally reaching gale force even under a cloudless sky. Weather stations positioned along mountain passes capture this drainage as a sharp drop in temperature paired with a sudden wind shift aligned strictly with local terrain.",
    ),
    (
        "builtin:prose:09",
        Domain::Prose,
        "Traditional mortise-and-tenon joinery accommodates seasonal wood movement without relying on metal fasteners. Because timber expands and contracts far more across the grain than along its length, wide tabletops are fastened to their aprons using elongated slots and wooden buttons rather than rigid glue lines. A well-fitted tenon resists racking loads through broad cheek-to-cheek glue surfaces, while a drawbored oak peg pulls the shoulder tight as the joint seats home.",
    ),
    // -------------------------------------------------------------------------
    // Conversation (10 passages)
    // -------------------------------------------------------------------------
    (
        "builtin:conversation:00",
        Domain::Conversation,
        "User: Our background image worker slowly climbs from 400 MB to 3 GB of RAM over twelve hours, then gets OOM-killed. Where should I start looking?\n\nAssistant: Start by separating retained heap growth from allocator fragmentation. Capture two heap profiles—one after ten minutes of steady traffic and another two hours later—and diff live allocations by call site. In image workers, the most common culprits are unbounded LRU caches keyed by raw request structs, decoded buffers stored in a global pool without eviction, or per-job error logs kept in memory.\n\nUser: We do keep a per-tenant thumbnail cache with a HashMap, and I just realized we never bound its entry count.\n\nAssistant: That matches a linear climb over hours. Replace the plain map with a byte-budgeted LRU cache so large images evict proportionally, and emit current entry count and resident bytes as metrics to confirm the sawtooth flattens.",
    ),
    (
        "builtin:conversation:01",
        Domain::Conversation,
        "User: I want to plan a two-day coastal loop hike in early spring, around 14 kilometers per day, with one campsite near fresh water.\n\nAssistant: Look for a ridge-and-cove loop where the first day climbs inland along a sheltered headland and drops to a creek mouth by late afternoon. Early spring trails near the coast stay muddy after rain, so pack gaiters, a lightweight tarp for cooking out of the wind, and a water filter rated for silt.\n\nUser: Should I check tide tables if part of the return leg crosses a cobble beach?\n\nAssistant: Definitely. Identify any pinch points around rocky headlands on the topographic map and schedule that stretch within two hours of low tide, leaving a generous buffer in case a swollen creek slows your pace.",
    ),
    (
        "builtin:conversation:02",
        Domain::Conversation,
        "User: We are designing a PostgreSQL schema for an equipment lending library. Should checkouts store a mutable status column or an append-only event log?\n\nAssistant: Use both in a disciplined way: keep an append-only `loan_events` table for auditing every reservation, pickup, renewal, and return, and maintain a compact `active_loans` table with a unique partial index on `item_id WHERE returned_at IS NULL`.\n\nUser: Why not derive active loans purely from the event log?\n\nAssistant: You can, but enforcing single-borrower exclusivity at the database level is far simpler and faster with a partial unique constraint on `active_loans`. Updating both tables inside one transaction gives you strict invariants and a complete audit trail.",
    ),
    (
        "builtin:conversation:03",
        Domain::Conversation,
        "User: My 78% hydration sourdough loaves spread flat on the baking stone instead of holding a tall dome. My starter doubles reliably in four hours.\n\nAssistant: A flat profile usually points to either over-proofing during bulk fermentation or insufficient gluten tension during shaping. What is your kitchen temperature, and how long is bulk fermentation?\n\nUser: Around 26 C, and I let it sit for six hours before shaping.\n\nAssistant: At 26 C, six hours is likely over-fermented, especially with an active starter. Try ending bulk when the dough has risen by about 45% to 50% instead of waiting for a full double, perform three gentle coil folds during the first two hours, and chill the shaped basket overnight at 4 C to firm the skin before scoring.",
    ),
    (
        "builtin:conversation:04",
        Domain::Conversation,
        "User: We migrated a service to a new IP address and lowered the DNS TTL to 60 seconds yesterday, yet one internal client still connects to the old host.\n\nAssistant: Check whether that client caches resolved addresses inside its own runtime or HTTP connection pool. Long-lived keep-alive pools reuse established TCP sockets indefinitely even after DNS expires, and some runtimes default to caching DNS lookups until restart.\n\nUser: Good catch—it uses a shared HTTP client with idle keep-alive enabled and no max connection lifetime.\n\nAssistant: Set a bounded connection max-lifetime such as two minutes, or cycle connections on graceful drain, so future IP transitions propagate automatically without restarting every caller.",
    ),
    (
        "builtin:conversation:05",
        Domain::Conversation,
        "User: I commute on a hilly route with a loaded pannier rack and my lowest gear still feels too tall on the final 11% climb. I currently have a 42-tooth chainring and an 11-36 cassette.\n\nAssistant: Your lowest ratio right now is 42/36, or about 1.17, which is stiff once you add commuter luggage. You have two clean options: swap the front chainring down to 36 or 38 teeth, or move to an 11-42 cassette if your rear derailleur cage has enough capacity.\n\nUser: I rarely spin out on descents, so losing a bit of top speed does not bother me.\n\nAssistant: Then dropping to a 36-tooth chainring is the most economical change. It lowers every gear by roughly 14%, brings your climbing ratio to 1.0, and usually only requires shortening the chain by two links.",
    ),
    (
        "builtin:conversation:06",
        Domain::Conversation,
        "User: How should I structure backpressure in an async Rust pipeline where a fast file scanner feeds a slower checksum worker pool?\n\nAssistant: Place a bounded `mpsc` channel between the scanner and the workers, sized to roughly twice the worker count so workers stay fed without buffering tens of thousands of paths in memory. When all workers are busy, `.send().await` naturally suspends the scanner.\n\nUser: What if I also want graceful cancellation on Ctrl-C?\n\nAssistant: Pass a shared cancellation token or `watch` channel into both stages. Have the scanner exit its loop and drop the sender on cancellation, while workers drain or abort in-flight tasks according to whether partial output is acceptable.",
    ),
    (
        "builtin:conversation:07",
        Domain::Conversation,
        "User: I want a simple backup routine for my home workstation that protects against both drive failure and accidental deletion.\n\nAssistant: Follow a three-copy layout: your live NVMe drive, an automated hourly snapshot to a local external disk, and a nightly encrypted backup to an off-site target. Use a deduplicating snapshot tool so deleted files stay recoverable for at least thirty days.\n\nUser: How often should I test restoring?\n\nAssistant: Run a quick automated verify weekly and do a real test restore of a random project folder once a quarter. A backup you have never restored is only a hypothesis.",
    ),
    (
        "builtin:conversation:08",
        Domain::Conversation,
        "User: Why do gradients between saturated red and green look muddy in sRGB compared to OKLab?\n\nAssistant: Two reasons combine: sRGB channels are gamma-encoded rather than linear in light intensity, and straight-line interpolation in RGB cuts through the desaturated center of the gamut while dropping perceived lightness.\n\nUser: So interpolating in OKLab fixes both?\n\nAssistant: Yes. OKLab separates perceptual lightness from opponent chromaticity axes, so linear interpolation preserves smooth brightness and avoids that dark brown trough in the middle of a red-to-green ramp.",
    ),
    (
        "builtin:conversation:09",
        Domain::Conversation,
        "User: I am setting up a tiny 3-by-4 meter garage workshop for hand-tool woodworking. What matters most for layout?\n\nAssistant: Put the workbench along the wall with the best side lighting so you can read pencil lines and plane shavings clearly, and leave at least one meter of clearance at the tail vise end for long boards. Keep everyday chisels, marking gauges, and saws on a shallow wall till within arm's reach.\n\nUser: Where should lumber storage go?\n\nAssistant: Mount cantilever racks high above head height on the opposite wall so floor space stays open for sawhorses and assembly.",
    ),
    // -------------------------------------------------------------------------
    // Code (10 passages)
    // -------------------------------------------------------------------------
    (
        "builtin:code:00",
        Domain::Code,
        "```rust\n/// Fixed-capacity ring buffer that overwrites the oldest slot when full.\npub struct RingBuf<T> {\n    slots: Vec<Option<T>>,\n    head: usize,\n    len: usize,\n}\n\nimpl<T> RingBuf<T> {\n    pub fn new(capacity: usize) -> Self {\n        assert!(capacity > 0, \"capacity must be non-zero\");\n        let slots = (0..capacity).map(|_| None).collect();\n        Self { slots, head: 0, len: 0 }\n    }\n\n    pub fn push(&mut self, value: T) -> Option<T> {\n        let cap = self.slots.len();\n        let idx = (self.head + self.len) % cap;\n        let evicted = self.slots[idx].replace(value);\n        if self.len == cap {\n            self.head = (self.head + 1) % cap;\n        } else {\n            self.len += 1;\n        }\n        evicted\n    }\n\n    pub fn pop(&mut self) -> Option<T> {\n        if self.len == 0 {\n            return None;\n        }\n        let value = self.slots[self.head].take();\n        self.head = (self.head + 1) % self.slots.len();\n        self.len -= 1;\n        value\n    }\n}\n```",
    ),
    (
        "builtin:code:01",
        Domain::Code,
        "```rust\nuse std::collections::BTreeMap;\n\n/// Compute deterministic token-length histograms for a sequence of slices.\npub fn length_histogram(items: &[&[u32]], bucket_width: usize) -> BTreeMap<usize, usize> {\n    let width = bucket_width.max(1);\n    let mut counts = BTreeMap::new();\n    for slice in items {\n        let bucket = (slice.len() / width) * width;\n        *counts.entry(bucket).or_insert(0) += 1;\n    }\n    counts\n}\n\npub fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {\n    if sorted.is_empty() {\n        return None;\n    }\n    let clamped = p.clamp(0.0, 1.0);\n    let idx = ((sorted.len() - 1) as f64 * clamped).round() as usize;\n    Some(sorted[idx])\n}\n```",
    ),
    (
        "builtin:code:02",
        Domain::Code,
        "```python\nfrom collections import deque\nfrom dataclasses import dataclass\nimport math\n\n@dataclass\nclass Reading:\n    timestamp: float\n    value: float\n\nclass RollingZScore:\n    def __init__(self, window: int = 32, threshold: float = 3.0) -> None:\n        self.window = deque(maxlen=window)\n        self.threshold = threshold\n\n    def observe(self, reading: Reading) -> bool:\n        if len(self.window) < 8:\n            self.window.append(reading.value)\n            return False\n        mean = sum(self.window) / len(self.window)\n        var = sum((x - mean) ** 2 for x in self.window) / len(self.window)\n        std = math.sqrt(var)\n        is_anomaly = std > 1e-9 and abs(reading.value - mean) > self.threshold * std\n        self.window.append(reading.value)\n        return is_anomaly\n```",
    ),
    (
        "builtin:code:03",
        Domain::Code,
        "```python\nimport csv\nimport sqlite3\nfrom pathlib import Path\n\ndef import_measurements(csv_path: Path, db_path: Path) -> int:\n    conn = sqlite3.connect(db_path)\n    with conn:\n        conn.execute(\n            \"CREATE TABLE IF NOT EXISTS readings (\"\n            \"station TEXT NOT NULL, measured_at TEXT NOT NULL, temp_c REAL NOT NULL, \"\n            \"PRIMARY KEY (station, measured_at))\"\n        )\n        with csv_path.open(newline=\"\", encoding=\"utf-8\") as handle:\n            rows = [\n                (row[\"station\"], row[\"measured_at\"], float(row[\"temp_c\"]))\n                for row in csv.DictReader(handle)\n                if row.get(\"temp_c\")\n            ]\n        conn.executemany(\n            \"INSERT OR REPLACE INTO readings (station, measured_at, temp_c) VALUES (?, ?, ?)\",\n            rows,\n        )\n    conn.close()\n    return len(rows)\n```",
    ),
    (
        "builtin:code:04",
        Domain::Code,
        "```sql\nWITH weekly_active AS (\n    SELECT\n        account_id,\n        DATE_TRUNC('week', occurred_at) AS active_week\n    FROM product_events\n    WHERE occurred_at >= NOW() - INTERVAL '12 weeks'\n    GROUP BY 1, 2\n),\nfirst_seen AS (\n    SELECT\n        account_id,\n        MIN(active_week) AS cohort_week\n    FROM weekly_active\n    GROUP BY 1\n)\nSELECT\n    f.cohort_week,\n    EXTRACT(WEEK FROM w.active_week - f.cohort_week)::INT AS week_offset,\n    COUNT(DISTINCT w.account_id) AS retained_accounts\nFROM first_seen f\nJOIN weekly_active w USING (account_id)\nGROUP BY 1, 2\nORDER BY 1, 2;\n```",
    ),
    (
        "builtin:code:05",
        Domain::Code,
        "```sql\nCREATE TABLE calibration_shards (\n    shard_id      BIGSERIAL PRIMARY KEY,\n    domain        TEXT NOT NULL CHECK (domain IN ('prose', 'conversation', 'code', 'math_qa', 'multilingual')),\n    sha256_hex    CHAR(64) NOT NULL UNIQUE,\n    token_count   INTEGER NOT NULL CHECK (token_count > 0),\n    split_role    TEXT NOT NULL CHECK (split_role IN ('train', 'val')),\n    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()\n);\n\nCREATE INDEX idx_calibration_shards_role_domain\n    ON calibration_shards (split_role, domain);\n```",
    ),
    (
        "builtin:code:06",
        Domain::Code,
        "```sh\n#!/usr/bin/env sh\nset -eu\n\nSRC_DIR=\"${1:?usage: rotate-backup.sh <src_dir> <dest_dir>}\"\nDEST_DIR=\"${2:?usage: rotate-backup.sh <src_dir> <dest_dir>}\"\nSTAMP=\"$(date -u +%Y%m%dT%H%M%SZ)\"\nARCHIVE=\"${DEST_DIR}/snapshot-${STAMP}.tar.gz\"\nTMP_FILE=\"${ARCHIVE}.tmp\"\n\ncleanup() {\n    rm -f \"${TMP_FILE}\"\n}\ntrap cleanup EXIT INT TERM\n\nmkdir -p \"${DEST_DIR}\"\ntar -czf \"${TMP_FILE}\" -C \"${SRC_DIR}\" .\nmv \"${TMP_FILE}\" \"${ARCHIVE}\"\nfind \"${DEST_DIR}\" -name 'snapshot-*.tar.gz' -type f -mtime +14 -delete\n```",
    ),
    (
        "builtin:code:07",
        Domain::Code,
        "```typescript\ntype Listener<T> = (payload: T) => void;\n\nexport class Signal<T> {\n  private readonly listeners = new Set<Listener<T>>();\n\n  subscribe(fn: Listener<T>): () => void {\n    this.listeners.add(fn);\n    return () => {\n      this.listeners.delete(fn);\n    };\n  }\n\n  emit(payload: T): void {\n    for (const fn of [...this.listeners]) {\n      fn(payload);\n    }\n  }\n\n  get size(): number {\n    return this.listeners.size;\n  }\n}\n```",
    ),
    (
        "builtin:code:08",
        Domain::Code,
        "```c\n#include <stddef.h>\n#include <stdint.h>\n\ntypedef struct {\n    uint8_t *base;\n    size_t capacity;\n    size_t offset;\n} Arena;\n\nstatic size_t align_up(size_t value, size_t align) {\n    return (value + (align - 1)) & ~(align - 1);\n}\n\nvoid *arena_alloc(Arena *arena, size_t size, size_t align) {\n    size_t start = align_up(arena->offset, align);\n    if (start > arena->capacity || size > arena->capacity - start) {\n        return NULL;\n    }\n    arena->offset = start + size;\n    return arena->base + start;\n}\n```",
    ),
    (
        "builtin:code:09",
        Domain::Code,
        "```go\npackage pool\n\nimport (\n\t\"context\"\n\t\"sync\"\n)\n\nfunc RunBounded[T any](ctx context.Context, workers int, jobs <-chan T, fn func(context.Context, T)) {\n\tif workers < 1 {\n\t\tworkers = 1\n\t}\n\tvar wg sync.WaitGroup\n\twg.Add(workers)\n\tfor i := 0; i < workers; i++ {\n\t\tgo func() {\n\t\t\tdefer wg.Done()\n\t\t\tfor {\n\t\t\t\tselect {\n\t\t\t\tcase <-ctx.Done():\n\t\t\t\t\treturn\n\t\t\t\tcase job, ok := <-jobs:\n\t\t\t\t\tif !ok {\n\t\t\t\t\t\treturn\n\t\t\t\t\t}\n\t\t\t\t\tfn(ctx, job)\n\t\t\t\t}\n\t\t\t}\n\t\t}()\n\t}\n\twg.Wait()\n}\n```",
    ),
    // -------------------------------------------------------------------------
    // MathQa (10 passages)
    // -------------------------------------------------------------------------
    (
        "builtin:math_qa:00",
        Domain::MathQa,
        "Problem: A water tank is filled by pipe A in 6 hours and by pipe B in 9 hours, while drain C empties a full tank in 18 hours. If all three are opened simultaneously starting from an empty tank, how long does it take to fill the tank?\n\nSolution: Express each rate in tanks per hour: pipe A contributes +1/6, pipe B contributes +1/9, and drain C contributes -1/18. Finding a common denominator of 18 gives 3/18 + 2/18 - 1/18 = 4/18 = 2/9 tanks per hour. The time required to reach 1 full tank is the reciprocal of the net rate: 9/2 = 4.5 hours (4 hours and 30 minutes). Check: in 4.5 hours, A supplies 0.75, B supplies 0.50, and C drains 0.25, leaving 0.75 + 0.50 - 0.25 = 1.00 tank.",
    ),
    (
        "builtin:math_qa:01",
        Domain::MathQa,
        "Problem: Find all real values of x satisfying x^2 - 7x + 10 = 0, and verify the sum and product of the roots.\n\nSolution: Factor the quadratic by looking for two integers whose product is 10 and whose sum is -7. The pair (-2, -5) satisfies (-2)(-5) = 10 and (-2) + (-5) = -7, so (x - 2)(x - 5) = 0. Thus x = 2 or x = 5. By Vieta's formulas for ax^2 + bx + c = 0, the sum of roots should be -b/a = 7 (indeed 2 + 5 = 7) and the product should be c/a = 10 (indeed 2 * 5 = 10).",
    ),
    (
        "builtin:math_qa:02",
        Domain::MathQa,
        "Problem: A committee of 4 members is chosen from 5 engineers and 4 designers. How many committees contain at least 2 engineers?\n\nSolution: Partition the valid committees by the exact number of engineers k in {2, 3, 4}.\n- k = 2: C(5, 2) * C(4, 2) = 10 * 6 = 60.\n- k = 3: C(5, 3) * C(4, 1) = 10 * 4 = 40.\n- k = 4: C(5, 4) * C(4, 0) = 5 * 1 = 5.\nSumming the disjoint cases yields 60 + 40 + 5 = 105 committees. Cross-check via complement: total committees C(9, 4) = 126; invalid cases have 0 engineers (C(4, 4) = 1) or 1 engineer (C(5, 1) * C(4, 3) = 20), leaving 126 - 21 = 105.",
    ),
    (
        "builtin:math_qa:03",
        Domain::MathQa,
        "Problem: Evaluate the definite integral of f(x) = 3x^2 - 4x + 5 from x = 1 to x = 4.\n\nSolution: An antiderivative of 3x^2 - 4x + 5 is F(x) = x^3 - 2x^2 + 5x. By the Fundamental Theorem of Calculus, the definite integral equals F(4) - F(1). Compute F(4) = 64 - 32 + 20 = 52 and F(1) = 1 - 2 + 5 = 4. Subtracting gives 52 - 4 = 48.",
    ),
    (
        "builtin:math_qa:04",
        Domain::MathQa,
        "Problem: Determine the eigenvalues of the 2x2 symmetric matrix A = [[5, 2], [2, 2]].\n\nSolution: The characteristic polynomial is det(A - lambda I) = (5 - lambda)(2 - lambda) - 4 = lambda^2 - 7 lambda + 6. Factoring gives (lambda - 6)(lambda - 1) = 0, so the eigenvalues are lambda_1 = 6 and lambda_2 = 1. Check trace and determinant: trace(A) = 5 + 2 = 7 = 6 + 1, and det(A) = 10 - 4 = 6 = 6 * 1. Because A is real symmetric, its eigenvectors are orthogonal.",
    ),
    (
        "builtin:math_qa:05",
        Domain::MathQa,
        "Problem: A sensor reports a false positive with probability 0.04 when a machine is healthy, and detects a fault with probability 0.95 when the machine is actually faulty. If 2% of machines are faulty, what is the probability that a machine triggering an alarm is genuinely faulty?\n\nSolution: Let F denote a faulty machine and A denote an alarm. We are given P(F) = 0.02, P(A | F) = 0.95, and P(A | not F) = 0.04. By the law of total probability, P(A) = 0.02 * 0.95 + 0.98 * 0.04 = 0.019 + 0.0392 = 0.0582. Applying Bayes' theorem gives P(F | A) = 0.019 / 0.0582, which is approximately 0.3265, or 32.65%.",
    ),
    (
        "builtin:math_qa:06",
        Domain::MathQa,
        "Problem: Find the remainder when 7^100 is divided by 13.\n\nSolution: Because 13 is prime and gcd(7, 13) = 1, Fermat's Little Theorem states that 7^12 = 1 (mod 13). Write the exponent 100 as 12 * 8 + 4. Then 7^100 = (7^12)^8 * 7^4 = 1^8 * 7^4 = 7^4 (mod 13). Compute iteratively: 7^2 = 49 = 10 (mod 13), and 7^4 = 10^2 = 100 = 13 * 7 + 9 = 9 (mod 13). Therefore the remainder is 9.",
    ),
    (
        "builtin:math_qa:07",
        Domain::MathQa,
        "Problem: An arithmetic progression has first term a_1 = 7 and common difference d = 3. What is the sum of its first 20 terms?\n\nSolution: The twentieth term is a_20 = a_1 + (20 - 1)d = 7 + 19 * 3 = 64. The sum of the first n terms of an arithmetic progression is S_n = n * (a_1 + a_n) / 2. Substituting n = 20 gives S_20 = 20 * (7 + 64) / 2 = 10 * 71 = 710.",
    ),
    (
        "builtin:math_qa:08",
        Domain::MathQa,
        "Problem: Three switches A, B, and C control a relay that activates if and only if (A AND B) OR (NOT A AND C) is true. Simplify the output when B = true and C = false, and determine which input assignments activate the relay.\n\nSolution: Substitute B = true and C = false into (A AND B) OR (NOT A AND C): the first clause reduces to A, and the second clause reduces to (NOT A AND false) = false. Hence the relay reduces to A alone under (B = true, C = false). In general, the expression is a 2-to-1 multiplexer selecting B when A is true and C when A is false, so it activates for exactly four of the eight assignments: (T, T, F), (T, T, T), (F, F, T), and (F, T, T).",
    ),
    (
        "builtin:math_qa:09",
        Domain::MathQa,
        "Problem: A right circular cylinder has radius r = 5 cm and height h = 12 cm. Find its volume and total surface area in terms of pi.\n\nSolution: Volume is V = pi * r^2 * h = pi * 25 * 12 = 300 pi cubic centimeters. Total surface area combines the two circular bases (2 * pi * r^2) and the lateral rectangle (2 * pi * r * h): S = 2 * pi * 25 + 2 * pi * 5 * 12 = 50 pi + 120 pi = 170 pi square centimeters.",
    ),
    // -------------------------------------------------------------------------
    // Multilingual (10 passages)
    // -------------------------------------------------------------------------
    (
        "builtin:multilingual:00",
        Domain::Multilingual,
        "En los valles andinos de gran altitud, las terrazas de cultivo regulan tanto la erosión como el microclima nocturno. Los muros de piedra absorben el calor solar durante la tarde y lo liberan lentamente al caer la helada, protegiendo los brotes jóvenes de papa y quinua. Además, los canales de riego escalonados distribuyen el agua de deshielo con poca pérdida por escorrentía.",
    ),
    (
        "builtin:multilingual:01",
        Domain::Multilingual,
        "La conception d'une grille horaire ferroviaire cadencée repose sur la symétrie des correspondances. Lorsque les trains régionaux convergent tous à la minute zéro dans une gare nodale, les voyageurs peuvent changer de ligne en quelques minutes sans consulter un tableau complexe. Ce modèle exige toutefois des marges de régularité bien calibrées afin qu'un léger retard sur une branche ne se propage pas à l'ensemble du réseau.",
    ),
    (
        "builtin:multilingual:02",
        Domain::Multilingual,
        "Bei mechanischen Präzisionsuhren bestimmt die Hemmung, wie gleichmäßig die Energie der Zugfeder an die Unruh abgegeben wird. Kleinste Reibungsänderungen an den Ankerpaletten verschieben die Ganggenauigkeit um mehrere Sekunden pro Tag. Moderne Uhrmacher kombinieren daher klassische Geometrien mit reibungsarmen Siliziumbauteilen, die unempfindlich gegenüber Magnetfeldern und Temperaturschwankungen sind.",
    ),
    (
        "builtin:multilingual:03",
        Domain::Multilingual,
        "日本の焼き物では、土の粒子や釉薬の配合だけでなく、窯の中の炎の流れが器の表情を大きく左右します。同じ形に成形した茶碗であっても、灰が自然に降りかかる場所と直接火が当たらない場所では、焼き上がりの色合いや手触りがまったく異なります。職人は焼成温度の記録を丹念に残し、季節ごとの湿度に合わせて乾燥時間を調整します。",
    ),
    (
        "builtin:multilingual:04",
        Domain::Multilingual,
        "在分布式存储系统中，副本一致性与请求延迟之间始终存在权衡。如果每次写入都等待所有节点确认，尾部延迟会随着集群规模扩大而迅速上升；若采用多数派确认机制，系统既能容忍少数节点短暂故障，又能通过日志任期号避免脑裂。工程实践中通常结合批量提交与心跳租约，在保证数据安全的前提下维持稳定的吞吐量。",
    ),
    (
        "builtin:multilingual:05",
        Domain::Multilingual,
        "조수 간만의 차가 큰 서해안 갯벌은 하루에 두 번 바닷물에 잠겼다가 드러나며 독특한 생태계를 이룹니다. 썰물 때 노출된 미세 조류는 광합성을 통해 1차 생산을 담당하고, 갯지렁이와 게류는 퇴적층을 뒤섞어 산소를 공급합니다. 이러한 자연 정화 작용 덕분에 갯벌은 연안 수질을 안정시키고 철새들에게 중요한 중간 기착지가 됩니다.",
    ),
    (
        "builtin:multilingual:06",
        Domain::Multilingual,
        "تعتمد الأقواس الحجرية في العمارة التاريخية على توزيع قوى الضغط على طول المنحنى نحو الدعائم الجانبية، مما يسمح بتغطية فضاءات واسعة دون الحاجة إلى عوارض خشبية طويلة. ويُعد حجر العقد في قمة القوس العنصر الحاسم الذي يثبت البناء بأكمله في حالة توازن مستقر. وقد طوّر البناؤون عبر القرون أشكالاً متعددة مثل القوس المدبب لتقليل الدفع الأفقي وزيادة الارتفاع.",
    ),
    (
        "builtin:multilingual:07",
        Domain::Multilingual,
        "A acústica de uma sala de concertos depende do equilíbrio entre o som direto que chega aos ouvintes e as primeiras reflexões laterais. Paredes revestidas com painéis de madeira difusores evitam ecos metálicos e criam uma sensação envolvente sem mascarar a articulação dos instrumentos de corda. Durante os ensaios inaugurais, engenheiros ajustam cortinas móveis para calibrar o tempo de reverberação conforme o repertório.",
    ),
    (
        "builtin:multilingual:08",
        Domain::Multilingual,
        "प्राचीन वेधशालाओं में पत्थर और पीतल से बने विशाल यंत्रों का उपयोग सूर्य, चंद्रमा और ग्रहों की स्थिति मापने के लिए किया जाता था। बड़े पैमाने के कारण कोणों के मापन में त्रुटि बहुत कम हो जाती थी और स्थानीय समय की गणना सटीक रहती थी। आज भी इन संरचनाओं का अध्ययन खगोल विज्ञान और ज्यामिति के व्यावहारिक संगम को समझने में सहायता करता है।",
    ),
    (
        "builtin:multilingual:09",
        Domain::Multilingual,
        "Гидродинамика речных излучин определяется взаимодействием продольного течения и поперечной циркуляции воды. У вогнутого берега скорость потока возрастает, постепенно подмывая грунт, тогда как у выпуклого берега замедление воды приводит к отложению песка и гальки. Наблюдая за этими процессами на протяжении десятилетий, геоморфологи прогнозируют смещение русла и проектируют устойчивые мостовые опоры.",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "mummu_corpus_test_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn builtin_corpus_covers_all_five_domains_with_unique_passages() {
        let corpus = CalibrationCorpus::from_builtin();
        assert_eq!(corpus.source(), &CorpusSource::Builtin);
        assert!(
            corpus.len() >= 40,
            "expected at least 40 built-in passages, got {}",
            corpus.len()
        );
        assert_eq!(corpus.len(), BUILTIN_PASSAGES.len());

        let counts = corpus.domain_counts();
        for domain in Domain::ALL {
            assert!(
                counts[domain.index()] >= 8,
                "domain {domain} should have at least 8 passages, got {}",
                counts[domain.index()]
            );
        }

        // Verify all IDs and content hashes are strictly unique and non-empty.
        let mut ids = HashSet::new();
        let mut hashes = HashSet::new();
        for p in corpus.passages() {
            assert_ne!(p.id.trim(), "");
            assert!(
                p.text.trim().len() >= 80,
                "passage {} is unexpectedly short",
                p.id
            );
            assert!(ids.insert(p.id.clone()), "duplicate id {}", p.id);
            assert!(
                hashes.insert(p.content_hash()),
                "duplicate content hash for {}",
                p.id
            );
        }
    }

    #[test]
    fn batches_are_stratified_across_all_domains() {
        let corpus = CalibrationCorpus::from_builtin();
        let cfg = StreamConfig {
            batch_size: 10,
            seed: 17,
            val_fraction: 0.2,
            repeat: false,
        };
        let batches: Vec<Vec<Passage>> = corpus.train_stream(cfg).collect();
        assert_eq!(batches.len(), 4, "40 train passages / 10 per batch = 4");

        for (bi, batch) in batches.iter().enumerate() {
            assert_eq!(batch.len(), 10, "batch {bi} should have 10 passages");
            let mut per_domain = [0usize; 5];
            for p in batch {
                per_domain[p.domain.index()] += 1;
            }
            for domain in Domain::ALL {
                assert_eq!(
                    per_domain[domain.index()],
                    2,
                    "batch {bi} should have exactly 2 passages for {domain}"
                );
            }
        }
    }

    #[test]
    fn streaming_is_deterministic_and_seed_sensitive() {
        let corpus = CalibrationCorpus::from_builtin();
        let cfg_a = StreamConfig {
            batch_size: 8,
            seed: 12345,
            val_fraction: 0.2,
            repeat: false,
        };
        let cfg_b = StreamConfig {
            seed: 99999,
            ..cfg_a
        };

        let run1: Vec<Vec<Passage>> = corpus.train_stream(cfg_a).collect();
        let run2: Vec<Vec<Passage>> = corpus.train_stream(cfg_a).collect();
        let run_other: Vec<Vec<Passage>> = corpus.train_stream(cfg_b).collect();

        assert_eq!(run1, run2, "same seed must yield identical batches");
        assert_ne!(run1, run_other, "different seeds should alter ordering");

        let val1: Vec<Vec<Passage>> = corpus.validation_stream(cfg_a).collect();
        let val2: Vec<Vec<Passage>> = corpus.validation_stream(cfg_a).collect();
        assert_eq!(val1, val2, "validation stream must be deterministic");
    }

    #[test]
    fn train_and_validation_streams_are_strictly_disjoint() {
        // Inject exact duplicate texts (with different IDs and trailing whitespace)
        // to prove deduplication prevents any leakage across train and val.
        let mut raw = builtin_corpus();
        let dup = Passage {
            id: "injected:dup:00".to_owned(),
            domain: raw[0].domain,
            text: format!("  {}  \n", raw[0].text),
        };
        raw.push(dup);

        let corpus = CalibrationCorpus::from_passages(raw, CorpusSource::Builtin);
        assert_eq!(
            corpus.len(),
            BUILTIN_PASSAGES.len(),
            "duplicate content must be collapsed before splitting"
        );

        for seed in [0_u64, 1, 42, 777, u64::MAX] {
            let cfg = StreamConfig {
                batch_size: 10,
                seed,
                val_fraction: 0.2,
                repeat: false,
            };
            let train: Vec<Passage> = corpus.train_stream(cfg).flatten().collect();
            let val: Vec<Passage> = corpus.validation_stream(cfg).flatten().collect();

            assert_ne!(train.len(), 0);
            assert_ne!(val.len(), 0);
            assert_eq!(train.len() + val.len(), corpus.len());
            assert!(
                are_disjoint(&train, &val),
                "train and validation overlapped for seed {seed}"
            );

            // Every domain must be represented in both train and validation.
            let train_domains: HashSet<Domain> = train.iter().map(|p| p.domain).collect();
            let val_domains: HashSet<Domain> = val.iter().map(|p| p.domain).collect();
            assert_eq!(train_domains.len(), 5);
            assert_eq!(val_domains.len(), 5);
        }
    }

    #[test]
    fn repeating_stream_stays_stratified_and_disjoint_from_validation() {
        let corpus = CalibrationCorpus::from_builtin();
        let cfg = StreamConfig {
            batch_size: 10,
            seed: 7,
            val_fraction: 0.2,
            repeat: true,
        };
        let val: Vec<Passage> = corpus.validation_stream(cfg).flatten().collect();
        let multi_epoch: Vec<Vec<Passage>> = corpus.train_stream(cfg).take(12).collect();
        assert_eq!(multi_epoch.len(), 12);

        let flattened: Vec<Passage> = multi_epoch.iter().flatten().cloned().collect();
        assert_eq!(flattened.len(), 120);
        assert!(
            are_disjoint(&flattened, &val),
            "repeating train stream must never emit validation passages"
        );

        for batch in &multi_epoch {
            let domains: HashSet<Domain> = batch.iter().map(|p| p.domain).collect();
            assert_eq!(domains.len(), 5);
        }
    }

    #[test]
    fn load_from_dir_parses_jsonl_txt_subdirs_and_deduplicates() {
        let dir = unique_temp_dir("local_load");
        let code_dir = dir.join("code");
        fs::create_dir_all(&code_dir).expect("create code subdir");

        // 1. JSONL file with explicit and inferred domains plus a duplicate entry.
        let jsonl_path = dir.join("mixed.jsonl");
        let jsonl_body = concat!(
            "{\"id\":\"j1\",\"domain\":\"math_qa\",\"text\":\"Solve 2x + 3 = 11 by subtracting 3 and dividing by 2 to obtain x = 4.\"}\n",
            "{\"domain\":\"conversation\",\"text\":\"User: Hello?\\nAssistant: Ready to help with your calibration run.\"}\n",
            "{\"id\":\"j1-dup\",\"domain\":\"math_qa\",\"text\":\"Solve 2x + 3 = 11 by subtracting 3 and dividing by 2 to obtain x = 4.\"}\n",
        );
        fs::write(&jsonl_path, jsonl_body).expect("write jsonl");

        // 2. Plain text file inside `code/` subdirectory (domain inferred from parent dir).
        let txt_path = code_dir.join("snippets.txt");
        let txt_body = "fn add(a: i32, b: i32) -> i32 { a + b }\n\nfn mul(a: i32, b: i32) -> i32 { a * b }\n";
        fs::write(&txt_path, txt_body).expect("write txt");

        // 3. Plain text file with domain inferred from file stem.
        let multi_path = dir.join("multilingual_notes.txt");
        fs::write(&multi_path, "Bonjour tout le monde, ceci est un texte de calibration.\n")
            .expect("write multilingual txt");

        let corpus = CalibrationCorpus::from_dir(&dir).expect("load local dir");
        assert_eq!(corpus.source(), &CorpusSource::LocalDir(dir.clone()));
        assert_eq!(corpus.len(), 5, "duplicate JSONL entry must be removed");

        let counts = corpus.domain_counts();
        assert_eq!(counts[Domain::MathQa.index()], 1);
        assert_eq!(counts[Domain::Conversation.index()], 1);
        assert_eq!(counts[Domain::Code.index()], 2);
        assert_eq!(counts[Domain::Multilingual.index()], 1);

        // Round-trip via write_jsonl and verify identical content hashes.
        let out_dir = unique_temp_dir("roundtrip");
        let out_file = out_dir.join("export.jsonl");
        write_jsonl(&out_file, corpus.passages()).expect("write_jsonl");
        let reloaded = CalibrationCorpus::from_dir(&out_dir).expect("reload jsonl");
        assert_eq!(reloaded.len(), corpus.len());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn domain_parse_and_display_roundtrip() {
        for domain in Domain::ALL {
            assert_eq!(Domain::parse(domain.as_str()), Some(domain));
            assert_eq!(Domain::parse(&domain.to_string().to_uppercase()), Some(domain));
        }
        assert_eq!(Domain::parse("chat"), Some(Domain::Conversation));
        assert_eq!(Domain::parse("math"), Some(Domain::MathQa));
        assert_eq!(Domain::parse("unknown_domain"), None);
    }
}
