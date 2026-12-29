//! **Output-quality evaluators**: is the output *good* — intelligible
//! speech, correct answers — rather than close to some reference
//! implementation. [`crate::auto`] judges every optimisation with these, and
//! the parity tests gate on them.
//!
//! - Speech: [`wer`] of a [`crate::models::whisper`] transcript against the
//!   text that was meant ([`transcribe`] / [`speech_wer`]).
//! - Language models: [`PROBES`], short prompts with checkable answers,
//!   scored by exact match of the greedy output ([`run_probes`]).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use crate::audio::mel;
use crate::models::whisper::Whisper;

/// Lowercase, punctuation stripped (apostrophes dropped inside words, other
/// marks become spaces), whitespace-split words.
#[must_use]
pub fn normalize_words(s: &str) -> Vec<String> {
    let mut t = String::with_capacity(s.len());
    for c in s.chars() {
        if c == '\'' || c == '\u{2019}' {
            continue;
        }
        if c.is_alphanumeric() {
            t.extend(c.to_lowercase());
        } else {
            t.push(' ');
        }
    }
    t.split_whitespace().map(str::to_string).collect()
}

/// Word error rate of `hypothesis` against `reference` (both
/// [`normalize_words`]): word-level Levenshtein distance over the reference
/// length. 0 = perfect; may exceed 1 with many insertions. An empty
/// reference scores 0 for an empty hypothesis, else 1.
#[must_use]
pub fn wer(reference: &str, hypothesis: &str) -> f64 {
    let (r, h) = (normalize_words(reference), normalize_words(hypothesis));
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hw) in h.iter().enumerate() {
            let sub = prev[j] + usize::from(rw != hw);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

/// Where a Whisper checkpoint lives, if anywhere: `MUMMU_WHISPER_DIR`, the
/// path cached under the [`crate::persist`] key `whisper-dir`,
/// `<persist dir>/whisper-tiny.en`, `~/Projects/whisper-tiny.en`. A
/// directory counts when it holds a converted Whisper (its `.gguf` of
/// experts and `config.json`): a dense checkpoint no longer loads.
#[must_use]
pub fn whisper_dir() -> Option<PathBuf> {
    // Whisper loads only from a file of experts ([`Whisper::load`]): a
    // directory holding its `.gguf` (a dense `model.safetensors` is refused).
    let ok = |p: PathBuf| {
        let gguf = std::fs::read_dir(&p).ok()?.filter_map(Result::ok).any(|e| e.path().extension().is_some_and(|x| x == "gguf"));
        (gguf && p.join("config.json").is_file()).then_some(p)
    };
    std::env::var_os("MUMMU_WHISPER_DIR")
        .map(PathBuf::from)
        .and_then(ok)
        .or_else(|| crate::persist::read("whisper-dir").map(|s| PathBuf::from(s.trim())).and_then(ok))
        .or_else(|| ok(crate::persist::dir().join("whisper-tiny.en")))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Projects/whisper-tiny.en")).and_then(ok))
}

/// [`asr`]'s; `None`: not looked for yet.
/// The generation counts `forget_asr`s, so a load that started before one
/// does not put the model back after it.
static ASR: Mutex<(u64, Option<Option<Arc<Whisper>>>)> = Mutex::new((0, None));

/// Let go of [`asr`]'s Whisper (~170 MiB) once a clip is judged; the next
/// caller loads it again. Whoever still holds it keeps it.
pub(crate) fn forget_asr() {
    let mut w = ASR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    w.0 += 1;
    if matches!(w.1, Some(Some(_))) {
        w.1 = None;
    }
}

/// What [`asr`] would take: its weights and, about as much again, what it
/// computes on 30 s of audio. 0 without one, or with it loaded.
pub(crate) fn asr_bytes() -> u64 {
    if ASR.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1.is_some() {
        return 0;
    }
    whisper_dir().and_then(|d| std::fs::metadata(d.join("model.safetensors")).ok()).map_or(0, |m| 2 * m.len())
}

/// The process's Whisper (loaded on the CPU, kept until a tune has judged with it), or
/// `None` when no checkpoint is found or it fails to load. `MUMMU_ASR=off`
/// disables it.
#[must_use]
pub fn asr() -> Option<Arc<Whisper>> {
    let (generation, kept) = {
        let w = ASR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (w.0, w.1.clone())
    };
    if let Some(kept) = kept {
        return kept;
    }
    // Loaded outside the lock: loading unpacks weights on the pool, and a
    // worker waiting in it may take up work that asks for this same model
    // — held across that, the lock is the freeze of 2026-12-25. Two that
    // load at once waste the work, no more; a `forget_asr` during the
    // load still wins, and the verdict (loaded or not) is kept as before.
    let loaded = if std::env::var("MUMMU_ASR").is_ok_and(|v| v == "off" || v == "0") {
        None
    } else if let Some(dir) = whisper_dir() {
        match Whisper::load(&dir, &crate::backend::cpu_device()) {
            Ok(w) => Some(Arc::new(w)),
            Err(e) => {
                eprintln!("mummu::eval: whisper at {} failed to load: {e}", dir.display());
                None
            }
        }
    } else {
        None
    };
    let mut w = ASR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if w.0 == generation && w.1.is_none() {
        w.1 = Some(loaded.clone());
    }
    w.1.clone().unwrap_or(loaded)
}

/// Transcript of mono `pcm` at `rate` Hz (resampled to 16 kHz; split into
/// ≤ 30 s windows). Memoised by content, so a baseline judged many times is
/// transcribed once.
///
/// # Errors
/// Decoding the tokens fails.
pub fn transcribe(w: &Whisper, pcm: &[f32], rate: u32) -> Result<String, String> {
    use std::hash::{Hash, Hasher};
    static MEMO: OnceLock<Mutex<std::collections::HashMap<u64, String>>> = OnceLock::new();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    rate.hash(&mut h);
    pcm.iter().for_each(|v| v.to_bits().hash(&mut h));
    let key = h.finish();
    let memo = MEMO.get_or_init(Mutex::default);
    if let Some(t) = memo.lock().ok().and_then(|m| m.get(&key).cloned()) {
        return Ok(t);
    }
    let x = mel::resample(pcm, rate, mel::SAMPLE_RATE);
    let win = 30 * mel::SAMPLE_RATE as usize;
    let mut parts = Vec::new();
    for chunk in x.chunks(win) {
        parts.push(w.transcribe(chunk)?);
    }
    let t = parts.join(" ");
    if let Ok(mut m) = memo.lock() {
        m.insert(key, t.clone());
    }
    Ok(t)
}

/// WER of `pcm` (at `rate`) spoken as `text`, with the process's
/// [`asr`]; `None` without one.
#[must_use]
pub fn speech_wer(pcm: &[f32], rate: u32, text: &str) -> Option<f64> {
    let w = asr()?;
    transcribe(&w, pcm, rate).ok().map(|t| wer(text, &t))
}

/// Character error rate of `hypothesis` against `reference`: Levenshtein
/// distance over the characters of the [`normalize_words`] forms (words
/// joined by one space) over the reference length. Finer than [`wer`]: a
/// near-miss ("sheep" → "sheet") costs one character, not a word.
#[must_use]
pub fn cer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = normalize_words(reference).join(" ").chars().collect();
    let h: Vec<char> = normalize_words(hypothesis).join(" ").chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rc) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hc) in h.iter().enumerate() {
            let sub = prev[j] + usize::from(rc != hc);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

/// The speech evaluation set (`eval-speech.tsv`): `(text, Kokoro phoneme
/// ids)` per line — minimal-pair word lists (no sentence context for the
/// ASR's language model to lean on), tongue-twisters, rare proper nouns,
/// numbers and dates, homophones, long sentences and one- or two-word
/// clips. Disjoint from Kokoro's calibration sample. Ids are Kokoro v1.0
/// vocab indices of misaki-style American IPA (Tang's lexicon).
#[must_use]
pub fn speech_set() -> Vec<(&'static str, Vec<u32>)> {
    include_str!("eval-speech.tsv")
        .lines()
        .filter_map(|l| {
            let (t, ids) = l.split_once('\t')?;
            Some((t, ids.split_whitespace().filter_map(|v| v.parse().ok()).collect()))
        })
        .collect()
}

/// How intelligible one clip is, judged against a full-precision clip of
/// the same text ([`speech_score`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechScore {
    /// What the ASR heard.
    pub heard: String,
    /// [`wer`] against the intended text.
    pub wer: f64,
    /// [`cer`] against the intended text.
    pub cer: f64,
    /// Mean negative log-probability (nats/token, EOS included) of the
    /// *full-precision clip's* transcript, teacher-forced on this clip: how
    /// surprised the ASR is to hear what good audio says. Continuous, so it
    /// moves before a single word flips.
    pub nll: f64,
}

/// Largest acceptable rise in [`SpeechScore::cer`] (absolute).
pub const SPEECH_MAX_CER_RISE: f64 = 0.03;
/// Largest acceptable rise in [`SpeechScore::nll`] (nats/token).
pub const SPEECH_MAX_NLL_RISE: f64 = 0.03;
/// Largest acceptable rise in [`SpeechScore::wer`] (absolute).
pub const SPEECH_MAX_WER_RISE: f64 = 0.05;

fn hash_pcm(pcm: &[f32], rate: u32, extra: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    rate.hash(&mut h);
    extra.hash(&mut h);
    pcm.iter().for_each(|v| v.to_bits().hash(&mut h));
    h.finish()
}

fn memo<T: Clone>(m: &OnceLock<Mutex<std::collections::HashMap<u64, T>>>, key: u64, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let m = m.get_or_init(Mutex::default);
    if let Some(v) = m.lock().ok().and_then(|m| m.get(&key).cloned()) {
        return Ok(v);
    }
    let v = f()?;
    if let Ok(mut g) = m.lock() {
        g.insert(key, v.clone());
    }
    Ok(v)
}

/// Mean negative log-probability of `transcript` teacher-forced on `pcm`
/// (at `rate`; 16 kHz windows of ≤ 30 s — longer audio is cut into equal
/// windows and `transcript` must then be the per-window transcripts joined
/// by `\n`). Memoised.
///
/// # Errors
/// Tokenising fails, or the window count doesn't match.
pub fn forced_nll(w: &Whisper, pcm: &[f32], rate: u32, transcript: &str) -> Result<f64, String> {
    static MEMO: OnceLock<Mutex<std::collections::HashMap<u64, f64>>> = OnceLock::new();
    memo(&MEMO, hash_pcm(pcm, rate, transcript), || {
        let x = mel::resample(pcm, rate, mel::SAMPLE_RATE);
        let win = 30 * mel::SAMPLE_RATE as usize;
        let parts: Vec<&str> = transcript.split('\n').collect();
        let chunks: Vec<&[f32]> = x.chunks(win).collect();
        if parts.len() != chunks.len().max(1) {
            return Err(format!("{} transcript windows for {} audio windows", parts.len(), chunks.len()));
        }
        let (mut sum, mut n) = (0f64, 0usize);
        for (c, t) in chunks.iter().zip(&parts) {
            let lp = w.force_logprobs(c, &w.text_ids(t)?);
            sum -= lp.iter().map(|v| f64::from(*v)).sum::<f64>();
            n += lp.len();
        }
        Ok(sum / n.max(1) as f64)
    })
}

/// Per-window transcripts of `pcm` joined by `\n` (the form [`forced_nll`]
/// takes). Memoised through [`transcribe`]'s windows.
///
/// # Errors
/// Decoding fails.
pub fn transcribe_windows(w: &Whisper, pcm: &[f32], rate: u32) -> Result<String, String> {
    static MEMO: OnceLock<Mutex<std::collections::HashMap<u64, String>>> = OnceLock::new();
    memo(&MEMO, hash_pcm(pcm, rate, "windows"), || {
        let x = mel::resample(pcm, rate, mel::SAMPLE_RATE);
        let win = 30 * mel::SAMPLE_RATE as usize;
        let mut parts = Vec::new();
        for chunk in x.chunks(win) {
            parts.push(w.transcribe(chunk)?);
        }
        if parts.is_empty() {
            parts.push(String::new());
        }
        Ok(parts.join("\n"))
    })
}

/// Score `pcm` (meant to say `text`) against `base`, a full-precision clip
/// of the same text at the same rate: [`SpeechScore`] of `pcm`, where the
/// forced transcript is `base`'s own.
///
/// # Errors
/// Decoding or tokenising fails.
pub fn speech_score(w: &Whisper, pcm: &[f32], base: &[f32], rate: u32, text: &str) -> Result<SpeechScore, String> {
    let said = transcribe_windows(w, base, rate)?;
    let heard = transcribe_windows(w, pcm, rate)?;
    // `base`'s transcript is forced window by window; with a different
    // window count (very different lengths) the clip's own is the fallback.
    let n = |x: &[f32]| mel::resample(x, rate, mel::SAMPLE_RATE).len().div_ceil(30 * mel::SAMPLE_RATE as usize);
    let nll = forced_nll(w, pcm, rate, if n(pcm) == n(base) { &said } else { &heard })?;
    let flat = heard.replace('\n', " ");
    Ok(SpeechScore { wer: wer(text, &flat), cer: cer(text, &flat), nll, heard: flat })
}

/// Normalised intelligibility distance of `pcm` from `base` (both meant to
/// say `text`, full precision `base`): the largest of the rises in WER,
/// CER and forced NLL over `base`'s own, each over its limit
/// ([`SPEECH_MAX_WER_RISE`], [`SPEECH_MAX_CER_RISE`],
/// [`SPEECH_MAX_NLL_RISE`]). ≤ 1 is acceptable. `None` without an [`asr`]
/// or when decoding fails.
#[must_use]
pub fn speech_distance(pcm: &[f32], base: &[f32], rate: u32, text: &str) -> Option<f64> {
    let w = asr()?;
    let got = speech_score(&w, pcm, base, rate, text).ok()?;
    let reference = speech_score(&w, base, base, rate, text).ok()?;
    let d = speech_rise(&got, &reference);
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace") {
        eprintln!(
            "mummu::eval: WER {:.3} CER {:.3} NLL {:.3} vs full precision {:.3} / {:.3} / {:.3} -> {d:.2}",
            got.wer, got.cer, got.nll, reference.wer, reference.cer, reference.nll
        );
    }
    Some(d)
}

/// [`speech_distance`] from two scores: the worst normalised rise.
#[must_use]
pub fn speech_rise(got: &SpeechScore, base: &SpeechScore) -> f64 {
    ((got.wer - base.wer) / SPEECH_MAX_WER_RISE)
        .max((got.cer - base.cer) / SPEECH_MAX_CER_RISE)
        .max((got.nll - base.nll) / SPEECH_MAX_NLL_RISE)
        .max(0.0)
}

/// One LM task probe: a prompt and the answer its greedy completion must
/// start with (compared as [`normalize_words`]).
#[derive(Debug, Clone, Copy)]
pub struct Probe {
    pub prompt: &'static str,
    pub answer: &'static str,
}

/// Short prompts with one checkable answer each: arithmetic, capitals,
/// common completions. Plain-text Q/A, so base and chat models both read
/// them; [`run_probes`] adds a two-shot prefix fixing the answer format.
pub const PROBES: &[Probe] = &[
    Probe { prompt: "What is 2 + 3?", answer: "5" },
    Probe { prompt: "What is 7 + 6?", answer: "13" },
    Probe { prompt: "What is 9 - 4?", answer: "5" },
    Probe { prompt: "What is 6 * 7?", answer: "42" },
    Probe { prompt: "What is 12 + 30?", answer: "42" },
    Probe { prompt: "What is 100 - 1?", answer: "99" },
    Probe { prompt: "What is 8 * 8?", answer: "64" },
    Probe { prompt: "What is the capital of France?", answer: "Paris" },
    Probe { prompt: "What is the capital of Japan?", answer: "Tokyo" },
    Probe { prompt: "What is the capital of Italy?", answer: "Rome" },
    Probe { prompt: "What is the capital of Germany?", answer: "Berlin" },
    Probe { prompt: "What is the capital of Spain?", answer: "Madrid" },
    Probe { prompt: "What is the capital of Egypt?", answer: "Cairo" },
    Probe { prompt: "What color is the sky on a clear day?", answer: "Blue" },
    Probe { prompt: "How many days are in a week?", answer: "7" },
    Probe { prompt: "How many legs does a spider have?", answer: "8" },
    Probe { prompt: "What is the opposite of hot?", answer: "Cold" },
    Probe { prompt: "What comes after Monday?", answer: "Tuesday" },
    Probe { prompt: "What is the largest planet in the solar system?", answer: "Jupiter" },
    Probe { prompt: "What is the chemical symbol for water?", answer: "H2O" },
];

const SHOTS: &str = "Answer with one word or number.\nQ: What is 1 + 1?\nA: 2\nQ: What is the capital of Canada?\nA: Ottawa\n";

/// The full prompt text of `p` (two-shot prefix + `Q: …\nA:`).
#[must_use]
pub fn probe_prompt(p: &Probe) -> String {
    format!("{SHOTS}Q: {}\nA:", p.prompt)
}

/// Does `completion` answer `p` (its first line's words start with the
/// answer's words)?
#[must_use]
pub fn probe_correct(p: &Probe, completion: &str) -> bool {
    let first = completion.trim_start().lines().next().unwrap_or("");
    let (got, want) = (normalize_words(first), normalize_words(p.answer));
    !want.is_empty() && got.len() >= want.len() && got[..want.len()] == want[..]
}

/// Run every [`PROBES`] entry greedily (≤ 8 new tokens) through any
/// [`crate::models::CausalLm`]; returns `Output::Task` with per-probe
/// correctness. Blocks on the model's async decode.
///
/// # Errors
/// Tokenising or decoding fails.
pub fn run_probes<M: crate::models::CausalLm>(
    model: &M,
    tokenizer: &tokenizers::Tokenizer,
    device: &burn::tensor::Device,
) -> Result<crate::auto::Output, String> {
    let mut correct = Vec::with_capacity(PROBES.len());
    for p in PROBES {
        let enc = tokenizer.encode(probe_prompt(p), false).map_err(|e| e.to_string())?;
        let ids = pollster::block_on(model.greedy_generate(enc.get_ids(), 8, device))?;
        let text = tokenizer.decode(&ids, true).map_err(|e| e.to_string())?;
        correct.push(probe_correct(p, &text));
    }
    Ok(crate::auto::Output::Task { correct })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wer_normalises_and_counts_edits() {
        assert!(wer("Hello, World!", "hello world").abs() < 1e-12);
        assert!((wer("the cat sat", "the cat sat down") - 1.0 / 3.0).abs() < 1e-12);
        assert!((wer("the cat sat", "a cat") - 2.0 / 3.0).abs() < 1e-12);
        assert!((wer("don't stop", "dont stop")).abs() < 1e-12);
        assert!((wer("a b c d", "") - 1.0).abs() < 1e-12);
        assert!(wer("", "").abs() < 1e-12);
    }

    #[test]
    fn cer_counts_characters() {
        assert!(cer("Ship, sheep.", "ship sheep").abs() < 1e-12);
        assert!((cer("sheep", "sheet") - 0.2).abs() < 1e-12);
        assert!((cer("ab", "") - 1.0).abs() < 1e-12);
        assert!(cer("", "").abs() < 1e-12);
    }

    #[test]
    fn speech_set_is_disjoint_from_calibration() {
        let set = speech_set();
        assert!((30..=50).contains(&set.len()), "{} items", set.len());
        assert!(set.iter().all(|(t, ids)| !t.is_empty() && !ids.is_empty() && ids.len() <= 510));
        for s in crate::models::kokoro::SAMPLE_TEXT {
            assert!(set.iter().all(|(t, _)| *t != s));
        }
    }

    #[test]
    fn speech_rise_takes_the_worst_margin() {
        let s = |wer, cer, nll| SpeechScore { heard: String::new(), wer, cer, nll };
        let base = s(0.1, 0.05, 0.3);
        assert!(speech_rise(&base, &base).abs() < 1e-12);
        assert!(speech_rise(&s(0.0, 0.0, 0.0), &base).abs() < 1e-12);
        assert!((speech_rise(&s(0.1, 0.05, 0.3 + SPEECH_MAX_NLL_RISE * 2.0), &base) - 2.0).abs() < 1e-9);
        assert!((speech_rise(&s(0.1 + SPEECH_MAX_WER_RISE, 0.05, 0.3), &base) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn probes_match_first_words() {
        let p = Probe { prompt: "", answer: "Paris" };
        assert!(probe_correct(&p, " Paris.\nQ: next"));
        assert!(probe_correct(&p, "paris is the capital"));
        assert!(!probe_correct(&p, " Lyon"));
        assert!(!probe_correct(&p, ""));
        assert_eq!(PROBES.len(), 20);
    }
}
