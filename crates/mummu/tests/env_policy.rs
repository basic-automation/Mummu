//! The environment-variable rule (roadmap: "Remove the last environment
//! variables that choose an optimisation"): no variable may change which
//! kernel, chunk size or placement runs. Those are measured by auto,
//! derived from the hardware, or fixed constants. What may remain is
//! deployment configuration (addresses, directories), debugging aids, and
//! test fixtures naming files on the machine running the test.
//!
//! This test is the check: every `MUMMU_*` name appearing in any crate's
//! `src/` must be on the allowlist below, with its reason. Adding a
//! variable that picks a kernel or variant fails here until someone argues
//! it onto the list — which is the point.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Names allowed in `src/`, grouped by why they are not an optimisation
/// choice.
const ALLOWED: &[&str] = &[
    // Deployment configuration: where to listen, where models and the
    // cache live, what build this is.
    "MUMMU_ADDR",
    "MUMMU_APP_ADDR",
    "MUMMU_APP_OLLAMA_ADDR",
    "MUMMU_OLLAMA_ADDR",
    "MUMMU_OPENAI",
    "MUMMU_APP_OPENAI",
    "MUMMU_MODELS_DIR",
    "MUMMU_CACHE_DIR",
    "MUMMU_CALIB_DIR",
    "MUMMU_BUILD_SHA",
    // Debugging aids: tracing, profiling, the reference-arithmetic
    // emulation, turning auto or the eval transcriber off to see the
    // un-tuned path. None of these is a production setting.
    "MUMMU_AUTO",
    "MUMMU_TRACE",
    "MUMMU_VISION_TRACE",
    "MUMMU_PROFILE",
    "MUMMU_INSITU_REPORT",
    "MUMMU_REF_ARITH",
    "MUMMU_ASR",
    // Test fixtures: paths and thresholds for ignored tests that need
    // real files on the machine, and historical mentions in comments.
    "MUMMU_KOKORO_GOLDEN",
    "MUMMU_KOKORO_PTH",
    "MUMMU_KOKORO_SNR",
    "MUMMU_KOKORO_STREAM",
    "MUMMU_KOKORO_VOICE",
    "MUMMU_LLAMA_SERVER",
    "MUMMU_OLMOE_GGUF",
    "MUMMU_QWEN4EXP_DIR",
    "MUMMU_SEARCH_MODELS",
    "MUMMU_SPLIT_F16",
    "MUMMU_SPLIT_GGUF",
    "MUMMU_SPLIT_OUT",
    "MUMMU_SPLIT_PACK",
    "MUMMU_TEST_HALF",
    "MUMMU_VRAM_LIVE_BUDGET",
    "MUMMU_WHISPER_AS_STORED",
    "MUMMU_WHISPER_DEVICE",
    "MUMMU_WHISPER_DIR",
    "MUMMU_WHISPER_MOE_DIR",
    "MUMMU_WHISPER_PCM_DIR",
    "MUMMU_WHISPER_TRANSCRIPTS",
    "MUMMU_WHISPER_WANT_WER",
    "MUMMU_WHISPER_WITHIN",
];

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Every `MUMMU_*` token in `text`.
fn names_in(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (i, _) in text.match_indices("MUMMU_") {
        let rest = &text[i..];
        let end = rest.find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')).unwrap_or(rest.len());
        out.insert(rest[..end].to_string());
    }
    out
}

#[test]
fn no_variable_chooses_an_optimisation() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("crates dir").flatten() {
        rs_files(&entry.path().join("src"), &mut files);
    }
    assert!(!files.is_empty(), "scanned no sources under {}", crates.display());
    let allowed: BTreeSet<&str> = ALLOWED.iter().copied().collect();
    let mut offenders = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("source reads");
        for name in names_in(&text) {
            if !allowed.contains(name.as_str()) {
                offenders.push(format!("{name} in {}", file.display()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "environment variables outside the allowlist (a variable may not pick a kernel, chunk size or placement — measure it, derive it, or fix it as a constant):\n{}",
        offenders.join("\n")
    );
}
