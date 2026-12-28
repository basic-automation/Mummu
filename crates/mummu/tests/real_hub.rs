//! Real-network Hub download proof: fetch a small model from `HuggingFace`,
//! resume it, verify it. Ignored by default (network + ~90 MB); run with
//!
//! ```text
//! cargo test -p mummu --release --test real_hub -- --ignored --nocapture
//! ```

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]


use mummu::hub;

/// Small enough to download in seconds, real enough to prove the pipeline.
const REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";

/// A small repo to download, never to run: the catalog's own are gigabytes.
fn small_spec() -> mummu::registry::ModelSpec {
    mummu::registry::ModelSpec {
        name: "all-minilm-l6-v2".into(),
        repo: REPO.into(),
        revision: "main".into(),
        architecture: mummu::registry::Architecture::Embedder,
        format: mummu::registry::WeightFormat::Safetensors,
        files: Vec::new(),
        disk_bytes_estimate: 0,
        file: None,
    }
}

#[test]
#[ignore = "needs network"]
fn hub_resume_completes_a_partial_download_byte_identical() {
    let dest = mummu::persist::models_dir();
    let dir = dest.join("resume-proof");
    let url = hub::hub_file_url(REPO, "main", "tokenizer.json");
    let full = dir.join("tokenizer.json");

    // Reference download (or cache hit from a prior run).
    hub::fetch_file(&url, &full, |_| {}).expect("reference fetch");
    let reference = std::fs::read(&full).expect("reference bytes");
    assert!(reference.len() > 200_000, "file too small to prove resume");

    // Simulate a killed download: keep only the first half as `.part`.
    std::fs::remove_file(&full).expect("drop completed file");
    let half = reference.len() / 2;
    std::fs::write(dir.join("tokenizer.json.part"), &reference[..half]).expect("seed part");

    let mut first_event_received = None;
    hub::fetch_file(&url, &full, |p| {
        first_event_received.get_or_insert(p.received_bytes);
    })
    .expect("resumed fetch");

    let resumed = std::fs::read(&full).expect("resumed bytes");
    assert_eq!(
        resumed, reference,
        "resumed download must be byte-identical to a full one"
    );
    // The first progress event must already include the resumed prefix —
    // proof the transfer continued rather than restarted.
    let first = first_event_received.expect("progress fired");
    assert!(
        first > half as u64,
        "first event at {first} bytes should sit past the {half}-byte seed"
    );
    eprintln!(
        "[real_hub] resume: seeded {half} bytes, first event at {first}, final {} bytes identical",
        resumed.len()
    );
}

#[test]
#[ignore = "needs network"]
fn hub_sha256_verification_catches_and_heals_a_corrupt_cache() {
    let dest = mummu::persist::models_dir();
    let dir = dest.join("verify-proof");
    let url = hub::hub_file_url(REPO, "main", "model.safetensors");
    let weights = dir.join("model.safetensors");
    let verify = hub::FetchOptions {
        verify_cached: true,
    };

    // Fresh (or cached) download; the stream itself hash-verifies against the
    // Hub's X-Linked-ETag, so success here is already an integrity proof.
    hub::fetch_file(&url, &weights, |_| {}).expect("verified fetch");
    let healthy_len = weights.metadata().expect("weights exist").len();

    // A clean cache re-verifies without being touched.
    let modified_before = weights.metadata().unwrap().modified().unwrap();
    hub::fetch_file_with(&url, &weights, verify, |_| {}).expect("clean cache re-verifies");
    assert_eq!(
        weights.metadata().unwrap().modified().unwrap(),
        modified_before,
        "a matching cached file must not be rewritten"
    );

    // Corrupt one byte mid-file (length unchanged — only the hash can see it),
    // then watch verify_cached self-heal by re-downloading.
    let mut bytes = std::fs::read(&weights).expect("read weights");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&weights, &bytes).expect("plant corruption");
    let mut streamed = 0u64;
    hub::fetch_file_with(&url, &weights, verify, |p| streamed = p.received_bytes)
        .expect("corrupt cache heals");
    assert_eq!(
        weights.metadata().unwrap().len(),
        healthy_len,
        "healed file has the healthy length"
    );
    assert_eq!(
        streamed, healthy_len,
        "healing must have re-streamed the whole file"
    );
    eprintln!(
        "[real_hub] sha256 gate: clean cache untouched; flipped byte at {mid} was caught and healed ({streamed} bytes re-streamed)"
    );

    // Resumed LFS download: the .part prefix must fold into the stream hash
    // (a 206 + hash_part_prefix pass over a real X-Linked-ETag file).
    let healthy = std::fs::read(&weights).expect("healthy bytes");
    std::fs::remove_file(&weights).expect("drop completed file");
    let half = healthy.len() / 2;
    std::fs::write(dir.join("model.safetensors.part"), &healthy[..half]).expect("seed part");
    hub::fetch_file(&url, &weights, |_| {}).expect("resumed fetch hash-verifies");
    assert_eq!(
        weights.metadata().unwrap().len(),
        healthy_len,
        "resumed file has the healthy length"
    );
    eprintln!("[real_hub] sha256 gate: resume from {half} bytes re-verified the whole file");
}

/// Registry → single-file GGUF install: the catalog's `Q4_K_M` spec
/// downloads through `fetch` (one ~4 GB file, resumable/cache-first like
/// every hub fetch), lands where `gguf_path` says, parses as a valid GGUF of
/// the right architecture, and its metadata builds the tokenizer — the whole
/// app-facing "install a GGUF model" path in one proof.
#[test]
#[ignore = "needs network"]
fn hub_gguf_spec_downloads_and_parses() {
    use mummu::registry::WeightFormat;
    let dest = mummu::persist::models_dir();
    let spec = mummu::registry::catalog()
        .into_iter()
        .find(|s| matches!(s.format, WeightFormat::Gguf { .. }))
        .expect("the catalog has a GGUF entry");

    let mut events = 0u64;
    let dir = spec.fetch(&dest, |_| events += 1).expect("gguf fetch");
    let path = spec.gguf_path(&dest).expect("gguf specs have a file path");
    assert!(path.starts_with(&dir), "file lives in the spec's dir");
    assert!(path.is_file(), "downloaded file exists at {path:?}");

    let f = mummu::gguf::GgufFile::open(&path).expect("valid GGUF");
    assert_eq!(f.architecture(), Some("olmoe"));
    assert!(!f.tensors.is_empty());
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer from metadata");
    assert!(tok.token_to_id("<|endoftext|>").is_some());
    eprintln!(
        "[real_hub/gguf] {} → {} tensors, tokenizer ok ({events} progress events)",
        spec.name,
        f.tensors.len()
    );
}

/// The install path must feed the import-validation gates.
///
/// `validate_checkpoint_dir` fails OPEN: with no sibling `tokenizer_config.json`
/// it returns `Ok(None)` and the EOS-agreement + added-token-id checks quietly
/// do not run. So a checkpoint installed through Mummu's own registry has to
/// ARRIVE with that file, or every one of those gates is decorative for exactly
/// the models Mummu installed itself. This fetches a small repo's spec into a
/// **clean** dir (no hand-populated fixtures) and asserts the gate found
/// something to check.
#[test]
#[ignore = "needs network"]
fn a_registry_install_arrives_with_the_files_the_import_gates_read() {
    let dest = mummu::persist::models_dir();
    // A dir of our own, so nothing here can be satisfied by a fixture someone
    // populated by hand — the whole point of the check.
    let clean = dest.join("gate-feed-probe");
    if clean.exists() {
        std::fs::remove_dir_all(&clean).expect("clear the probe dir");
    }
    let dir = small_spec().fetch(&clean, |_| {}).expect("hub fetch");

    assert!(
        dir.join("tokenizer_config.json").is_file(),
        "the install must fetch tokenizer_config.json, or the import gates no-op"
    );

    // And the gate itself must now have something to validate. MiniLM declares
    // no eos in config.json, so pass an empty set and assert only that the
    // config was FOUND — `Ok(None)` here is the silent-no-op this test exists
    // to forbid.
    let cfg = mummu::tokenizer::validate_checkpoint_dir(&dir, &[], None)
        .expect("tokenizer_config.json parses and agrees with tokenizer.json");
    assert!(
        cfg.is_some(),
        "validate_checkpoint_dir returned Ok(None) — the gate silently no-opped"
    );

    std::fs::remove_dir_all(&clean).ok();
}
