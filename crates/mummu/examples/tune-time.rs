//! First-time auto-tune wall time, on a fresh cache directory.
//!
//! ```text
//! MUMMU_CACHE_DIR=<empty dir> tune-time kokoro <kokoro experts .gguf or its dir>
//! (the dense `kokoro-v1_0.pth` is refused; its shipped tunes do not match)
//! MUMMU_CACHE_DIR=<empty dir> tune-time lm <model.gguf>
//! ```
//!
//! Runs at normal priority on the caller's threads (the background tune of
//! [`mummu::init`] runs the same code on slow cores). Prints the seconds and
//! every persisted pick, so two runs can be compared for identical choices.

use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let (kind, path) = (a.get(1).ok_or("kind")?.as_str(), std::path::PathBuf::from(a.get(2).ok_or("path")?));
    let device = mummu::backend::cpu_device();
    let t = Instant::now();
    match kind {
        "kokoro" => {
            mummu::init::tuning_first(|| mummu::models::kokoro::Kokoro::load(&path, &device)).map_err(|e| e.to_string())?;
        }
        "lm" => {
            let mut ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default())?;
            let tok = ob.tokenizer.ok_or("no tokenizer")?;
            let prompt = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).map_err(|e| e.to_string())?.get_ids().to_vec();
            mummu::auto::tune_graph(&mut ob.graph, &mummu::auto::file_id(&path), prompt, &device)?;
        }
        _ => return Err("kind: kokoro | lm".into()),
    }
    println!("tune wall {:.1} s", t.elapsed().as_secs_f64());
    let dir = mummu::persist::dir();
    let mut keys: Vec<_> = std::fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten().collect();
    keys.sort_by_key(std::fs::DirEntry::file_name);
    for e in keys {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with("knob") || name.starts_with("threads") {
            let v = std::fs::read_to_string(e.path()).unwrap_or_default();
            // Picks only: the prepared state is large and not a decision.
            let picks = serde_json::from_str::<serde_json::Value>(&v).ok().and_then(|j| j.get("picks").cloned());
            println!("{name}: {}", picks.map_or(v.trim().to_string(), |p| p.to_string()));
        }
    }
    Ok(())
}
