//! What a running model does when cores are taken from it for a few seconds,
//! and what its steps take before, during and after. Plain steps (one row),
//! then those that verify a draft (three rows). Linux.
//!
//! `core-taken <gguf> [one|best|half|squeezed]`: a busy loop on the second
//! core of the ranking, on the fastest one, on every second one, or none and
//! all threads moved to the two last cores, as Android does to an app it
//! thinks little of. Medians per 200 ms, ms a step; `MUMMU_AUTO=trace` also
//! says when the steps move to other threads.

use mummu::models::CausalLm;
use mummu::spec::SpecCache;
use std::time::{Duration, Instant};

/// Cores taken; given back with this value.
enum Taken {
    Loops(Vec<std::process::Child>),
    /// All threads of this process moved, and where each may run otherwise.
    Moved(Vec<(String, String)>),
}

fn allow(tid: &str, cpus: &str) {
    let ok = std::process::Command::new("taskset").args(["-pc", cpus, tid]).stdout(std::process::Stdio::null()).status();
    assert!(ok.is_ok_and(|s| s.success()), "taskset {tid}");
}

impl Taken {
    fn new(how: &str, ranked: &[usize]) -> Self {
        let cores: Vec<usize> = match how {
            "one" => vec![ranked[1]],
            "best" => vec![ranked[0]],
            "half" => ranked.iter().copied().step_by(2).collect(),
            "squeezed" => {
                let to = ranked[ranked.len() - 2..].iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
                let threads = std::fs::read_dir("/proc/self/task").expect("tasks").map(|t| t.expect("task").file_name().into_string().expect("a number"));
                let moved: Vec<(String, String)> = threads
                    .filter_map(|tid| {
                        let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).ok()?;
                        let was = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?.trim().to_string();
                        Some((tid, was))
                    })
                    .collect();
                moved.iter().for_each(|(tid, _)| allow(tid, &to));
                return Self::Moved(moved);
            }
            other => panic!("{other}: one, best, half or squeezed"),
        };
        Self::Loops(
            cores
                .iter()
                .map(|c| std::process::Command::new("taskset").args(["-c", &c.to_string(), "sh", "-c", "while :; do :; done"]).spawn().expect("taskset"))
                .collect(),
        )
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        match self {
            Self::Loops(loops) => {
                for l in loops {
                    let _ = l.kill();
                    let _ = l.wait();
                }
            }
            Self::Moved(threads) => threads.iter().for_each(|(tid, was)| allow(tid, was)),
        }
    }
}

fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).expect("a gguf"));
    let dev = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let mut g = ob.graph;
    let sample = ob.tokenizer.expect("tokenizer").encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample.clone(), &dev).expect("tune");
    let threads = |p: &std::sync::RwLock<Option<std::sync::Arc<rayon::ThreadPool>>>| p.read().unwrap().as_ref().map(|p| p.current_num_threads());
    println!("plain {:?} team {}, drafted {:?} team {}", threads(g.threads()), g.host().team(), threads(g.draft_threads()), g.host().draft_team());
    let prompt: Vec<u32> = sample.iter().copied().cycle().take(160).collect();
    let mut base = g.new_cache();
    let _ = g.forward(&prompt, 0, &mut base, &dev).into_data();
    let how = std::env::args().nth(2).unwrap_or_else(|| "one".into());
    let ranked = mummu::backend::cpus_ranked();
    for rows in [1usize, 3] {
        let start = Instant::now();
        let mut taken = None;
        let mut steps: Vec<(f64, f64)> = Vec::new();
        while start.elapsed() < Duration::from_secs(16) {
            let mut cache = base.snapshot();
            for k in 0..32 {
                let at = start.elapsed().as_secs_f64();
                match (at, &taken) {
                    (4.0..10.0, None) => taken = Some(Taken::new(&how, &ranked)),
                    (10.0.., Some(_)) => taken = None,
                    _ => {}
                }
                let t = Instant::now();
                let ids = &prompt[k..k + rows];
                let past = prompt.len() + k * rows;
                let _ = if rows == 1 { g.forward(ids, past, &mut cache, &dev) } else { g.forward_rows(ids, past, &mut cache, &dev) }.into_data();
                steps.push((at, t.elapsed().as_secs_f64() * 1e3));
            }
        }
        println!("{rows} row(s), cores taken ({how}) from 4 s to 10 s");
        for slot in 0..80 {
            let from = f64::from(slot) * 0.2;
            let mut v: Vec<f64> = steps.iter().filter(|(at, _)| (from..from + 0.2).contains(at)).map(|s| s.1).collect();
            v.sort_by(f64::total_cmp);
            if let Some(m) = v.get(v.len() / 2) {
                print!("{from:.1}s:{m:.0} ");
            }
        }
        println!();
    }
}
