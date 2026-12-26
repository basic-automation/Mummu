//! What a running model does when another program takes one of its cores: a
//! busy loop pinned to a core its steps run on, for a few seconds, and the
//! steps' times before, during and after it. Plain steps (one row), then
//! those that verify a draft (three rows). Linux.
//!
//! `core-taken <gguf>`: medians per 200 ms, ms a step. `MUMMU_AUTO=trace`
//! also says when the steps move to other threads.

use mummu::models::CausalLm;
use mummu::spec::SpecCache;
use std::time::{Duration, Instant};

/// The busy loop; gone with this value.
struct Taken(std::process::Child);

impl Taken {
    fn core(cpu: usize) -> Self {
        Self(std::process::Command::new("taskset").args(["-c", &cpu.to_string(), "sh", "-c", "while :; do :; done"]).spawn().expect("taskset"))
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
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
    println!("plain {:?} team {}, drafted {:?} team {}", threads(&g.pool), g.host.team(), threads(&g.draft_pool), g.host.draft_team());
    let prompt: Vec<u32> = sample.iter().copied().cycle().take(160).collect();
    let mut base = g.new_cache();
    let _ = g.forward(&prompt, 0, &mut base, &dev).into_data();
    let core = mummu::backend::cpus_ranked()[1];
    for rows in [1usize, 3] {
        let start = Instant::now();
        let mut taken = None;
        let mut steps: Vec<(f64, f64)> = Vec::new();
        while start.elapsed() < Duration::from_secs(16) {
            let mut cache = base.snapshot();
            for k in 0..32 {
                let at = start.elapsed().as_secs_f64();
                match (at, &taken) {
                    (4.0..10.0, None) => taken = Some(Taken::core(core)),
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
        println!("{rows} row(s), core {core} taken from 4 s to 10 s");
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
