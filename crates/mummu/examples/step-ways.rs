//! What a decode step takes, by how wide it is and how its work is shared
//! out: plain steps (one row) and those that verify a draft (a few rows), on
//! pools of several sizes, as rayon calls or as one team, each in turn.
//!
//! `step-ways <gguf> [rounds]`: medians and best, ms a step.

use mummu::models::CausalLm;
use mummu::spec::SpecCache;
use std::sync::Arc;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let rounds: usize = a.get(2).map_or(15, |n| n.parse().expect("rounds"));
    let dev = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let mut g = ob.graph;
    let sample = ob.tokenizer.expect("tokenizer").encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let id = mummu::auto::file_id(&path);
    mummu::auto::tune_graph(&mut g, &id, sample.clone(), &dev).expect("tune");
    let picked = g.threads().read().unwrap().as_ref().map(|p| p.current_num_threads());
    println!("weights {id}: picked {picked:?} threads, team {}", g.host().team());
    g.host().set_ways(None);
    let ranked = mummu::backend::cpus_ranked();
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let mut arms = Vec::new();
    for n in [2usize, 4, 6, 8, 16].into_iter().filter(|n| *n <= all) {
        for (team, demoted) in [(false, false), (true, false), (false, true)] {
            let pool = mummu::backend::pinned_pool_with(ranked[..n].to_vec(), n, demoted).expect("pool");
            arms.push((n, team, demoted, Arc::new(pool)));
        }
    }
    const ROWS: [usize; 5] = [1, 2, 3, 5, 9];
    let prompt: Vec<u32> = sample.iter().copied().cycle().take(160).collect();
    let mut base = g.new_cache();
    let _ = g.forward(&prompt, 0, &mut base, &dev).into_data();
    let mut times = vec![vec![Vec::new(); ROWS.len()]; arms.len()];
    for round in 0..rounds {
        for i in 0..arms.len() {
            let i = if round % 2 == 0 { i } else { arms.len() - 1 - i };
            let (_, team, _, pool) = &arms[i];
            *g.threads().write().unwrap() = Some(Arc::clone(pool));
            g.host().set_team(*team);
            g.host().set_draft_team(*team);
            for (r, &rows) in ROWS.iter().enumerate() {
                let mut cache = base.snapshot();
                for k in 0..4 {
                    let at = prompt.len() + k * rows;
                    let t = std::time::Instant::now();
                    if rows == 1 {
                        let _ = g.forward(&prompt[k..=k], at, &mut cache, &dev).into_data();
                    } else {
                        let _ = g.forward_rows(&prompt[k..k + rows], at, &mut cache, &dev).into_data();
                    }
                    if k > 0 {
                        times[i][r].push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
        }
    }
    println!("{:<16}{}", "threads", ROWS.map(|r| format!("{r:>7} row(s) ")).concat());
    for ((n, team, demoted, _), t) in arms.iter().zip(&mut times) {
        let what = format!("{n}{}{}", if *team { " team" } else { "" }, if *demoted { " idle" } else { "" });
        let cells = t.iter_mut().map(|v| {
            v.sort_by(f64::total_cmp);
            format!("{:>6.2} ({:>5.2}) ", v[v.len() / 2], v[0])
        });
        println!("{what:<16}{}", cells.collect::<String>());
    }
}
