//! Train a split model against the whole one:
//! `convert-train <gguf> <group.bin> <text.npy> <qa.npy> <out dir> <steps> [k] [block]`, on CUDA.
//!
//! Picks up where `<out>/going/` left off. `MINUTES` stops early and keeps the
//! run in `going/` (card turns are short). With `QUESTIONS=<questions.json>`
//! the run asks the `MMLU-stop` set every `JUDGE_EVERY` steps (default 500)
//! and keeps the best in `<out>/best/`. The finished run goes to `<out>/final/`.
use std::path::Path;

use mummu::convert::{judge, teacher::Teacher, train, util};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let began = std::time::Instant::now();
    let minutes: f32 = std::env::var("MINUTES").ok().map_or(f32::INFINITY, |v| v.parse().unwrap());
    let dev = if std::env::var("DEVICE").is_ok_and(|d| d == "cpu") { mummu::backend::cpu_device() } else { mummu::backend::cuda_device() };
    let f = mummu::gguf::GgufFile::open(Path::new(&a[1])).unwrap();
    let m = Teacher::open(&f, &dev).unwrap();
    let ad = m.on_autodiff();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
    let steps: usize = a[6].parse().unwrap();
    let k: usize = a.get(7).map_or(4, |v| v.parse().unwrap());
    let block: usize = a.get(8).map_or(m.layers(), |v| v.parse().unwrap());
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let seq: usize = std::env::var("SEQ").ok().map_or(512, |v| v.parse().unwrap());
    let text = util::passages(&util::read_npy_i32(Path::new(&a[3])).unwrap(), seq, 770, m.bos, &mut util::Rng::new(21));
    let qa = util::passages(&util::read_npy_i32(Path::new(&a[4])).unwrap(), seq, 770, m.bos, &mut util::Rng::new(22));
    let data: Vec<Vec<i32>> = text.into_iter().zip(qa).flat_map(|(x, y)| [x, y]).collect();
    let out = Path::new(&a[5]);
    std::fs::create_dir_all(out).unwrap();
    let going = out.join("going");
    let mut moe = train::Moe::new(&m, &group, experts, k, block);
    let mut adam = if going.join("adam.txt").exists() {
        moe.load(&going).unwrap();
        let adam = train::Adam::load(&going, &moe).unwrap();
        eprintln!("picked up at step {}", adam.step);
        adam
    } else if let Ok(from) = std::env::var("START_FROM") {
        // A finished stage (its final/ or best/) with a fresh Adam: staged runs, e.g. fewer experts on each time.
        moe.load(Path::new(&from)).unwrap();
        if let Ok(t) = std::env::var("TRAINED_K") { moe.rescale_from(t.parse().unwrap()); }
        eprintln!("started from {from}");
        train::Adam::new(&moe)
    } else {
        train::fit_router(&m, &mut moe, &data[..32]);
        eprintln!("router fitted in {:.0}s", began.elapsed().as_secs_f32());
        train::Adam::new(&moe)
    };
    if std::env::var("INIT_ONLY").is_ok() {
        // Nothing trained: the split with its fitted router, kept as the run's end.
        moe.save(&out.join("final")).unwrap();
        std::fs::write(out.join("done.txt"), "0\n").unwrap();
        eprintln!("kept the split as it is in {}", out.join("final").display());
        return;
    }
    let questions = std::env::var("QUESTIONS").ok().map(|p| (judge::read_sets(Path::new(&p)).unwrap(), judge::Asker::new(&f).unwrap()));
    let every: usize = std::env::var("JUDGE_EVERY").ok().map_or(500, |v| v.parse().unwrap());
    let best_at = out.join("best.txt");
    let env_f = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let d = train::Schedule::default();
    let s = train::Schedule { steps, rate: env_f("RATE", d.rate), router_rate: env_f("ROUTER_RATE", d.router_rate), balance: env_f("BALANCE", d.balance), ..d };
    let judged = |moe: &train::Moe, step: usize| {
        let Some((sets, asker)) = &questions else { return };
        let got = judge::answers(asker, sets, Some("MMLU-stop"), |ids| train::next_logprobs(&m, moe, ids)).unwrap();
        let right = judge::right(sets, &got, "MMLU-stop");
        let best: usize = std::fs::read_to_string(&best_at).ok().and_then(|s| s.split_whitespace().nth(1)?.parse().ok()).unwrap_or(0);
        eprintln!("step {step}: MMLU-stop {right}/600 (best so far {best})");
        let mut log = std::fs::read_to_string(out.join("judged.txt")).unwrap_or_default();
        log.push_str(&format!("{step} {right}\n"));
        std::fs::write(out.join("judged.txt"), log).unwrap();
        if right > best || !best_at.exists() {
            moe.save(&out.join("best")).unwrap();
            std::fs::write(&best_at, format!("{step} {right}")).unwrap();
        }
    };
    if adam.step == 0 {
        judged(&moe, 0);
    }
    while adam.step < steps {
        if began.elapsed().as_secs_f32() > minutes * 60.0 {
            moe.save(&going).unwrap();
            adam.save(&going).unwrap();
            eprintln!("kept at step {} to go on", adam.step);
            return;
        }
        let at = (2 * adam.step) % data.len();
        let r = train::step(&m, &ad, &mut moe, &mut adam, &data[at..at + 2], &s);
        let i = adam.step;
        if i % 25 == 0 || i == 1 {
            eprintln!("step {i}: KL {:.4}, shape {:.4}, least-used path {:.3}, {:.0}s", r.kl, r.shape, r.least_used, began.elapsed().as_secs_f32());
        }
        if i % every == 0 {
            judged(&moe, i);
        }
    }
    moe.save(&out.join("final")).unwrap();
    let _ = std::fs::remove_dir_all(&going);
    std::fs::write(out.join("done.txt"), format!("{steps} steps\n")).unwrap();
    eprintln!("done: {}", out.join("final").display());
}
