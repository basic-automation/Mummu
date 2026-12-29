//! Group a search model's neurons into experts along spline paths, with
//! gradients from ranking questions: `convert-rank-split <checkpoint dir>
//! <out group.bin> [cpu|cuda]`. The model is a BERT-class sentence embedder
//! (MiniLM), a Qwen3 decoder embedder or a Qwen3 reranker
//! ([`mummu::convert::rank::kind`]). Env: `QUESTIONS` (the questions file),
//! `ITEMS` (queries traced, one in four of them held out; default 256),
//! `DISTRACTORS` (other questions' statements a query, default 20), `AT`
//! (tokens a text, default 64), `LEARN`, `ANGLES`, `EXPERTS` with `CORE`.
//! Writes the group of every neuron as i32 (`[layers, inter]`, -1 always on)
//! and `<out>.json` with the plan. `TRACE_ONLY=1`: trace and save
//! `<out>.traced` only; a later run picks the saved trace up and groups.
use mummu::convert::{Plan, rank, split_traced};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(3).is_some_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let env = |k: &str| std::env::var(k).ok().map(|v| v.parse::<usize>().unwrap());
    let questions = std::env::var("QUESTIONS").unwrap_or_else(|_| "/home/physics515/Projects/mummu-scratch-keep/scratch/rank/questions.json".into());
    let t0 = std::time::Instant::now();
    // TRACE_ONLY=1: trace, save `<out>.traced`, stop (the grouping then runs
    // in a process of its own, with the card's memory to itself). A saved
    // trace is picked up instead of tracing again.
    let saved = std::path::PathBuf::from(format!("{}.traced", a[2]));
    let (t, act, kind, n, plan) = if saved.is_file() && std::env::var("TRACE_ONLY").is_err() {
        let t = mummu::convert::trace::Traced::load(&saved).unwrap();
        eprintln!("loaded the trace {} ({} neurons, {} tokens fitted) in {:.0}s", saved.display(), t.total(), t.fit_tokens, t0.elapsed().as_secs_f32());
        let kind = std::fs::read_to_string(format!("{}.kind", a[2])).unwrap();
        let n = env("ITEMS").unwrap_or(256);
        let mut plan = Plan { at: env("AT").unwrap_or(64), angles: std::env::var("ANGLES").map_or(1.0, |v| v.parse().unwrap()), learn: env("LEARN").unwrap_or(300), ..Plan::for_width(t.inter) };
        if let (Some(e), Some(c)) = (env("EXPERTS"), env("CORE")) {
            (plan.experts, plan.core) = (e, c);
        }
        use mummu::convert::teacher::Act;
        let name = std::fs::read_to_string(format!("{}.act", a[2])).unwrap();
        let act = [Act::GeluTanh, Act::Silu, Act::Gelu, Act::Linear, Act::Tanh].into_iter().find(|a| a.name() == name).expect("a saved activation");
        (t, act, kind, n, plan)
    } else {
        let r = rank::Ranker::open(std::path::Path::new(&a[1]), &dev).unwrap();
        eprintln!("{:?} opened in {:.0}s", r.kind, t0.elapsed().as_secs_f32());
        let items = rank::items(std::path::Path::new(&questions), env("DISTRACTORS").unwrap_or(20), 11).unwrap();
        let n = env("ITEMS").unwrap_or(256).min(items.len());
        let mut plan = Plan { at: env("AT").unwrap_or(64), angles: std::env::var("ANGLES").map_or(1.0, |v| v.parse().unwrap()), learn: env("LEARN").unwrap_or(300), ..Plan::for_width(r.inter()) };
        if let (Some(e), Some(c)) = (env("EXPERTS"), env("CORE")) {
            (plan.experts, plan.core) = (e, c);
        }
        eprintln!("{} questions; tracing {n} ({} held out); {} experts, {} always on", items.len(), items[..n].iter().filter(|i| i.held).count(), plan.experts, plan.core);
        let t = r.trace(&items[..n], plan.at, plan.seed + 1);
        // The model is not needed any more: its room on the card goes to the curves.
        let (act, kind) = (r.act(), format!("{:?}", r.kind));
        drop(r);
        if std::env::var("TRACE_ONLY").is_ok() {
            t.save(&saved).unwrap();
            std::fs::write(format!("{}.kind", a[2]), &kind).unwrap();
            std::fs::write(format!("{}.act", a[2]), act.name()).unwrap();
            eprintln!("saved the trace to {} in {:.0}s", saved.display(), t0.elapsed().as_secs_f32());
            return;
        }
        (t, act, kind, n, plan)
    };
    let g = split_traced(t, act, &plan, &dev);
    let bytes: Vec<u8> = g.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
    let json = serde_json::json!({"model": a[1], "kind": kind, "experts": plan.experts, "core": plan.core, "items": n, "at": plan.at, "learn": plan.learn, "angles": plan.angles, "questions": questions});
    std::fs::write(format!("{}.json", a[2]), serde_json::to_vec_pretty(&json).unwrap()).unwrap();
    for (l, row) in g.iter().enumerate() {
        let mut w = vec![0usize; plan.experts];
        row.iter().filter(|&&e| e >= 0).for_each(|&e| w[e as usize] += 1);
        eprintln!("layer {l}: always on {}, experts {:?}", row.iter().filter(|&&e| e < 0).count(), w);
    }
    eprintln!("{:.0}s", t0.elapsed().as_secs_f32());
}
