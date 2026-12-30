//! Large-GGUF probe through the one onboarding path (bench/COMPETE-35B.md):
//! load any GGUF (a split set by its first shard), answer a chat prompt
//! greedily (does it generate correctly?), then time load, prefill (TTFT =
//! prefill plus one decode step) at 128/512/4096 tokens, for the first
//! prompt, new ones after it and one of those again, and decode steps (median of 5 passes, and the first pass alone).
//!
//! `q4exp-bench <gguf> [cpu|gpu|cuda] [decode steps] [tuned] [prof] [talk] [ppl=<text>[:chunks[@first]]]`
//! -> the answer on stderr, `Q4EXP_JSON {...}` on stdout. Timed runs use
//! synthetic token ids (vocab-safe, repeating 1000..21000 pattern); `talk`
//! stops after the chat answers. `ppl=` does only this: after the first of
//! them, so that the placement has settled, and from chunk `first` on (a long
//! text in several runs; `PPL_SUM` lines add up), the text's perplexity a decode step a
//! token, by the ordinary step, by the recorded one and by the recorded one
//! with every product in launches of its own (`framed_gpu::without`), as
//! `llama-perplexity -c 512` counts it (512-token chunks, the second half of
//! each scored). `resume=<text>[:chunks]`: how far a prompt's last logits move
//! when it goes on from a kept state, against reading it whole again; first
//! what the card holds for a 4096-token prompt's state beside its own size.

use std::time::Instant;

use mummu::models::CausalLm;

fn status_mib(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |k| k / 1024.0)
}

/// This process's page faults so far, and how many of them read the disk.
fn page_faults() -> (u64, u64) {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let field = |i: usize| stat.rsplit(')').next().and_then(|s| s.split_whitespace().nth(i)).and_then(|v| v.parse().ok()).unwrap_or(0);
    (field(7), field(9))
}

/// `-ln p(id)` under a row of logits.
fn nll(row: burn::tensor::Tensor<2>, id: u32) -> f64 {
    let v = row.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
    let peak = v.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = v.iter().map(|x| f64::from(x - peak).exp()).sum();
    sum.ln() - f64::from(v[id as usize] - peak)
}

/// See the module docs. The steps start each chunk from one prefill.
fn perplexity(g: &mummu::onboard::Graph, tok: &tokenizers::Tokenizer, text: &str, (chunks, first): (usize, usize), dev: &burn::tensor::Device) {
    use burn::tensor::{Int, Tensor, TensorData};
    use mummu::capture::StaticDecode;
    const CTX: usize = 512;
    let ids = tok.encode(text, true).unwrap().get_ids().to_vec();
    let bos = tok.encode("", true).ok().and_then(|e| e.get_ids().first().copied());
    let int = mummu::backend::int_dtype(dev);
    let (mut sums, mut n, mut took) = ([0f64; 3], 0usize, [0f64; 3]);
    // A state each: a recording belongs to its state, and one made in one arm
    // would be replayed in the other.
    let mut states = [g.static_state(1, CTX, dev), g.static_state(1, CTX, dev)];
    let mut framed = [0u64; 2];
    for (c, chunk) in ids.chunks_exact(CTX).enumerate().skip(first).take(chunks) {
        let mut t = chunk.to_vec();
        if let Some(b) = bos {
            t[0] = b;
        }
        let half = CTX / 2;
        let mut cache = g.new_cache();
        let head = nll(g.forward(&t[..=half], 0, &mut cache, dev), t[half + 1]);
        let mut of = [head; 3];
        // The ordinary step writes the cache the others start from: last.
        for arm in [2, 1, 0] {
            if arm > 0 {
                g.seed_static(&mut states[arm - 1], 0, &cache);
            }
            let before = mummu::nn::framed_gpu::launched();
            let at = Instant::now();
            for i in half + 1..CTX - 1 {
                of[arm] += if arm > 0 {
                    let one = Tensor::<2, Int>::from_data(TensorData::new(vec![i32::try_from(t[i]).unwrap()], [1, 1]), (dev, int));
                    let pos = Tensor::<1, Int>::from_data(TensorData::new(vec![i32::try_from(i).unwrap()], [1]), (dev, int));
                    let st = &mut states[arm - 1];
                    let mut step = || g.forward_static(&one, &pos, &[(t[i], i)], st, CTX);
                    nll(if arm == 2 { mummu::nn::framed_gpu::without(step) } else { step() }, t[i + 1])
                } else {
                    nll(g.forward(&t[i..=i], i, &mut cache, dev), t[i + 1])
                };
            }
            took[arm] += at.elapsed().as_secs_f64();
            if arm > 0 {
                framed[arm - 1] += mummu::nn::framed_gpu::launched() - before;
            }
        }
        n += CTX - 1 - half;
        (0..3).for_each(|i| sums[i] += of[i]);
        let ppl = sums.map(|s| (s / n as f64).exp());
        let speed = took.map(|s| n as f64 / s);
        println!("PPL chunk {}: ordinary {:.4} ({:.1} tok/s), recorded {:.4} ({:.1} tok/s), {:+.3}%, apart {:.4} ({:.1} tok/s), {:+.3}%", c + 1, ppl[0], speed[0], ppl[1], speed[1], 100.0 * (ppl[1] / ppl[0] - 1.0), ppl[2], speed[2], 100.0 * (ppl[2] / ppl[0] - 1.0));
        println!("PPL_SUM chunk {} scored {n} nll ordinary {:.6} recorded {:.6} apart {:.6}, framed kernels launched or recorded: {} in recorded, {} in apart, {} of experts so far", c + 1, sums[0], sums[1], sums[2], framed[0], framed[1], mummu::nn::framed_gpu::experts_launched());
        assert!(framed[0] > framed[1], "the arms do not differ in what they are to compare");
    }
}

/// A chat prompt of 499 tokens read whole several times (a prompt's experts
/// take turns at where they run) and in pieces: the KL of each from the first
/// reading, and what each says of the token the text goes on with.
fn resumes(g: &mummu::onboard::Graph, tok: &tokenizers::Tokenizer, text: &str, chunks: usize, dev: &burn::tensor::Device) {
    use mummu::spec::SpecCache as _;
    let encode = |s: &str| tok.encode(s, false).unwrap().get_ids().to_vec();
    let (open, body) = (encode("<|im_start|>user\nGo on with this text.\n"), encode(text));
    let of = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
    let log_p = |v: &[f32]| {
        let peak = v.iter().copied().fold(f32::MIN, f32::max);
        let sum = v.iter().map(|x| f64::from(x - peak).exp()).sum::<f64>().ln();
        v.iter().map(|x| f64::from(x - peak) - sum).collect::<Vec<_>>()
    };
    let used = || {
        dev.sync().expect("the card answers");
        mummu::backend::transient_in_use(dev)
    };
    // Twice: the first also makes what every later prompt finds made.
    for _ in 0..2 {
        let (before, mut cache) = (used(), g.new_cache());
        g.forward_advance(&body[..body.len().min(4096)], 0, &mut cache, dev);
        if let (Some(a), Some(b)) = (before, used()) {
            println!("RESUME held after {} tokens: {} bytes, the state is {}", body.len().min(4096), b.saturating_sub(a), cache.bytes());
        }
    }
    let len = 499;
    let cuts: [(&str, &[usize]); 9] = [("whole", &[]), ("whole", &[]), ("whole", &[]), ("whole", &[]), ("461", &[461]), ("461", &[461]), ("449,461", &[449, 461]), ("256", &[256]), ("498", &[498])];
    let mut sums = vec![0f64; cuts.len()];
    for (c, part) in body.chunks_exact(len + 1 - open.len()).take(chunks).enumerate() {
        let ids: Vec<u32> = open.iter().chain(part).copied().collect();
        let mut first: Option<Vec<f64>> = None;
        for (i, (name, cut)) in cuts.iter().enumerate() {
            let (mut cache, mut at, mut kept) = (g.new_cache(), 0, Vec::new());
            for &end in *cut {
                g.forward_advance(&ids[at..end], at, &mut cache, dev);
                at = end;
                kept.push(cache.snapshot());
                // As a kept state is gone on from: from a copy.
                cache = cache.snapshot();
            }
            let p = log_p(&of(g.forward(&ids[at..len], at, &mut cache, dev)));
            let was = first.get_or_insert_with(|| p.clone());
            let kl: f64 = was.iter().zip(&p).map(|(a, b)| a.exp() * (a - b)).sum();
            sums[i] += kl;
            let most = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
            println!("RESUME text {} {name}: KL {kl:.3e}, argmax {}, next token {:.4}", c + 1, if most(was) == most(&p) { "same" } else { "differs" }, -p[ids[len] as usize]);
        }
    }
    for ((name, _), s) in cuts.iter().zip(&sums) {
        println!("RESUME mean {name}: KL {:.3e}", s / chunks as f64);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let device = match a.get(2).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        "gpu" => mummu::backend::gpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        d => panic!("device {d}: cpu, gpu or cuda"),
    };
    let t0 = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("load");
    let load_s = t0.elapsed().as_secs_f64();
    let mut m = ob.graph;
    let tok = ob.tokenizer.expect("tokenizer");
    // Set up as a server sets it up: this machine's cached picks, and with
    // `tuned` what it would race while idle.
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let races = mummu::auto::tune_served(&mut m, &mummu::auto::file_id(&path), sample, &device, || ()).expect("tune");
    m.static_on().store(false, std::sync::atomic::Ordering::Relaxed);
    if let Some(knobs) = races.knobs.filter(|_| a.iter().any(|s| s == "tuned")) {
        let t = Instant::now();
        let picks = knobs.run(&mut m, || false).expect("tune");
        eprintln!("[q4exp-bench] kernel settings raced in {:.0} s: {picks:?}", t.elapsed().as_secs_f64());
    }
    // Rows of experts may be split between the card and the host, which a
    // plan does by itself only where that won a race.
    // `whole`, `fresh`: that arm, whichever won here.
    use mummu::nn::placement::{Arm, RACED};
    for (_, arm) in [("split", Arm::Mixed), ("whole", Arm::Whole), ("fresh", Arm::Fresh)].into_iter().filter(|(name, _)| a.iter().any(|s| s == name)) {
        mummu::onboard::place::set_arm(&mut m, RACED.iter().position(|a| *a == arm).expect("raced"));
        eprintln!("[q4exp-bench] placed {}", mummu::onboard::place::describe_placement(&m).unwrap_or_default());
    }
    eprintln!("[q4exp-bench] loaded in {load_s:.1} s, free VRAM {:?} MiB", mummu::vram::memory().map(|v| v.free >> 20));
    for q in ["What is the capital of France?", "What is the largest planet in our solar system?", "Which color do you get when you mix blue and yellow paint?"] {
        let text = format!("<|im_start|>user\n{q} Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        let answer = pollster::block_on(m.greedy_generate(&prompt, 24, &device)).expect("generate");
        eprintln!("[q4exp-bench] answer: {:?}", tok.decode(&answer, false).unwrap_or_default());
    }

    // Real text, a different request each time, the placement free to follow
    // the use between them (as the server lets it).
    let mut talk = Vec::new();
    for q in [
        // `prompts`, `ppl=`: only what those take, after one answer.
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Explain how a bicycle stays upright, for a curious teenager.",
        "Describe the main causes of the French Revolution.",
        "Write a Python function that merges two sorted lists, and explain it.",
        "What should I consider when planning a small vegetable garden?",
        "Summarize how photosynthesis works.",
    ] {
        let text = format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        // As the server decodes: ordinary, then with the static step (whole
        // or in parts), marginal over the first token.
        let mut texts = Vec::new();
        for on in [false, true] {
            m.static_on().store(on, std::sync::atomic::Ordering::Relaxed);
            let greedy = mummu::decode::SamplerOptions::greedy();
            let run = |n: usize| {
                let t = Instant::now();
                let more = |_| std::ops::ControlFlow::Continue(());
                let ids = pollster::block_on(mummu::capture::generate_auto(&m, &prompt, n, &greedy, &device, more, None)).expect("generate").ids;
                (ids, t.elapsed().as_secs_f64())
            };
            run(if on { 4 } else { 1 });
            let (_, first) = run(1);
            let (ids, all) = run(128);
            talk.push((ids.len() - 1) as f64 / (all - first));
            texts.push(ids);
            // Where the host's time goes, without waiting for the device at
            // every scope: beside the card's own busy time (nvidia-smi over
            // these seconds) it says how far the two overlap.
            if on && a.iter().any(|s| s == "prof") {
                let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
                mummu::prof::reset();
                mummu::prof::set_enabled(true);
                let from = clock();
                run(128);
                let to = clock();
                mummu::prof::set_enabled(false);
                eprintln!("[q4exp-bench] host scopes from {from:.2} to {to:.2} (self time, us):\n{}", mummu::prof::folded());
            }
        }
        m.static_on().store(false, std::sync::atomic::Ordering::Relaxed);
        let same = texts[0].iter().zip(&texts[1]).take_while(|(a, b)| a == b).count();
        eprintln!("[q4exp-bench] talk ordinary {:.1} static {:.1} tok/s, same first {same} of {}: {:?}", talk[talk.len() - 2], talk[talk.len() - 1], texts[0].len(), tok.decode(&texts[1], false).unwrap_or_default().chars().take(160).collect::<String>());
        let _ = mummu::onboard::place::after_request(&mut m);
        let prompts = a.iter().any(|s| s == "prompts" || s.starts_with("ppl="));
        eprintln!("[q4exp-bench] then {}", mummu::onboard::place::describe_placement(&m).unwrap_or_default());
        if prompts {
            break;
        }
    }

    if let Some(what) = a.iter().find_map(|s| s.strip_prefix("ppl=")) {
        let (file, chunks) = what.rsplit_once(':').map_or((what, (4, 0)), |(f, n)| {
            let (n, first) = n.split_once('@').unwrap_or((n, "0"));
            (f, (n.parse().expect("chunks"), first.parse().expect("first chunk")))
        });
        let text = std::fs::read_to_string(file).expect("the text");
        // The answers' own recorded step would take the room of this one's.
        m.forget_recorded();
        mummu::backend::return_memory(&device);
        perplexity(&m, &tok, &text, chunks, &device);
        return;
    }
    if let Some(what) = a.iter().find_map(|s| s.strip_prefix("resume=")) {
        let (file, chunks) = what.rsplit_once(':').map_or((what, 4), |(f, n)| (f, n.parse().expect("chunks")));
        resumes(&m, &tok, &std::fs::read_to_string(file).expect("the text"), chunks, &device);
        return;
    }
    if a.iter().any(|s| s == "talk") {
        return;
    }
    // Long prompts a layer at a time, which nothing turns on by itself.
    m.layers_on().store(a.iter().any(|s| s == "layers"), std::sync::atomic::Ordering::Relaxed);
    // Prompt `turn` of `n` tokens. Users send new ones: a repeated prompt asks
    // for the experts, pages and kernels the one before it just used.
    let ids_of = |n: usize, turn: usize| (0..n).map(|i| 1000 + ((i * (7919 + 2 * turn) + turn * 911) % 20000) as u32).collect::<Vec<u32>>();
    let ids = |n: usize| ids_of(n, 0);
    let mut ttft = std::collections::BTreeMap::new();
    // As many new ones as every way to read a prompt needs to be timed, for
    // the longest within a time.
    for (n, new) in [(128usize, 3usize), (512, 3), (4096, 7)] {
        let begun = Instant::now();
        let run = |turn: usize, what: &str| {
            let p = ids_of(n, turn);
            let (faults, reads) = page_faults();
            let mut c = m.new_cache();
            let t = Instant::now();
            let _ = m.forward(&p, 0, &mut c, &device).into_data();
            let _ = m.forward(&[p[0]], n, &mut c, &device).into_data();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (after, reads_after) = page_faults();
            eprintln!("[q4exp-bench] {n} tokens, {what}: {ms:.0} ms, {:?} MiB free, {} page faults, {} from disk", mummu::vram::memory().map(|v| v.free >> 20), after - faults, reads_after - reads);
            ms
        };
        let first = run(0, "first");
        let mut later = Vec::new();
        for turn in 1..=new {
            later.push(run(turn, "new"));
            if begun.elapsed().as_secs() > 150 {
                break;
            }
        }
        let again = run(later.len(), "again");
        // The last ones: earlier ones may have tried a slower way.
        let mut settled = later[later.len().saturating_sub(3)..].to_vec();
        settled.sort_by(f64::total_cmp);
        ttft.insert(n, (first, settled[settled.len() / 2], again, later));
    }
    if a.iter().any(|s| s == "prompts") {
        return;
    }
    // One pass: a fresh 16-token prompt, one step, then `steps` timed ones.
    // The first pass meets each sequence length for the first time, which on
    // an accelerator includes tuning kernels for it; the later ones do not.
    let p = ids(16);
    let pass = |m: &mummu::onboard::Graph| {
        let mut c = m.new_cache();
        let _ = m.forward(&p, 0, &mut c, &device).into_data();
        let _ = m.forward(&[p[1]], 16, &mut c, &device).into_data();
        let t = Instant::now();
        for i in 0..steps {
            let _ = m.forward(&[p[i % 16]], 17 + i, &mut c, &device).into_data();
        }
        steps as f64 / t.elapsed().as_secs_f64()
    };
    let first = pass(&m);
    let mut settled: Vec<f64> = (0..5).map(|_| pass(&m)).collect();
    settled.sort_by(f64::total_cmp);
    let (lo, tg, hi) = (settled[0], settled[2], settled[4]);
    // The same number of tokens greedily decoded by the server's driver, less
    // the first token's time: by the ordinary step and by the recorded one,
    // which a server runs a split model's single chat with. `tg` above stays
    // what it always was, the ordinary step alone. The first pass records.
    let served = |m: &mummu::onboard::Graph, recorded: bool| {
        m.static_on().store(recorded, std::sync::atomic::Ordering::Relaxed);
        let greedy = mummu::decode::SamplerOptions::greedy();
        let run = |n: usize| {
            let t = Instant::now();
            let more = |_| std::ops::ControlFlow::Continue(());
            let out = pollster::block_on(mummu::capture::generate_auto(m, &p, n, &greedy, &device, more, None)).expect("generate");
            (out.ids.len(), t.elapsed().as_secs_f64())
        };
        let (_, one) = run(1);
        let (n, all) = run(steps + 1);
        (n - 1) as f64 / (all - one)
    };
    let kinds = [false, true].map(|recorded| {
        let first = served(&m, recorded);
        let mut settled: Vec<f64> = (0..5).map(|_| served(&m, recorded)).collect();
        settled.sort_by(f64::total_cmp);
        eprintln!("[q4exp-bench] {} step: {:.2} tok/s ({:.2} to {:.2}), first pass {first:.2}", if recorded { "recorded" } else { "ordinary" }, settled[2], settled[0], settled[4]);
        [settled[2], settled[0], settled[4]]
    });
    let ([ordinary, ..], [recorded, rec_lo, rec_hi]) = (kinds[0], kinds[1]);
    // Two chats at once: a server steps them together, and a split model's
    // step is not recorded then. Tokens of both a second.
    let two = {
        m.static_on().store(true, std::sync::atomic::Ordering::Relaxed);
        let q: Vec<u32> = p.iter().rev().copied().collect();
        let run = |n: usize| {
            let t = Instant::now();
            let out = mummu::capture::generate_batch_greedy(&m, &[&p[..], &q[..]], n, &device, mummu::capture::StepMode::Captured).expect("two chats");
            (out.iter().map(Vec::len).sum::<usize>(), t.elapsed().as_secs_f64())
        };
        run(steps + 1);
        let mut s: Vec<f64> = (0..3)
            .map(|_| {
                let ((few, one), (n, all)) = (run(1), run(steps + 1));
                (n - few) as f64 / (all - one)
            })
            .collect();
        s.sort_by(f64::total_cmp);
        s[1]
    };
    if a.iter().any(|s| s == "prof") {
        // Not synced: a recorded step's parts overlap by design.
        mummu::prof::set_enabled(true);
        let slow = served(&m, recorded > ordinary);
        mummu::prof::set_enabled(false);
        eprintln!("[q4exp-bench] {steps} steps profiled at {slow:.2} tok/s (self time, us):\n{}", mummu::prof::folded());
    }
    if let Some(p) = mummu::onboard::place::describe_placement(&m) {
        eprintln!("[q4exp-bench] placement {p}");
    }
    // `ttft` is what a new prompt takes, `again` the same one once more.
    let prompts: String = ttft
        .iter()
        .map(|(n, (first, new, again, all))| {
            let all: Vec<String> = all.iter().map(|ms| format!("{ms:.1}")).collect();
            format!("\"ttft{n}_first_ms\":{first:.1},\"ttft{n}_ms\":{new:.1},\"ttft{n}_again_ms\":{again:.1},\"ttft{n}_new_ms\":[{}],", all.join(","))
        })
        .collect();
    println!(
        "Q4EXP_JSON {{\"load_s\":{load_s:.2},{prompts}\"tg\":{tg:.2},\"tg_min\":{lo:.2},\"tg_max\":{hi:.2},\"tg_first_pass\":{first:.2},\"tg_ordinary\":{ordinary:.2},\"tg_recorded\":{recorded:.2},\"tg_recorded_min\":{rec_lo:.2},\"tg_recorded_max\":{rec_hi:.2},\"tg_two_chats\":{two:.2},\"rss_peak_mib\":{:.0},\"rss_anon_mib\":{:.0},\"vram_used_mib\":{}}}",
        status_mib("VmHWM:"),
        status_mib("RssAnon:"),
        mummu::vram::memory().map_or(0, |v| v.used >> 20)
    );
}
