//! What a model starts from and how long it takes to be tuned, by what is
//! known of it ([`mummu::known`]).
//!
//! ```text
//! MUMMU_CACHE_DIR=<dir> known-tunes lm <model.gguf> [--take tunes.json] [--give out.json] [--tune]
//! MUMMU_CACHE_DIR=<dir> known-tunes kokoro <kokoro experts .gguf or its dir> <ids.txt> <voice.f32> [...]
//! MUMMU_CACHE_DIR=<dir> known-tunes card <kokoro experts .gguf or its dir> <ids.txt> <voice.f32> | <model.gguf>  [--take ..] [--give ..]
//!
//! Kokoro loads only from its converted file of experts: tunes shipped for
//! the dense `kokoro-v1_0.pth` are under another weights id and do not match.
//! ```
//!
//! `card`: on CUDA, with the compiled kernels in the file as well. Prints the time to the first token (or sentence) from the start of the
//! load, what it answered, then with `--tune` the time of the tune an idle
//! server or [`mummu::init`] would run and what the model answers after it.

use std::path::Path;
use std::time::Instant;

use mummu::models::CausalLm as _;

fn sum(v: &[f32]) -> u64 {
    v.iter().flat_map(|x| x.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let after = |f: &str| a.iter().position(|x| x == f).and_then(|i| a.get(i + 1));
    let path = Path::new(a.get(2).ok_or("lm | kokoro, and a path")?);
    let t0 = Instant::now();
    if let Some(p) = after("--take") {
        let text = std::fs::read_to_string(p).map_err(|e| e.to_string())?;
        if a[1] == "card" {
            println!("starts from {:?} ({:.3} s)", mummu::known::import_with_kernels(&text)?, t0.elapsed().as_secs_f64());
        } else {
            match mummu::known::import(&text) {
            Ok(start) => println!("starts from {start:?} ({:.3} s)", t0.elapsed().as_secs_f64()),
            // As an app would: the model answers without it.
            Err(e) => println!("left out: {e}"),
            }
        }
    }
    let tune = a.iter().any(|x| x == "--tune");
    match a[1].as_str() {
        "lm" => lm(path, t0, tune)?,
        "kokoro" => kokoro(path, &a[3], &a[4], t0, tune)?,
        "card" => return card(path, &a, t0, after("--give")),
        _ => return Err("lm | kokoro | card".into()),
    }
    if let Some(p) = after("--give") {
        let text = mummu::known::export(path).ok_or("nothing is known of it")?;
        std::fs::write(p, &text).map_err(|e| e.to_string())?;
        println!("exported {} bytes", text.len());
    }
    Ok(())
}

fn lm(path: &Path, t0: Instant, tune: bool) -> Result<(), String> {
    let device = mummu::backend::cpu_device();
    let mut ob = mummu::onboard::onboard_gguf(path, &device, mummu::onboard::Options::default())?;
    let tok = ob.tokenizer.take().ok_or("no tokenizer")?;
    let ids = |t: &str| tok.encode(t, false).map(|e| e.get_ids().to_vec()).map_err(|e| e.to_string());
    let sample = ids(mummu::auto::LM_SAMPLE_TEXT)?;
    let id = mummu::auto::file_id(path);
    let loaded = t0.elapsed().as_secs_f64();
    let mut queued = false;
    let races = mummu::auto::tune_served(&mut ob.graph, &id, sample.clone(), &device, || queued = true)?;
    println!("loaded {loaded:.2} s, set up {:.2} s", t0.elapsed().as_secs_f64());
    let prompt = ids("Name three rivers in Europe and say one thing about each of them.")?;
    let answer = |g: &mummu::onboard::Graph, what: &str| -> Result<(), String> {
        let mut cache = g.new_cache();
        let (mut out, mut first, mut row, mut past) = (Vec::new(), 0.0, Vec::new(), 0);
        let mut next = prompt.clone();
        let mut t = Instant::now();
        for i in 0..64 {
            let y = g.forward(&next, past, &mut cache, &device).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
            past += next.len();
            if i == 0 {
                first = t0.elapsed().as_secs_f64();
                row = y.clone();
                t = Instant::now();
            }
            let best = (0..y.len()).max_by(|&a, &b| y[a].total_cmp(&y[b])).unwrap_or(0) as u32;
            out.push(best);
            next = vec![best];
        }
        let rate = 63.0 / t.elapsed().as_secs_f64();
        println!("{what}: first token {first:.2} s after the start, {rate:.1} tok/s, first row {:016x}", sum(&row));
        println!("{what} says {out:?}");
        Ok(())
    };
    answer(&ob.graph, "at once")?;
    if tune {
        let t = Instant::now();
        let mut runs = 0;
        if queued {
            mummu::auto::tune_graph(&mut ob.graph, &id, sample, &device)?;
            runs = 1;
        }
        if let Some(knobs) = races.knobs {
            // Again only for a machine that got busy: once is what is timed.
            knobs.run(&mut ob.graph, || false)?;
            runs += 1;
        }
        println!("tuned in {:.1} s ({runs} runs)", t.elapsed().as_secs_f64());
        answer(&ob.graph, "tuned")?;
    }
    Ok(())
}

fn kokoro(path: &Path, ids: &str, voice: &str, t0: Instant, tune: bool) -> Result<(), String> {
    use mummu::models::kokoro::{Kokoro, read_voice};
    let voice = read_voice(Path::new(voice)).map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(ids).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = text.lines().next().unwrap_or_default().split_whitespace().filter_map(|t| t.parse().ok()).collect();
    // As an app starts: it tunes in the background whatever is not settled.
    let background = tune.then(|| mummu::init(None, vec![mummu::InitModel::Kokoro(path.into())]));
    let t = Instant::now();
    let mut m = Kokoro::load(path, &mummu::backend::cpu_device()).map_err(|e| e.to_string())?;
    let say = |m: &Kokoro, what: &str| -> Result<(), String> {
        let t = Instant::now();
        let s = m.synth(&ids, Kokoro::style_row(&voice, ids.len()), 1.0, None).map_err(|e| e.to_string())?;
        println!("{what}: first sentence {:.2} s after the start, in {:.2} s, {} samples {:016x}", t0.elapsed().as_secs_f64(), t.elapsed().as_secs_f64(), s.pcm.len(), sum(&s.pcm));
        Ok(())
    };
    println!("loaded {:.2} s, tuned: {}", t0.elapsed().as_secs_f64(), m.is_tuned());
    say(&m, "at once")?;
    if let Some(b) = background {
        b.wait();
        println!("tuned in {:.1} s in the background", t.elapsed().as_secs_f64());
        println!("switched: {}, tuned: {}", m.poll_tune().map_err(|e| e.to_string())?, m.is_tuned());
        say(&m, "tuned")?;
    }
    Ok(())
}

/// Load, and the first answers of each length asked for, on the card.
fn card(path: &Path, a: &[String], t0: Instant, give: Option<&String>) -> Result<(), String> {
    let mut run = || -> Result<(), String> {
        let t = Instant::now();
        if path.extension().is_some_and(|e| e == "gguf") {
            let device = card_device();
            let mut ob = mummu::onboard::onboard_gguf(path, &device, mummu::onboard::Options::default())?;
            let tok = ob.tokenizer.take().ok_or("no tokenizer")?;
            let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).map_err(|e| e.to_string())?.get_ids().to_vec();
            mummu::auto::tune_graph(&mut ob.graph, &mummu::auto::file_id(path), sample, &device)?;
            println!("  tuned after {:.2} s", t.elapsed().as_secs_f64());
            let rt = tokio::runtime::Builder::new_current_thread().build().map_err(|e| e.to_string())?;
            for n in [128u32, 1000] {
                let (p, t) = ((0..n).map(|i| 100 + (i * 37) % 5000).collect::<Vec<_>>(), Instant::now());
                let mut first = 0.0;
                rt.block_on(mummu::capture::generate_auto(&ob.graph, &p, 16, &mummu::decode::SamplerOptions::greedy(), &device, |_| {
                    if first == 0.0 {
                        first = t.elapsed().as_secs_f64();
                    }
                    std::ops::ControlFlow::Continue(())
                }, None))
                .map_err(|e| format!("{e:?}"))?;
                println!("  {n} tokens: the first after {first:.3} s, 16 after {:.3} s", t.elapsed().as_secs_f64());
            }
            return Ok(());
        }
        use mummu::models::kokoro::{Kokoro, read_voice};
        let voice = read_voice(Path::new(&a[4])).map_err(|e| e.to_string())?;
        let text = std::fs::read_to_string(&a[3]).map_err(|e| e.to_string())?;
        let m = Kokoro::load(path, &card_device()).map_err(|e| e.to_string())?;
        println!("  loaded in {:.2} s", t.elapsed().as_secs_f64());
        for l in text.lines().filter(|l| !l.trim().is_empty()) {
            let ids: Vec<u32> = l.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            let t = Instant::now();
            let s = m.synth(&ids, Kokoro::style_row(&voice, ids.len()), 1.0, None).map_err(|e| e.to_string())?;
            println!("  {} tokens in {:.2} s, {} samples {:016x}", ids.len(), t.elapsed().as_secs_f64(), s.pcm.len(), sum(&s.pcm));
        }
        Ok(())
    };
    let Some(to) = give else {
        run()?;
        println!("all of it {:.2} s after the start", t0.elapsed().as_secs_f64());
        return Ok(());
    };
    let text = mummu::known::export_with_kernels(path, &mut run)?;
    std::fs::write(to, &text).map_err(|e| e.to_string())?;
    println!("exported {} bytes", text.len());
    Ok(())
}

fn card_device() -> burn::tensor::Device {
    #[cfg(feature = "cuda")]
    return mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    mummu::backend::gpu_device()
}
