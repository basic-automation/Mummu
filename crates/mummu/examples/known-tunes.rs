//! What a model starts from and how long it takes to be tuned, by what is
//! known of it ([`mummu::known`]).
//!
//! ```text
//! MUMMU_CACHE_DIR=<dir> known-tunes lm <model.gguf> [--take tunes.json] [--give out.json] [--tune]
//! MUMMU_CACHE_DIR=<dir> known-tunes kokoro <kokoro-v1_0.pth> <ids.txt> <voice.f32> [...]
//! ```
//!
//! Prints the time to the first token (or sentence) from the start of the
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
        match mummu::known::import(&text) {
            Ok(start) => println!("starts from {start:?} ({:.3} s)", t0.elapsed().as_secs_f64()),
            // As an app would: the model answers without it.
            Err(e) => println!("left out: {e}"),
        }
    }
    let tune = a.iter().any(|x| x == "--tune");
    match a[1].as_str() {
        "lm" => lm(path, t0, tune)?,
        "kokoro" => kokoro(path, &a[3], &a[4], t0, tune)?,
        _ => return Err("lm | kokoro".into()),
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
