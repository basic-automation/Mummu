//! Load + prefill + decode bench for a GGUF on the onboarded graph path,
//! and the kept-quantized vs f32-dequantized comparison.
//!
//! ```text
//! load-bench run  <model.gguf> <out.bin> [packed|f32|q4|q8|f32k|auto]   # one load, timings, logits
//! load-bench diff <a.bin> <b.bin>                       # argmax per step, max|Δ|
//! ```
//!
//! Every non-native mode also prints the graded text judge's score
//! ([`mummu::auto::Output::distance`] of the standard LM sample against the
//! native load's, ≤ 1 acceptable). `auto` lets [`mummu::auto::tune_graph`]
//! pick every knob (precision, top-k, prefetch, miss split, placement —
//! `MUMMU_AUTO=trace` shows each race and judgement) and benches the pick.
//! A precision whose extra bytes do not fit stays native; that is reported
//! as such, never as the mode's result.
//!
//! `run` prints load seconds, peak RSS (VmHWM), prefill and decode tok/s
//! (16 greedy decode steps after a fixed prompt) and writes every logits
//! row. `f32` loads with [`mummu::import::with_float_load`] — the
//! dequantize-everything reference. Run each mode in its own process so
//! peak RSS is that mode's alone.

use std::io::Write;
use std::time::Instant;

use mummu::models::CausalLm;

const STEPS: usize = 16;

fn vm_hwm_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(str::to_owned))
        .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

fn argmax(r: &[f32]) -> usize {
    r.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0
}

/// Peak anonymous RSS (MiB), sampled: VmHWM also counts the mmap'd
/// dequant scratch file's clean page-cache pages.
fn anon_sampler() -> std::sync::Arc<std::sync::atomic::AtomicU64> {
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let p = std::sync::Arc::clone(&peak);
    std::thread::spawn(move || loop {
        let kb = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("RssAnon:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
            .unwrap_or(0);
        p.fetch_max(kb, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(20));
    });
    peak
}

fn run(path: &str, out: &str, mode: &str) -> Result<(), String> {
    let anon = anon_sampler();
    let device = mummu::backend::cpu_device();
    let t0 = Instant::now();
    let load = || mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options::default());
    let ob = match mode {
        "f32" => mummu::import::with_float_load(load)?,
        // The f32 load re-quantized to block-32 Q4 after the fact.
        "q4" => mummu::import::with_float_load(|| {
            mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options { quant: mummu::quant::QuantPolicy::Q4, ..Default::default() })
        })?,
        _ => load()?,
    };
    // `q8`/`f32k`: the native load switched by its precision knob (block-32
    // Q8 re-pack / f32 dequantized from the same blocks).
    let setting = match mode {
        "q8" => Some(2),
        "f32k" => Some(1),
        _ => None,
    };
    let load_s = t0.elapsed().as_secs_f64();
    let tok = ob.tokenizer.ok_or("no tokenizer")?;
    let mut g = ob.graph;
    let id = mummu::auto::file_id(path.as_ref());
    // The judge's reference: the standard LM sample at the native load.
    let sample_prompt: Vec<u32> = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let sample = mummu::auto::LmSample::new(sample_prompt.clone(), mummu::auto::LM_SAMPLE_STEPS);
    let reference = (setting.is_some() || mode == "auto").then(|| sample.run(&g, &device)).transpose()?;
    if let Some(s) = setting {
        let m = if s == 2 { mummu::nn::kquant::Q8 } else { mummu::nn::kquant::F32 };
        let Some(i) = mummu::nn::kquant::precision_setting(&id, m) else {
            println!("mode={mode}: does not fit in memory (its extra bytes exceed half of MemAvailable); the sites stay native — no {mode} result");
            return Ok(());
        };
        let (_, set) = mummu::nn::kquant::precision_knob(&id).ok_or("no native sites")?;
        set(i);
        println!("mode={mode}: sites now {:?}", mummu::nn::kquant::group_precision(&id));
    }
    if mode == "auto" {
        let t = Instant::now();
        let picks = mummu::auto::tune_graph(&mut g, &id, sample_prompt, &device)?;
        println!("auto picks {picks:?} in {:.1} s; precision now {:?}", t.elapsed().as_secs_f64(), mummu::nn::kquant::group_precision(&id));
    }
    if let Some(r) = &reference {
        let out = sample.run(&g, &device)?;
        println!("judge: distance {:.3} vs native (≤ 1 acceptable)", out.distance(r));
    }
    let rss_load = vm_hwm_mib();
    let text = mummu::auto::LM_SAMPLE_TEXT.repeat(4);
    let prompt: Vec<u32> = tok.encode(text.as_str(), false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let host = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
    // Warm once (kernel caches, thread pools), then time.
    {
        let mut c = g.new_cache();
        let _ = host(g.forward(&prompt, 0, &mut c, &device));
    }
    let mut cache = g.new_cache();
    let t = Instant::now();
    let first = host(g.forward(&prompt, 0, &mut cache, &device));
    let prefill_s = t.elapsed().as_secs_f64();
    let mut rows = vec![first];
    let t = Instant::now();
    for i in 0..STEPS {
        let next = u32::try_from(argmax(rows.last().expect("row"))).expect("id");
        rows.push(host(g.forward(&[next], prompt.len() + i, &mut cache, &device)));
    }
    let decode_s = t.elapsed().as_secs_f64();
    let greedy: Vec<u32> = rows.iter().map(|r| u32::try_from(argmax(r)).expect("id")).collect();
    println!("greedy: {:?}", tok.decode(&greedy, false).unwrap_or_default());
    let load_avg = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!(
        "load avg {} | mode={mode} load_s={load_s:.2} hwm_after_load_mib={rss_load:.0} hwm_mib={:.0} peak_anon_mib={:.0} prompt={} prefill_tok_s={:.1} decode_tok_s={:.2}",
        load_avg.split_whitespace().take(3).collect::<Vec<_>>().join(" "),
        vm_hwm_mib(),
        anon.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1024.0,
        prompt.len(),
        prompt.len() as f64 / prefill_s,
        STEPS as f64 / decode_s
    );
    let mut f = std::fs::File::create(out).map_err(|e| e.to_string())?;
    let vocab = rows[0].len() as u64;
    f.write_all(&vocab.to_le_bytes()).map_err(|e| e.to_string())?;
    for r in &rows {
        for v in r {
            f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn read(p: &str) -> (usize, Vec<f32>) {
    let b = std::fs::read(p).expect("read logits");
    let vocab = usize::try_from(u64::from_le_bytes(b[..8].try_into().expect("8 bytes"))).expect("vocab");
    let v = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4"))).collect();
    (vocab, v)
}

fn diff(a: &str, b: &str) {
    let ((va, ra), (vb, rb)) = (read(a), read(b));
    assert_eq!(va, vb, "vocab");
    let mut same = 0;
    let mut max_d = 0f32;
    let n = ra.len() / va;
    for i in 0..n {
        let (x, y) = (&ra[i * va..(i + 1) * va], &rb[i * va..(i + 1) * va]);
        if argmax(x) == argmax(y) {
            same += 1;
        }
        max_d = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(max_d, f32::max);
    }
    println!("argmax identical {same}/{n} rows (prefill + {STEPS} greedy), max|Δ| {max_d:.4e}");
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("run") => run(&a[2], &a[3], a.get(4).map_or("packed", String::as_str)),
        Some("diff") => {
            diff(&a[2], &a[3]);
            Ok(())
        }
        _ => Err("usage: load-bench run <gguf> <out> [packed|f32|q4|q8|f32k|auto] | diff <a> <b>".into()),
    }
}
