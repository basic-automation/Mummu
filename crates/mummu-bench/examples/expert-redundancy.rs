//! How many neurons could a real model's experts lose? Runs text through a
//! routed model on the CPU, records what the experts of a few layers are given
//! and says what is redundant in them (`mummu_bench::redundancy`; the
//! questions are those of `mummu-prove`, `proofs/33-neuron-splines`). Writes
//! nothing and changes no weights.
//!
//! `expert-redundancy <model.gguf> <text file>... [--tokens 65536]
//! [--layers 0,20,39] [--experts 3] [--seq 1024]`
//!
//! Use text of the kinds the model is for: an expert that text never reaches
//! is not measured. Memory: 4 bytes x hidden size x tokens for each layer, on
//! top of the model.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData, activation::silu};
use mummu::gguf::GgufFile;
use mummu::models::CausalLm;
use mummu::onboard::watch::{ExpertFloats, LayerRows, expert_floats, watching};
use mummu::onboard::{Block, Options, onboard_gguf};
use mummu_bench::redundancy::{Choice, Expert, quantile, rounded};
use mummu_num::f64_from_usize;

/// Every fourth sequence is held out.
const HOLD: usize = 4;
/// Fitted rows an expert needs, for each of its neurons.
const ROWS: usize = 4;
/// Held-out rows the rounding is measured on.
const ROUNDING_ROWS: usize = 2048;

struct Args {
    model: String,
    texts: Vec<String>,
    tokens: usize,
    layers: Option<Vec<usize>>,
    experts: usize,
    seq: usize,
}

fn args() -> Result<Args, String> {
    let mut a = Args { model: String::new(), texts: Vec::new(), tokens: 65536, layers: None, experts: 3, seq: 1024 };
    let mut given = std::env::args().skip(1);
    while let Some(s) = given.next() {
        if !s.starts_with("--") {
            if a.model.is_empty() { a.model = s } else { a.texts.push(s) }
            continue;
        }
        let v = given.next().ok_or_else(|| format!("{s} takes a value"))?;
        let number = |v: &str| v.trim().parse::<usize>().map_err(|e| format!("{s} {v}: {e}"));
        match s.as_str() {
            "--tokens" => a.tokens = number(&v)?,
            "--layers" => a.layers = Some(v.split(',').map(number).collect::<Result<_, _>>()?),
            "--experts" => a.experts = number(&v)?.max(1),
            "--seq" => a.seq = number(&v)?.max(1),
            _ => return Err(format!("no option {s}")),
        }
    }
    if a.texts.is_empty() {
        return Err("expert-redundancy <model.gguf> <text file>... [--tokens N] [--layers a,b] [--experts N] [--seq N]".into());
    }
    Ok(a)
}

fn append(to: &mut LayerRows, from: LayerRows) {
    let before = if to.width == 0 { 0 } else { to.x.len() / to.width };
    to.width = from.width;
    to.x.extend(from.x);
    to.experts.resize(from.experts.len(), Vec::new());
    for (to, from) in to.experts.iter_mut().zip(from.experts) {
        to.extend(from.into_iter().map(|(row, w)| (before + row, w)));
    }
}

fn matrix(v: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v, dims), device)
}

/// The firing patterns `[rows, neurons]` over `rows`, the router's weights in.
fn firing(w: &ExpertFloats, seen: &LayerRows, rows: &[(usize, f32)], device: &Device) -> Vec<f32> {
    let mut all = Vec::with_capacity(rows.len() * w.neurons);
    let side = |v: &[f32]| matrix(v.to_vec(), [w.neurons, w.width], device).transpose();
    let (gate, up) = (side(&w.gate), side(&w.up));
    for part in rows.chunks(4096) {
        let x: Vec<f32> = part.iter().flat_map(|&(r, _)| seen.x[r * w.width..][..w.width].iter().copied()).collect();
        let x = matrix(x, [part.len(), w.width], device);
        let routed = matrix(part.iter().map(|r| r.1).collect(), [part.len(), 1], device);
        let fire = silu(x.clone().matmul(gate.clone())).mul(x.matmul(up.clone())).mul(routed);
        all.extend(fire.into_data().convert::<f32>().try_into_vec::<f32>().expect("firing read back"));
    }
    all
}

fn output(w: &ExpertFloats, fire: Vec<f32>, device: &Device) -> Vec<f32> {
    let rows = fire.len() / w.neurons;
    let down = matrix(w.down.clone(), [w.width, w.neurons], device).transpose();
    matrix(fire, [rows, w.neurons], device).matmul(down).into_data().convert::<f32>().try_into_vec::<f32>().expect("output read back")
}

/// What rounding all three matrices to `bits` does to the output, as a part
/// of it.
fn rounding(w: &ExpertFloats, seen: &LayerRows, rows: &[(usize, f32)], bits: u32, device: &Device) -> f64 {
    let r = ExpertFloats { gate: rounded(&w.gate, bits), up: rounded(&w.up, bits), down: rounded(&w.down, bits), ..w.clone() };
    let of = |w: &ExpertFloats| output(w, firing(w, seen, rows, device), device);
    let (y, z) = (of(w), of(&r));
    let off: f64 = y.iter().zip(&z).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    off / y.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
}

fn percent(v: f64) -> String {
    if v < 0.001 { format!("{:.3}%", v * 100.0) } else { format!("{:.2}%", v * 100.0) }
}

/// One expert's part of the report.
fn study(name: &str, w: &ExpertFloats, fit: (&LayerRows, usize), held: (&LayerRows, usize), device: &Device) {
    let n = w.neurons;
    let (fit_rows, held_rows) = (&fit.0.experts[fit.1], &held.0.experts[held.1]);
    let fires = firing(w, held.0, held_rows, device);
    let x = Expert::new(n, &firing(w, fit.0, fit_rows, device), &fires, &w.down);
    println!("\n### {name}: {n} neurons, {} rows fitted, {} held out\n", fit_rows.len(), held_rows.len());

    println!("1. Output dimensions holding 90 / 99 / 99.5 / 99.9%: {} / {} / {} / {} of {n}", x.dimensions(0.9), x.dimensions(0.99), x.dimensions(0.995), x.dimensions(0.999));
    let m = x.misses();
    let of = |f: fn(&(f64, f64)) -> f64, q| percent(quantile(m.iter().map(f).collect(), q));
    println!("2. Part of a neuron its best single partner misses, at the 10th / 50th / 90th percentile: {} / {} / {}", of(|m| m.0, 0.1), of(|m| m.0, 0.5), of(|m| m.0, 0.9));
    println!("   Part all the others together miss:                                              {} / {} / {}", of(|m| m.1, 0.1), of(|m| m.1, 0.5), of(|m| m.1, 0.9));
    let lev = x.leverages(&fires);
    println!("3. Leverage of held-out rows: median {:.3}, 99th percentile {:.3} (fitted rows average {:.3})", quantile(lev.clone(), 0.5), quantile(lev, 0.99), f64_from_usize(n) / f64_from_usize(fit_rows.len()));

    println!("4. Held-out output error, output weights refitted:\n");
    println!("| Kept | Floor | Pivoted QR | Best pair of branches | All cubics | All neighbours | Pairs | Random |\n|---|---|---|---|---|---|---|---|");
    let keep = [n * 7 / 8, n * 3 / 4, n / 2, n / 4];
    let orders = [Choice::Qr, Choice::Tree, Choice::Cubics, Choice::Fork, Choice::Pair, Choice::Random(1)].map(|c| x.order(c, n / 4));
    for (k, floor) in keep.into_iter().zip(x.floors(&keep)) {
        let errors: Vec<String> = orders.iter().map(|o| percent(x.error(&o[..k]).1)).collect();
        println!("| {:.1}% | {} | {} |", 100.0 * f64_from_usize(k) / f64_from_usize(n), percent(floor), errors.join(" | "));
    }
    let values = 3 * n * w.width;
    let stored = 8.0 * f64_from_usize(w.stored_bytes) / f64_from_usize(values);
    println!("\n5. The same error from rounding every weight instead (file: {stored:.2} bits a weight):\n");
    println!("| Bits | Size against the file | Error |\n|---|---|---|");
    let some = &held_rows[..held_rows.len().min(ROUNDING_ROWS)];
    for bits in [4u32, 3, 2] {
        // A shared scale of 16 bits for every 32 weights.
        let size = (f64::from(bits) + 0.5) / stored;
        println!("| {bits} | {:.0}% | {} |", 100.0 * size, percent(rounding(w, held.0, some, bits, device)));
    }
}

fn main() -> Result<(), String> {
    let a = args()?;
    let device = mummu::backend::cpu_device();
    let path = std::path::Path::new(&a.model);
    let started = Instant::now();
    let model = onboard_gguf(path, &device, Options::default())?;
    let file = GgufFile::open_sharded(path).map_err(|e| e.to_string())?;
    let tok = model.tokenizer.ok_or("the file has no tokenizer this reads")?;
    let g = model.graph;
    let routed: Vec<usize> = g.nodes.iter().filter_map(|n| if let Block::Routed(r) = &n.block { Some(r.layer) } else { None }).collect();
    let (Some(first), Some(last)) = (routed.first(), routed.last()) else { return Err("no layer of this model routes".into()) };
    let mut layers = a.layers.unwrap_or_else(|| vec![*first, routed[routed.len() / 2], *last]);
    layers.sort_unstable();
    layers.dedup();
    if let Some(l) = layers.iter().find(|l| !routed.contains(l)) {
        return Err(format!("layer {l} does not route; {first} to {last} do"));
    }

    // The same number of tokens of each text, so that one long one does not
    // stand for all.
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    for t in &a.texts {
        let text = std::fs::read_to_string(t).map_err(|e| format!("{t}: {e}"))?;
        let ids = tok.encode(text, false).map_err(|e| format!("{t}: {e}"))?.get_ids().to_vec();
        let share = a.tokens / a.texts.len();
        println!("{t}: {} of {} tokens", ids.len().min(share), ids.len());
        sequences.extend(ids[..ids.len().min(share)].chunks(a.seq).map(<[u32]>::to_vec));
    }
    if sequences.len() < HOLD {
        return Err(format!("{} sequences of {} tokens; {HOLD} are needed to hold one out", sequences.len(), a.seq));
    }
    eprintln!("loaded in {:.0}s; layers {layers:?}, {} sequences", started.elapsed().as_secs_f64(), sequences.len());

    let mut seen = vec![[LayerRows::default(), LayerRows::default()]; layers.len()];
    let started = Instant::now();
    for (i, ids) in sequences.iter().enumerate() {
        let ((), rows) = watching(&layers, || {
            let mut cache = g.new_cache();
            // Read back: the forward is done when its logits are.
            let _ = g.forward(ids, 0, &mut cache, &device).into_data();
        });
        for (to, from) in seen.iter_mut().zip(rows.into_values()) {
            if from.x.len() != ids.len() * from.width || from.x.is_empty() {
                return Err("a forward went past the recording: is every layer on the CPU?".into());
            }
            append(&mut to[usize::from(i % HOLD == HOLD - 1)], from);
        }
        let done = started.elapsed().as_secs_f64();
        eprint!("\r{} of {} sequences, {:.0}s left   ", i + 1, sequences.len(), done / f64_from_usize(i + 1) * f64_from_usize(sequences.len() - i - 1));
    }
    eprintln!();

    println!("\n# {}", path.file_name().map_or_else(|| a.model.clone(), |n| n.to_string_lossy().into_owned()));
    for (&layer, [fit, held]) in layers.iter().zip(&seen) {
        let n = expert_floats(&file, layer, 0)?.neurons;
        let mut enough: Vec<usize> = (0..fit.experts.len()).filter(|&e| fit.experts[e].len() >= ROWS * n && held.experts[e].len() >= n).collect();
        enough.sort_by_key(|&e| std::cmp::Reverse(fit.experts[e].len()));
        println!("\n## Layer {layer}: {} of {} experts served enough rows to measure ({} fitted, {n} held out)", enough.len(), fit.experts.len(), ROWS * n);
        // From the busiest to the least busy that can be measured.
        let mut picks: Vec<usize> = (0..a.experts.min(enough.len())).map(|i| enough[i * (enough.len() - 1) / a.experts.min(enough.len()).saturating_sub(1).max(1)]).collect();
        picks.dedup();
        for e in picks {
            let w = expert_floats(&file, layer, e)?;
            study(&format!("Layer {layer}, expert {e}"), &w, (fit, e), (held, e), &device);
        }
    }
    println!("\nErrors are squared, as a part of the expert's own output. The busiest experts are the easiest to measure: the rest are not shown to be alike.");
    Ok(())
}
