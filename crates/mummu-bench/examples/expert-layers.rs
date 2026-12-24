//! Do a routed model's layers have anything in common that could be stored or
//! foreseen once? Two questions, of a real model on the CPU:
//!
//! 1. Weights: how near is the nearest neuron of another layer to a neuron of
//!    this one, and how much of it do the nearest of the layer before and the
//!    layer after give together (a spline through depth needs both)?
//! 2. Routing: do a token's experts in one layer tell which it goes to in the
//!    next?
//!
//! `expert-layers <model.gguf> [text file...] [--layer 20] [--neurons 256]
//! [--tokens 16384]`; without a text the second is not asked. Changes nothing.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::sync::atomic::{AtomicUsize, Ordering};

use mummu::gguf::GgufFile;
use mummu::models::CausalLm;
use mummu::onboard::watch::{ExpertFloats, expert_floats, watching};
use mummu::onboard::{Block, Options, onboard_gguf};
use mummu_bench::redundancy::quantile;
use mummu_bench::switching::{Follows, largest};
use mummu_num::f64_from_usize;

const SEQ: usize = 1024;

/// A neuron's gate, up and down weights, each of length one.
type Neuron = [Vec<f32>; 3];

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // In lanes, for the compiler to do eight at once.
    let mut lanes = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            lanes[i] = x[i].mul_add(y[i], lanes[i]);
        }
    }
    let rest = a.len() / 16 * 16;
    lanes.iter().sum::<f32>() + a[rest..].iter().zip(&b[rest..]).map(|(x, y)| x * y).sum::<f32>()
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let size = dot(&v, &v).sqrt().max(f32::MIN_POSITIVE);
    v.iter_mut().for_each(|x| *x /= size);
    v
}

fn neuron(w: &ExpertFloats, i: usize) -> Neuron {
    let row = |v: &[f32]| unit(v[i * w.width..(i + 1) * w.width].to_vec());
    [row(&w.gate), row(&w.up), unit(w.down.iter().skip(i).step_by(w.neurons).copied().collect())]
}

/// The mean cosine over the three. `up` and `down` turned over together are
/// the same neuron, so they count whichever way round is nearer.
fn alike(a: &Neuron, b: &Neuron) -> f32 {
    (dot(&a[0], &b[0]) + (dot(&a[1], &b[1]) + dot(&a[2], &b[2])).abs()) / 3.0
}

/// The nearest neuron to each of `these` among all of layer `layer`'s, but for
/// those of the experts in `not`.
fn nearest(file: &GgufFile, layer: usize, experts: usize, these: &[Neuron], not: &[usize]) -> Result<Vec<(f32, Neuron)>, String> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let work = || -> Result<Vec<(f32, Neuron)>, String> {
        let mut best = vec![(f32::MIN, Neuron::default()); these.len()];
        loop {
            let e = next.fetch_add(1, Ordering::Relaxed);
            if e >= experts {
                return Ok(best);
            }
            if not.contains(&e) {
                continue;
            }
            let w = expert_floats(file, layer, e)?;
            for i in 0..w.neurons {
                let other = neuron(&w, i);
                for (mine, best) in these.iter().zip(&mut best) {
                    let c = alike(mine, &other);
                    if c > best.0 {
                        *best = (c, other.clone());
                    }
                }
            }
        }
    };
    let parts: Vec<_> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        hands.into_iter().map(|h| h.join().expect("a worker")).collect()
    });
    let mut all: Option<Vec<(f32, Neuron)>> = None;
    for part in parts {
        let part = part?;
        all = Some(match all {
            None => part,
            Some(a) => a.into_iter().zip(part).map(|(a, b)| if a.0 >= b.0 { a } else { b }).collect(),
        });
    }
    all.ok_or_else(|| "nothing was compared".into())
}

/// What the best mix of `a` and `b` (unit vectors) leaves of `x`, squared.
fn left(x: &[f32], a: &[f32], b: &[f32]) -> f64 {
    let (xa, xb, ab) = (f64::from(dot(x, a)), f64::from(dot(x, b)), f64::from(dot(a, b)));
    let rest = ab.mul_add(-ab, 1.0);
    let second = if rest > 1e-6 { (xa.mul_add(-ab, xb)).powi(2) / rest } else { 0.0 };
    (xa.mul_add(-xa, 1.0) - second).max(0.0)
}

fn show(name: &str, v: &[f64]) {
    let q = |p| quantile(v.to_vec(), p);
    println!("| {name} | {:.3} | {:.3} | {:.3} | {:.3} |", q(0.1), q(0.5), q(0.9), q(1.0));
}

fn weights(file: &GgufFile, layer: usize, routed: &[usize], experts: usize, count: usize) -> Result<(), String> {
    // A few neurons of each of many experts.
    let from: Vec<usize> = (0..32.min(experts)).map(|i| i * experts / 32.min(experts)).collect();
    let mut these = Vec::new();
    for &e in &from {
        let w = expert_floats(file, layer, e)?;
        let each = count.div_ceil(from.len()).min(w.neurons);
        these.extend((0..each).map(|i| neuron(&w, i * w.neurons / each)));
    }
    // The same neurons with their places in the stream mixed up: how near the
    // nearest is when there is nothing to find.
    let width = these[0][0].len();
    let mut places: Vec<usize> = (0..width).collect();
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for i in (1..width).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        places.swap(i, usize::try_from(s % (i as u64 + 1)).expect("below the count"));
    }
    let mixed: Vec<Neuron> = these.iter().map(|n| n.each_ref().map(|v| places.iter().map(|&p| v[p]).collect())).collect();
    let both: Vec<Neuron> = these.iter().chain(&mixed).cloned().collect();

    println!("\n## Weights: {} neurons of layer {layer}\n\nCosine to the nearest neuron there (1: the same neuron):\n", these.len());
    println!("| Looked for in | 10th percentile | Median | 90th | Highest |\n|---|---|---|---|---|");
    let cosines = |v: &[(f32, Neuron)]| v.iter().map(|b| f64::from(b.0)).collect::<Vec<_>>();
    if from.len() < experts {
        show(&format!("layer {layer}, other experts"), &cosines(&nearest(file, layer, experts, &these, &from)?));
    }
    let mut beside = Vec::new();
    for far in [1usize, 5, 10] {
        for other in [layer.checked_sub(far), Some(layer + far)].into_iter().flatten().filter(|l| routed.contains(l)) {
            let mut found = nearest(file, other, experts, &both, &[])?;
            let chance = found.split_off(these.len());
            show(&format!("layer {other}"), &cosines(&found));
            if far == 1 {
                show(&format!("layer {other}, by chance (places mixed up)"), &cosines(&chance));
                beside.push((found, chance));
            }
        }
    }
    if let [(a, ca), (b, cb)] = &beside[..] {
        println!("\nPart of a neuron's weights that its nearest in the layer before and the layer after, mixed at best, leave (0: a spline through depth gives it whole):\n");
        println!("| | 10th percentile | Median | 90th | Highest |\n|---|---|---|---|---|");
        let miss = |x: &[Neuron], a: &[(f32, Neuron)], b: &[(f32, Neuron)]| -> Vec<f64> {
            x.iter().zip(a.iter().zip(b)).map(|(x, (a, b))| (0..3).map(|p| left(&x[p], &a.1[p], &b.1[p])).sum::<f64>() / 3.0).collect()
        };
        show("both neighbours", &miss(&these, a, b));
        show("by chance", &miss(&mixed, ca, cb));
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let (mut paths, mut layer, mut neurons, mut tokens) = (Vec::new(), None, 256usize, 16384usize);
    let mut given = std::env::args().skip(1);
    while let Some(s) = given.next() {
        if !s.starts_with("--") {
            paths.push(s);
            continue;
        }
        let v = given.next().ok_or_else(|| format!("{s} takes a value"))?.parse::<usize>().map_err(|e| format!("{s}: {e}"))?;
        match s.as_str() {
            "--layer" => layer = Some(v),
            "--neurons" => neurons = v.max(1),
            "--tokens" => tokens = v,
            _ => return Err(format!("no option {s}")),
        }
    }
    let (model, texts) = paths.split_first().ok_or("expert-layers <model.gguf> [text file...] [--layer N] [--neurons N] [--tokens N]")?;
    let path = std::path::Path::new(model);
    let device = mummu::backend::cpu_device();
    let file = GgufFile::open_sharded(path).map_err(|e| e.to_string())?;
    let onboarded = onboard_gguf(path, &device, Options::default())?;
    let g = onboarded.graph;
    let routed: Vec<(usize, usize)> = g.nodes.iter().filter_map(|n| if let Block::Routed(r) = &n.block { Some((r.layer, r.n_experts)) } else { None }).collect();
    let at: Vec<usize> = routed.iter().map(|r| r.0).collect();
    let &(middle, experts) = routed.get(routed.len() / 2).ok_or("no layer of this model routes")?;
    let layer = layer.unwrap_or(middle);
    if !at.contains(&layer) {
        return Err(format!("layer {layer} does not route"));
    }
    println!("# {}", path.file_name().map_or_else(|| model.clone(), |n| n.to_string_lossy().into_owned()));
    weights(&file, layer, &at, experts, neurons)?;
    if texts.is_empty() {
        return Ok(());
    }

    let tok = match onboarded.tokenizer {
        Some(t) => t,
        None => mummu::tokenizer::tokenizer_from_gguf(&file).map_err(|e| format!("{e:?}"))?,
    };
    let mut runs: Vec<Vec<u32>> = Vec::new();
    for t in texts {
        let text = std::fs::read_to_string(t).map_err(|e| format!("{t}: {e}"))?;
        let ids = tok.encode(text, false).map_err(|e| format!("{t}: {e}"))?.get_ids().to_vec();
        runs.extend(ids[..ids.len().min(tokens / texts.len())].chunks(SEQ).map(<[u32]>::to_vec));
    }
    if runs.len() < 4 {
        return Err("four runs of text are needed, to hold one out".into());
    }
    // Pairs of layers, one after the other, from the first to the last.
    let mut pairs: Vec<(usize, usize)> = (0..5).map(|i| i * at.len().saturating_sub(2) / 4).filter_map(|i| Some((*at.get(i)?, *at.get(i + 1)?))).collect();
    pairs.dedup();
    let mut wanted: Vec<usize> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
    wanted.sort_unstable();
    wanted.dedup();
    // For the fitted and the held-out tokens: each layer's experts by token.
    let mut went = [vec![Vec::<Vec<usize>>::new(); wanted.len()], vec![Vec::new(); wanted.len()]];
    for (i, ids) in runs.iter().enumerate() {
        let ((), seen) = watching(&wanted, || {
            let mut cache = g.new_cache();
            let _ = g.forward(ids, 0, &mut cache, &device).into_data();
        });
        for (slot, rows) in seen.into_values().enumerate() {
            if rows.experts.len() != experts {
                return Err("a forward went past the recording: is every layer on the CPU?".into());
            }
            let mut by = vec![Vec::new(); ids.len()];
            rows.experts.iter().enumerate().for_each(|(e, r)| r.iter().for_each(|&(row, _)| by[row].push(e)));
            went[usize::from(i % 4 == 3)][slot].extend(by);
        }
        eprint!("\r{} of {} runs   ", i + 1, runs.len());
    }
    eprintln!();
    let [fit, held] = went;
    println!("\n## Routing: {} tokens fitted, {} held out\n\nPart of a token's experts found among the first so many guesses, from its experts in the layer before / from the commonest alone:\n", fit[0].len(), held[0].len());
    let k = held[0].first().map_or(8, Vec::len).max(1);
    println!("| Layers | {k} | {} | {} | {} |\n|---|---|---|---|---|", 2 * k, 4 * k, 8 * k);
    for (a, b) in pairs {
        let slot = |l: usize| wanted.iter().position(|&w| w == l).expect("it was watched");
        let (a_at, b_at) = (slot(a), slot(b));
        let f = Follows::new(&fit[a_at], &fit[b_at], [experts, experts]);
        let plain = f.scores(&[]);
        let cells: Vec<String> = [k, 2 * k, 4 * k, 8 * k]
            .into_iter()
            .map(|most| {
                let common = largest(&plain, most);
                let (mut hit, mut hit_plain, mut all) = (0usize, 0usize, 0usize);
                for (this, next) in held[a_at].iter().zip(&held[b_at]) {
                    let guess = largest(&f.scores(this), most);
                    hit += next.iter().filter(|e| guess.contains(e)).count();
                    hit_plain += next.iter().filter(|e| common.contains(e)).count();
                    all += next.len();
                }
                let part = |v: usize| 100.0 * f64_from_usize(v) / f64_from_usize(all.max(1));
                format!("{:.0}% / {:.0}%", part(hit), part(hit_plain))
            })
            .collect();
        println!("| {a} to {b} | {} |", cells.join(" | "));
    }
    Ok(())
}
