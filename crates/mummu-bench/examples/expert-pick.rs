//! Which FFN neurons a model can do without, by splines through the whole of
//! it ([`mummu::onboard::spline`]).
//!
//! `expert-pick --patterns <folder> <out>`: from the patterns another program
//! kept there (`shape`, `fit.f16`, `held.f16`, `long.f32`, `weigh.f32`,
//! `layer.i64`, `stays.u8`, `never.u8`), and how far the result is its own
//! (`stay`).
//!
//! `expert-pick <dense.gguf> <tokens.i32> <out> [--hold 95]`: from the model
//! itself.
//!
//! `--card 0` finds the neighbours on that accelerator, not on the processor.
//! What stays goes to `<out>/stay`, a line a layer, and what went, in that
//! order, to `<out>/order`.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::Path;
use std::time::Instant;

use half::f16;
use half::slice::HalfFloatSliceExt;
use mummu::gguf::GgufFile;
use mummu::onboard::spline::{Alike, Card, Host, Neurons, Patterns, Picked, Rule, pick};
use mummu::onboard::watch::dense_floats;
use mummu::onboard::{Options, fires, onboard_gguf};
use mummu_num::{f32_from_usize, f64_from_usize};

const PASSAGES: usize = 96;
const LONG: usize = 512;
const EACH: usize = 128;

fn bytes(p: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn halves(p: &Path) -> Result<Vec<f16>, String> {
    let b = bytes(p)?;
    let mut v = vec![0u16; b.len() / 2];
    v.iter_mut().zip(b.chunks_exact(2)).for_each(|(v, b)| *v = u16::from_le_bytes([b[0], b[1]]));
    let mut out = vec![f16::ZERO; v.len()];
    out.iter_mut().zip(&v).for_each(|(o, &v)| *o = f16::from_bits(v));
    debug_assert!(out.to_f32_vec().iter().all(|v| v.is_finite()));
    Ok(out)
}

fn singles(p: &Path) -> Result<Vec<f32>, String> {
    Ok(bytes(p)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn flags(p: &Path) -> Result<Vec<bool>, String> {
    Ok(bytes(p)?.into_iter().map(|b| b != 0).collect())
}

/// The most memory this process has held, in GB.
fn peak() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")?.trim().strip_suffix(" kB")?.trim().parse::<f64>().ok()).unwrap_or(0.0) / 1e6
}

struct Args {
    paths: Vec<String>,
    patterns: bool,
    hold: f32,
    card: Option<usize>,
}

fn args() -> Result<Args, String> {
    let mut a = Args { paths: Vec::new(), patterns: false, hold: 95.0, card: None };
    let mut v = std::env::args().skip(1);
    while let Some(s) = v.next() {
        let mut next = || v.next().ok_or_else(|| format!("{s} needs a value"));
        match s.as_str() {
            "--patterns" => a.patterns = true,
            "--hold" => a.hold = next()?.parse().map_err(|e| format!("--hold: {e}"))?,
            "--card" => a.card = Some(next()?.parse().map_err(|e| format!("--card: {e}"))?),
            _ => a.paths.push(s),
        }
    }
    if a.paths.len() == 3 - usize::from(a.patterns) { Ok(a) } else { Err("see the top of the file for what it is given".into()) }
}

fn search(p: &Patterns, all: &Neurons<'_>, rule: Rule, card: Option<usize>) -> Picked {
    let began = Instant::now();
    let mut alike: Box<dyn Alike> = match card.and_then(|_| mummu::auto::accelerator(&mummu::backend::cpu_device())) {
        Some(d) => {
            println!("neighbours on {d:?}");
            Box::new(Card::new(p, &d))
        }
        None => Box::new(Host),
    };
    let n = f64_from_usize(p.count());
    let got = pick(p, all, rule, &mut *alike, |t| println!("turn {}: {} go, {:.2}% gone, {:.0}s", t.turn, t.went, 100.0 * f64_from_usize(t.gone) / n, began.elapsed().as_secs_f64()));
    println!("search {:.0}s, {:.1} GB at most", began.elapsed().as_secs_f64(), peak());
    got
}

/// How far `mine` is what `theirs` found, layer by layer.
fn compare(mine: &[bool], theirs: &[bool], layer: &[u32]) {
    let layers = layer.iter().max().map_or(0, |&l| l as usize + 1);
    let mut by = vec![[0usize; 4]; layers];
    for ((m, t), &l) in mine.iter().zip(theirs).zip(layer) {
        let b = &mut by[l as usize];
        b[0] += usize::from(!m);
        b[1] += usize::from(!t);
        b[2] += usize::from(!m && !t);
        b[3] += 1;
    }
    println!("layer: gone here, gone there, in both");
    by.iter().enumerate().for_each(|(l, b)| println!("{l:3}: {:5} {:5} {:5}", b[0], b[1], b[2]));
    let sum = |k: usize| f64_from_usize(by.iter().map(|b| b[k]).sum::<usize>());
    let (a, b, both, n) = (sum(0), sum(1), sum(2), sum(3));
    println!("all: {:.2}% gone here, {:.2}% there; in both {:.2}% of either ({:.2}% if by chance)", 100.0 * a / n, 100.0 * b / n, 100.0 * both / (a + b - both), 100.0 * (a * b / n) / (a + b - a * b / n));
}

fn main() -> Result<(), String> {
    let a = args()?;
    let out = Path::new(&a.paths[a.paths.len() - 1]);
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let began = Instant::now();
    let (patterns, layer, weigh, stays, never, theirs);
    if a.patterns {
        let from = Path::new(&a.paths[0]);
        patterns = Patterns::scaled(halves(&from.join("fit.f16"))?, halves(&from.join("held.f16"))?, singles(&from.join("long.f32"))?);
        layer = bytes(&from.join("layer.i64"))?.chunks_exact(8).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>();
        weigh = singles(&from.join("weigh.f32"))?;
        (stays, never) = (flags(&from.join("stays.u8"))?, flags(&from.join("never.u8"))?);
        theirs = std::fs::read_to_string(from.join("stay")).ok();
    } else {
        let device = mummu::backend::cpu_device();
        let g = onboard_gguf(Path::new(&a.paths[0]), &device, Options::default())?.graph;
        let f = GgufFile::open_sharded(Path::new(&a.paths[0])).map_err(|e| e.to_string())?;
        let ids: Vec<u32> = bytes(Path::new(&a.paths[1]))?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let runs: Vec<&[u32]> = ids.chunks_exact(LONG).collect();
        // From all over the text.
        let passages: Vec<Vec<u32>> = (0..PASSAGES).map(|i| runs[i * (runs.len() - 1) / (PASSAGES - 1)].to_vec()).collect();
        let weights = (0..g.expert_layers().len()).map(|l| dense_floats(&f, l)).collect::<Result<Vec<_>, _>>()?;
        let seen = fires::watch(&g, weights, &passages, EACH)?;
        (patterns, layer, weigh, stays, never) = (seen.patterns, seen.layer, seen.weigh, seen.giant, seen.first);
        theirs = None;
    }
    println!("{} neurons on {} tokens; {} giants stay, {} stand in for nobody; {:.0}s", patterns.count(), patterns.tokens(), stays.iter().filter(|s| **s).count(), never.iter().filter(|s| **s).count(), began.elapsed().as_secs_f64());
    let all = Neurons { group: &layer, weigh: &weigh, stays: &stays, never: &never };
    let got = search(&patterns, &all, Rule::holding(a.hold / 100.0), a.card);
    let gone: Vec<usize> = (0..patterns.count()).filter(|&i| !got.alive[i]).collect();
    let mut held: Vec<f32> = gone.iter().map(|&i| got.kept[i]).collect();
    held.sort_by(f32::total_cmp);
    let none = held.iter().filter(|h| **h <= 0.0).count();
    let given: f32 = gone.iter().map(|&i| weigh[i]).sum::<f32>() / f32_from_usize(layer.iter().max().map_or(1, |&l| l as usize + 1));
    println!("{} gone, {:.2}%; a layer loses at most {:.2}%; the middle one is held {:.1}%, {none} by no curve at all; they gave {:.2}% of a layer's strength", gone.len(), 100.0 * f64_from_usize(gone.len()) / f64_from_usize(patterns.count()), 100.0 * got.worst(&all), 100.0 * held.get(held.len() / 2).copied().unwrap_or(1.0), 100.0 * given);
    let lines: Vec<String> = layer
        .chunk_by(|a, b| a == b)
        .scan(0, |at, l| {
            let from = *at;
            *at += l.len();
            Some((0..l.len()).filter(|i| got.alive[from + i]).map(|i| i.to_string()).collect::<Vec<_>>().join(" "))
        })
        .collect();
    if let Some(t) = theirs {
        let n = patterns.count() / lines.len();
        let mut there = vec![false; patterns.count()];
        for (l, line) in t.lines().enumerate() {
            line.split_whitespace().filter_map(|v| v.parse::<usize>().ok()).for_each(|i| there[l * n + i] = true);
        }
        compare(&got.alive, &there, &layer);
    }
    let order: Vec<String> = got.order.iter().map(ToString::to_string).collect();
    std::fs::write(out.join("order"), order.join(" ")).map_err(|e| e.to_string())?;
    std::fs::write(out.join("stay"), lines.join("\n")).map_err(|e| e.to_string())
}
