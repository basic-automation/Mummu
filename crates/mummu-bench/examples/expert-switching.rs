//! Can experts of a dense model be turned off without training it? Puts every
//! FFN's neurons into experts in several ways, turns off those that matter
//! least for each token (chosen by looking: the best a router could do), and
//! prints the model's perplexity, with what is off dropped and with an
//! always-on core giving its part instead (`mummu_bench::switching`). Changes
//! no weights and writes no files.
//!
//! `expert-switching <dense.gguf> <calibration text> <test text>
//! [--fit 16384] [--test 4096] [--groups 256,64] [--keep 75,50]`
//!
//! On the CPU. Memory: about 5 x (FFN width)² x 4 bytes for each layer, on top
//! of the model; 50 GB for Qwen2.5-1.5B.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData, activation::silu};
use mummu::gguf::GgufFile;
use mummu::models::CausalLm;
use mummu::onboard::watch::{ExpertFloats, dense_floats, replacing};
use mummu::onboard::{Graph, Options, onboard_gguf};
use mummu::partition::cluster_neurons;
use mummu_bench::switching::{Alike, Core, largest};
use mummu_num::{f32_from_usize, f64_from_usize};

const SEQ: usize = 512;

/// One layer: its weights as they are multiplied, and what calibration saw.
struct Layer {
    n: usize,
    width: usize,
    gate: Tensor<2>,
    up: Tensor<2>,
    /// `[n, width]`.
    down: Tensor<2>,
    floats: ExpertFloats,
    /// Lengths of the neurons' output weights.
    out: Vec<f32>,
}

/// Products over the calibration tokens.
struct Seen {
    /// Of the firing patterns.
    fire: Vec<f32>,
    /// Of how much each neuron matters, `|firing| x |output weights|`.
    matter: Vec<f32>,
    sums: Vec<f32>,
    rows: usize,
}

/// Neurons into experts, and what stands in for one that is off.
struct Plan {
    /// Neurons always on.
    core: Vec<usize>,
    /// `[core, n]`; none: what is off is dropped.
    shares: Option<Tensor<2>>,
    core_at: Option<Tensor<1, burn::tensor::Int>>,
    groups: Vec<Group>,
    /// The expert of each neuron; `usize::MAX` in the core.
    of: Vec<usize>,
}

struct Group {
    at: Tensor<1, burn::tensor::Int>,
    down: Tensor<2>,
}

#[derive(Clone, Copy, PartialEq)]
enum Pick {
    /// The best for each token.
    Token,
    /// The best for each run of [`SEQ`] tokens as a whole.
    Run,
}

fn floats<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
}

fn matrix(v: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v, dims), device)
}

fn indices(v: &[usize], device: &Device) -> Tensor<1, burn::tensor::Int> {
    let v: Vec<i32> = v.iter().map(|&i| i32::try_from(i).expect("a neuron")).collect();
    let len = v.len();
    Tensor::from_data(TensorData::new(v, [len]), device)
}

impl Layer {
    fn new(floats: ExpertFloats, device: &Device) -> Self {
        let (n, width) = (floats.neurons, floats.width);
        let mut out = vec![0f32; n];
        for row in floats.down.chunks(n) {
            out.iter_mut().zip(row).for_each(|(o, d)| *o += d * d);
        }
        out.iter_mut().for_each(|o| *o = o.sqrt());
        let side = |v: &[f32]| matrix(v.to_vec(), [n, width], device).transpose();
        let down = matrix(floats.down.clone(), [width, n], device).transpose();
        Self { n, width, gate: side(&floats.gate), up: side(&floats.up), down, floats, out }
    }

    fn fire(&self, x: &Tensor<2>) -> Tensor<2> {
        silu(x.clone().matmul(self.gate.clone())).mul(x.clone().matmul(self.up.clone()))
    }
}

/// `f` of every item, on as many threads as there are cores; `most` at once.
fn each<T: Send>(count: usize, most: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(most).min(count).max(1);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    return mine;
                }
                mine.push((i, f(i)));
            }
        };
        let hands: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        hands.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
    });
    all.sort_by_key(|a| a.0);
    all.into_iter().map(|a| a.1).collect()
}

/// What the experts that are off were going to give, and what stands in.
fn run_plan(l: &Layer, p: &Plan, on: usize, x: &Tensor<2>, pick: Pick, fixed: &mut Option<Vec<usize>>) -> Tensor<2> {
    let device = x.device();
    let rows = x.dims()[0];
    let fire = l.fire(x);
    let stand = match (&p.shares, &p.core_at) {
        (Some(s), Some(at)) => fire.clone().select(1, at.clone()).matmul(s.clone()),
        _ => fire.zeros_like(),
    };
    let lost = fire.sub(stand.clone());
    // How far the output is off, for each token and expert, with it off.
    let count = p.groups.len();
    let mut harm = vec![0f32; rows * count];
    for (g, group) in p.groups.iter().enumerate() {
        let off = floats(lost.clone().select(1, group.at.clone()).matmul(group.down.clone()).powi_scalar(2).sum_dim(1));
        off.iter().enumerate().for_each(|(r, v)| harm[r * count + g] = *v);
    }
    let mut run = vec![false; rows * count];
    if pick == Pick::Run && fixed.is_none() {
        let sum: Vec<f32> = (0..count).map(|g| harm.iter().skip(g).step_by(count).sum()).collect();
        *fixed = Some(largest(&sum, on));
    }
    for (r, row) in run.chunks_mut(count.max(1)).enumerate() {
        let these = fixed.clone().unwrap_or_else(|| largest(&harm[r * count..(r + 1) * count], on));
        these.into_iter().for_each(|g| row[g] = true);
    }
    let mask: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let run = &run[r * count..(r + 1) * count];
            p.of.iter().map(|&g| if g == usize::MAX || run[g] { 1.0 } else { 0.0 })
        })
        .collect();
    stand.add(lost.mul(matrix(mask, [rows, l.n], &device))).matmul(l.down.clone())
}

/// The `on` neurons that matter most for each token, each its own expert.
fn run_neurons(l: &Layer, on: usize, x: &Tensor<2>) -> Tensor<2> {
    let fire = l.fire(x);
    let mut v = floats(fire);
    for row in v.chunks_mut(l.n) {
        let score: Vec<f32> = row.iter().zip(&l.out).map(|(a, o)| a.abs() * o).collect();
        let mut keep = vec![false; l.n];
        largest(&score, on).into_iter().for_each(|i| keep[i] = true);
        row.iter_mut().zip(keep).filter(|(_, k)| !k).for_each(|(a, _)| *a = 0.0);
    }
    matrix(v, [x.dims()[0], l.n], &x.device()).matmul(l.down.clone())
}

/// Perplexity over `runs`, and the part of the tokens after which the model's
/// first choice is `best`'s (filled when it is empty).
fn score(g: &Graph, runs: &[Vec<u32>], device: &Device, best: &mut Vec<usize>, before: impl Fn()) -> (f64, f64) {
    let (mut nll, mut count, mut same) = (0.0f64, 0usize, 0usize);
    let known = !best.is_empty();
    for ids in runs {
        before();
        let mut cache = g.new_cache();
        let all = g.forward_rows(ids, 0, &mut cache, device);
        let logits = floats(all);
        let vocab = logits.len() / ids.len();
        for (row, &id) in logits.chunks(vocab).zip(&ids[1..]) {
            let first = (0..vocab).max_by(|&a, &b| row[a].total_cmp(&row[b])).expect("a vocabulary");
            let sum: f64 = row.iter().map(|v| f64::from(v - row[first]).exp()).sum();
            nll += sum.ln() - f64::from(row[usize::try_from(id).expect("a token")] - row[first]);
            if known { same += usize::from(best[count] == first) } else { best.push(first) }
            count += 1;
        }
    }
    let same = if known { f64_from_usize(same) / f64_from_usize(count) } else { 1.0 };
    ((nll / f64_from_usize(count)).exp(), same)
}

fn calibrate(g: &Graph, layers: &Rc<Vec<Layer>>, runs: &[Vec<u32>], device: &Device) -> Vec<Seen> {
    type Sums = Option<(Tensor<2>, Tensor<2>, Tensor<2>)>;
    let sums: Rc<RefCell<Vec<Sums>>> = Rc::new(RefCell::new((0..layers.len()).map(|_| None).collect()));
    let rows: usize = runs.iter().map(Vec::len).sum();
    let (mine, theirs) = (Rc::clone(&sums), Rc::clone(layers));
    replacing(
        move |at, x| {
            let l = &theirs[at];
            let fire = l.fire(x);
            let matter = fire.clone().abs().mul(matrix(l.out.clone(), [1, l.n], &x.device()));
            let new = (fire.clone().transpose().matmul(fire.clone()), matter.clone().transpose().matmul(matter.clone()), matter.sum_dim(0));
            let mut all = mine.borrow_mut();
            all[at] = Some(match all[at].take() {
                Some((a, b, c)) => (a.add(new.0), b.add(new.1), c.add(new.2)),
                None => new,
            });
            Some(fire.matmul(l.down.clone()))
        },
        || {
            let started = Instant::now();
            for (i, ids) in runs.iter().enumerate() {
                let mut cache = g.new_cache();
                let _ = g.forward(ids, 0, &mut cache, device).into_data();
                eprint!("\rcalibration: {} of {} runs, {:.0}s   ", i + 1, runs.len(), started.elapsed().as_secs_f64());
            }
            eprintln!();
        },
    );
    let all = std::mem::take(&mut *sums.borrow_mut());
    all.into_iter()
        .map(|s| {
            let (fire, matter, sum) = s.expect("every layer ran");
            Seen { fire: floats(fire), matter: floats(matter), sums: floats(sum), rows }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Grouping {
    Weights,
    SplineFire,
    SplineMatter,
    Seeds,
    Random,
}

const GROUPINGS: [(Grouping, &str); 5] = [
    (Grouping::Weights, "weights (Mummu's k-means)"),
    (Grouping::SplineFire, "spline, by firing"),
    (Grouping::SplineMatter, "spline, by when they matter"),
    (Grouping::Seeds, "nearest to a seed, by when they matter"),
    (Grouping::Random, "random"),
];

/// Every neuron outside the first `core` of `c`, in experts of `size`. The
/// core takes what does not fill one.
fn grouped(l: &Layer, seen: &Seen, c: &Core, core: usize, size: usize, by: Grouping) -> (Vec<usize>, Vec<usize>) {
    let core = core + (l.n - core) % size;
    let core: Vec<usize> = c.order[..core].to_vec();
    let mut rest = vec![true; l.n];
    core.iter().for_each(|&i| rest[i] = false);
    let rest: Vec<usize> = (0..l.n).filter(|&i| rest[i]).collect();
    let order = match by {
        Grouping::Weights => {
            let part = |v: &[f32]| (0..l.width).flat_map(|w| rest.iter().map(move |&i| v[i * l.width + w])).collect::<Vec<f32>>();
            let (order, _) = cluster_neurons(&part(&l.floats.gate), &part(&l.floats.up), l.width, rest.len(), rest.len() / size, 0);
            order.into_iter().map(|i| rest[i]).collect()
        }
        Grouping::SplineFire => Alike { n: l.n, gram: &seen.fire, sums: None }.along_tree(&rest),
        Grouping::SplineMatter => Alike { n: l.n, gram: &seen.matter, sums: Some((&seen.sums, seen.rows)) }.along_tree(&rest),
        Grouping::Seeds => Alike { n: l.n, gram: &seen.matter, sums: Some((&seen.sums, seen.rows)) }.by_seed(&rest, size),
        Grouping::Random => {
            let mut order = rest;
            let mut s = 0x9E37_79B9_7F4A_7C15u64;
            for i in (1..order.len()).rev() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                order.swap(i, usize::try_from(s % (i as u64 + 1)).expect("below the count"));
            }
            order
        }
    };
    (core, order)
}

fn plan(l: &Layer, core: Vec<usize>, order: &[usize], size: usize, shares: Option<Vec<f32>>, device: &Device) -> Plan {
    let mut of = vec![usize::MAX; l.n];
    let groups = order
        .chunks(size)
        .enumerate()
        .map(|(g, run)| {
            run.iter().for_each(|&i| of[i] = g);
            let at = indices(run, device);
            Group { down: l.down.clone().select(0, at.clone()), at }
        })
        .collect();
    let core_at = (!core.is_empty()).then(|| indices(&core, device));
    let shares = shares.map(|s| matrix(s, [core.len(), l.n], device));
    Plan { core, shares, core_at, groups, of }
}

struct Args {
    paths: Vec<String>,
    fit: usize,
    test: usize,
    groups: Vec<usize>,
    keep: Vec<usize>,
}

fn args() -> Result<Args, String> {
    let mut a = Args { paths: Vec::new(), fit: 16384, test: 4096, groups: vec![256, 64], keep: vec![75, 50] };
    let mut given = std::env::args().skip(1);
    while let Some(s) = given.next() {
        if !s.starts_with("--") {
            a.paths.push(s);
            continue;
        }
        let v = given.next().ok_or_else(|| format!("{s} takes a value"))?;
        let list = v.split(',').map(|v| v.trim().parse::<usize>().map_err(|e| format!("{s} {v}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        match s.as_str() {
            "--fit" => a.fit = list[0],
            "--test" => a.test = list[0],
            "--groups" => a.groups = list,
            "--keep" => a.keep = list,
            _ => return Err(format!("no option {s}")),
        }
    }
    if a.paths.len() != 3 {
        return Err("expert-switching <dense.gguf> <calibration text> <test text> [--fit N] [--test N] [--groups a,b] [--keep a,b]".into());
    }
    if a.groups.contains(&0) || a.keep.iter().any(|k| !(1..100).contains(k)) {
        return Err("--groups are neurons in an expert, --keep parts in a hundred".into());
    }
    Ok(a)
}

fn main() -> Result<(), String> {
    let a = args()?;
    let device = mummu::backend::cpu_device();
    let path = std::path::Path::new(&a.paths[0]);
    let model = onboard_gguf(path, &device, Options::default())?;
    let file = GgufFile::open_sharded(path).map_err(|e| e.to_string())?;
    let tok = match model.tokenizer {
        Some(t) => t,
        None => mummu::tokenizer::tokenizer_from_gguf(&file).map_err(|e| format!("{e:?}"))?,
    };
    let g = model.graph;
    let count = g.expert_layers().len();
    let layers: Vec<Layer> = (0..count).map(|l| Ok(Layer::new(dense_floats(&file, l)?, &device))).collect::<Result<_, String>>()?;
    let layers = Rc::new(layers);
    let first = layers.first().ok_or("the model has no dense FFN")?;
    let n = first.n;
    if layers.iter().any(|l| l.n != n) {
        return Err("the layers differ in width".into());
    }
    let read = |p: &str, most: usize| -> Result<Vec<Vec<u32>>, String> {
        let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        let ids = tok.encode(text, false).map_err(|e| format!("{p}: {e}"))?.get_ids().to_vec();
        let runs: Vec<Vec<u32>> = ids[..ids.len().min(most)].chunks_exact(SEQ).map(<[u32]>::to_vec).collect();
        if runs.is_empty() { Err(format!("{p}: fewer than {SEQ} tokens")) } else { Ok(runs) }
    };
    let (fit, test) = (read(&a.paths[1], a.fit)?, read(&a.paths[2], a.test)?);
    println!("# {}: {count} layers of {n} neurons", path.file_name().map_or_else(|| a.paths[0].clone(), |n| n.to_string_lossy().into_owned()));
    println!("\nCalibration {} tokens of {}; test {} tokens of {}, in runs of {SEQ}.\n", fit.len() * SEQ, a.paths[1], test.len() * SEQ, a.paths[2]);

    let mut best = Vec::new();
    let row = |what: &str, (ppl, same): (f64, f64)| println!("| {what} | {ppl:.2} | {:.1}% |", same * 100.0);
    println!("| What runs | Perplexity | Same first choice |\n|---|---|---|");
    row("the model", score(&g, &test, &device, &mut best, || ()));
    // The replaced FFN with everything on: must be the model, but for rounding.
    let theirs = Rc::clone(&layers);
    row("the model, its FFNs worked out here", replacing(move |at, x| Some(theirs[at].fire(x).matmul(theirs[at].down.clone())), || score(&g, &test, &device, &mut best, || ())));

    let seen = calibrate(&g, &layers, &fit, &device);
    let started = Instant::now();
    // The core is half of what may run; alone it is all of it, to see whether
    // the switching is worth anything.
    let on_of = |keep: usize| n * keep / 100;
    let largest_group = a.groups.iter().copied().max().unwrap_or(1);
    let most = a.keep.iter().map(|&k| if k <= 50 { on_of(k) } else { on_of(k) / 2 }).max().unwrap_or(0) + largest_group;
    // Shared between threads: what is needed of each layer without its tensors.
    let outs: Vec<&[f32]> = layers.iter().map(|l| l.out.as_slice()).collect();
    let cores = each(count, 16, |l| Core::new(&seen[l].fire, &outs[l], most));
    eprintln!("cores: {:.0}s", started.elapsed().as_secs_f64());

    for &keep in &a.keep {
        let on = on_of(keep);
        println!("| **{keep}% of the neurons on** | | |");
        let theirs = Rc::clone(&layers);
        row("the best neurons, one by one", replacing(move |at, x| Some(run_neurons(&theirs[at], on, x)), || score(&g, &test, &device, &mut best, || ())));
        let run = |what: &str, plans: Vec<Plan>, size: usize, pick: Pick, best: &mut Vec<usize>| {
            let theirs = Rc::clone(&layers);
            let fixed: Rc<RefCell<Vec<Option<Vec<usize>>>>> = Rc::new(RefCell::new(vec![None; count]));
            let mine = Rc::clone(&fixed);
            let of_run = replacing(
                move |at, x| {
                    let groups = (on - plans[at].core.len().min(on)) / size;
                    Some(run_plan(&theirs[at], &plans[at], groups, x, pick, &mut mine.borrow_mut()[at]))
                },
                || score(&g, &test, &device, best, || fixed.borrow_mut().iter_mut().for_each(|f| *f = None)),
            );
            row(what, of_run);
        };
        if keep <= 50 {
            let shares = each(count, 8, |l| cores[l].shares(on));
            let plans = shares
                .into_iter()
                .enumerate()
                .map(|(l, s)| Plan { groups: Vec::new(), of: (0..n).map(|i| if cores[l].order[..on].contains(&i) { usize::MAX } else { 0 }).collect(), ..plan(&layers[l], cores[l].order[..on].to_vec(), &[], 1, Some(s), &device) })
                .collect::<Vec<_>>();
            let theirs = Rc::clone(&layers);
            let alone = move |at: usize, x: &Tensor<2>| {
                let p: &Plan = &plans[at];
                let l = &theirs[at];
                let core = l.fire(x).select(1, p.core_at.clone()?);
                Some(core.matmul(p.shares.clone()?).matmul(l.down.clone()))
            };
            row("a core alone, folded, nothing switched", replacing(alone, || score(&g, &test, &device, &mut best, || ())));
        }
        for &size in &a.groups {
            for (by, name) in GROUPINGS {
                let plans = (0..count)
                    .map(|l| {
                        let (core, order) = grouped(&layers[l], &seen[l], &cores[l], 0, size, by);
                        plan(&layers[l], core, &order, size, None, &device)
                    })
                    .collect();
                run(&format!("experts of {size}, {name}: dropped"), plans, size, Pick::Token, &mut best);
            }
            let k = on / 2 + (n - on / 2) % size;
            let shares = each(count, 8, |l| cores[l].shares(k));
            for (by, name) in GROUPINGS {
                let made = |folded: bool| -> Vec<Plan> {
                    (0..count)
                        .map(|l| {
                            let (core, order) = grouped(&layers[l], &seen[l], &cores[l], on / 2, size, by);
                            plan(&layers[l], core, &order, size, folded.then(|| shares[l].clone()), &device)
                        })
                        .collect()
                };
                if by == Grouping::SplineMatter {
                    run(&format!("experts of {size}, {name}, and a core: dropped"), made(false), size, Pick::Token, &mut best);
                    run(&format!("experts of {size}, {name}, and a core: folded, chosen once a run"), made(true), size, Pick::Run, &mut best);
                }
                run(&format!("experts of {size}, {name}, and a core: folded"), made(true), size, Pick::Token, &mut best);
            }
        }
    }
    println!("\nExperts are chosen by looking at what each would have given: the best that a router could do, not what one does. A core counts as on. Folding costs the core's shares on top, which the neurons on do not show. {} calibration tokens for a core of up to {most} neurons.", f32_from_usize(fit.len() * SEQ));
    Ok(())
}
