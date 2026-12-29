//! How many neurons can each way of grouping them turn off, when each may turn
//! off as many as it can? Like `expert-switching`, but no part to keep is
//! given: every token turns off, in each layer, the experts that matter least,
//! for as long as what they lose together stays under `--loss` (parts in a
//! hundred of the FFN's own output, squared). How many that was is the result.
//! Changes no weights and writes no files. `BUDGET_DONE=<earlier output>` leaves
//! out the methods whose rows that output already has.
//!
//! `expert-budget <dense.gguf> <calibration text> <test text>
//! [--fit 16384] [--test 1024] [--groups 256] [--loss 1,5,20]`

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData, activation::silu};
use mummu::gguf::GgufFile;
use mummu::models::CausalLm;
use mummu::onboard::watch::{ExpertFloats, dense_floats, replacing};
use mummu::onboard::{Graph, Options, onboard_gguf};
use mummu::partition::cluster_neurons;
use mummu_bench::switching::{Alike, Core};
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

/// Neurons that ran and neurons there are, over every token and layer.
type Ran = Rc<Cell<(f64, f64)>>;

/// Which stay on: the least harmful go off for as long as their harm together
/// is at most `loss` of `all`.
fn within(harm: &[f32], all: f32, loss: f32) -> Vec<bool> {
    let mut order: Vec<usize> = (0..harm.len()).collect();
    order.sort_by(|&a, &b| harm[a].total_cmp(&harm[b]));
    let mut on = vec![true; harm.len()];
    let mut sum = 0f32;
    for i in order {
        sum += harm[i];
        if sum > loss * all {
            break;
        }
        on[i] = false;
    }
    on
}

fn note(ran: &Ran, on: usize, of: usize) {
    let (a, b) = ran.get();
    ran.set((a + f64_from_usize(on), b + f64_from_usize(of)));
}

/// The length of each row of `y`, squared.
fn lengths(y: Tensor<2>) -> Vec<f32> {
    floats(y.powi_scalar(2).sum_dim(1))
}

/// The layer with every token's least harmful experts off.
fn run_plan(l: &Layer, p: &Plan, loss: f32, x: &Tensor<2>, ran: &Ran) -> Tensor<2> {
    let device = x.device();
    let rows = x.dims()[0];
    let fire = l.fire(x);
    let all = lengths(fire.clone().matmul(l.down.clone()));
    let stand = match (&p.shares, &p.core_at) {
        (Some(s), Some(at)) => fire.clone().select(1, at.clone()).matmul(s.clone()),
        _ => fire.zeros_like(),
    };
    let lost = fire.sub(stand.clone());
    let count = p.groups.len();
    let mut harm = vec![0f32; rows * count];
    for (g, group) in p.groups.iter().enumerate() {
        let off = lengths(lost.clone().select(1, group.at.clone()).matmul(group.down.clone()));
        off.iter().enumerate().for_each(|(r, v)| harm[r * count + g] = *v);
    }
    let mut mask: Vec<f32> = Vec::with_capacity(rows * l.n);
    for r in 0..rows {
        let run = within(&harm[r * count..(r + 1) * count], all[r], loss);
        mask.extend(p.of.iter().map(|&g| if g == usize::MAX || run[g] { 1.0 } else { 0.0 }));
        note(ran, p.of.iter().filter(|&&g| g == usize::MAX || run[g]).count(), l.n);
    }
    // What is off gives its stand-in, or nothing when there is none.
    stand.add(lost.mul(matrix(mask, [rows, l.n], &device))).matmul(l.down.clone())
}

/// The same with each neuron its own expert.
fn run_neurons(l: &Layer, loss: f32, x: &Tensor<2>, ran: &Ran) -> Tensor<2> {
    let fire = l.fire(x);
    let all = lengths(fire.clone().matmul(l.down.clone()));
    let mut v = floats(fire);
    for (row, all) in v.chunks_mut(l.n).zip(all) {
        let harm: Vec<f32> = row.iter().zip(&l.out).map(|(a, o)| (a * o).powi(2)).collect();
        let on = within(&harm, all, loss);
        note(ran, on.iter().filter(|&&k| k).count(), l.n);
        row.iter_mut().zip(on).filter(|(_, k)| !k).for_each(|(a, _)| *a = 0.0);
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
    /// Any order, by this seed.
    Random(u64),
}

const GROUPINGS: [(Grouping, &str); 7] = [
    (Grouping::Random(0), "random, first shuffle"),
    (Grouping::Random(1), "random, second shuffle"),
    (Grouping::Random(2), "random, third shuffle"),
    (Grouping::Weights, "weights (Mummu's k-means)"),
    (Grouping::SplineFire, "spline, by firing"),
    (Grouping::SplineMatter, "spline, by when they matter"),
    (Grouping::Seeds, "nearest to a seed, by when they matter"),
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
        Grouping::Random(seed) => {
            let mut order = rest;
            let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * seed + 1);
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

fn plan(l: &Layer, core: &[usize], order: &[usize], size: usize, shares: Option<Vec<f32>>, device: &Device) -> Plan {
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
    let core_at = (!core.is_empty()).then(|| indices(core, device));
    let shares = shares.map(|s| matrix(s, [core.len(), l.n], device));
    Plan { shares, core_at, groups, of }
}

struct Args {
    paths: Vec<String>,
    fit: usize,
    test: usize,
    groups: Vec<usize>,
    loss: Vec<usize>,
}

fn args() -> Result<Args, String> {
    let mut a = Args { paths: Vec::new(), fit: 16384, test: 1024, groups: vec![256], loss: vec![1, 5, 20] };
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
            "--loss" => a.loss = list,
            _ => return Err(format!("no option {s}")),
        }
    }
    if a.paths.len() != 3 {
        return Err("expert-budget <dense.gguf> <calibration text> <test text> [--fit N] [--test N] [--groups a] [--loss a,b]".into());
    }
    if a.groups.contains(&0) || a.loss.iter().any(|k| !(1..100).contains(k)) {
        return Err("--groups are neurons in an expert, --loss parts in a hundred".into());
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
    let size = a.groups[0];
    // Where there is a core it is a quarter of the neurons, and what does not
    // fill an expert.
    let k = n / 4 + (n - n / 4) % size;
    let outs: Vec<&[f32]> = layers.iter().map(|l| l.out.as_slice()).collect();
    let cores = each(count, 16, |l| Core::new(&seen[l].fire, &outs[l], k));
    let shares = each(count, 8, |l| cores[l].shares(k));
    eprintln!("cores: {:.0}s", started.elapsed().as_secs_f64());

    println!("\nExperts of {size}; a core, where there is one, is {k} of {n} neurons.\n");
    println!("| Method | Loss allowed in each layer | Neurons off | Perplexity | Same first choice |\n|---|---|---|---|---|");
    let row = |what: &str, loss: usize, ran: &Ran, (ppl, same): (f64, f64)| {
        let (on, of) = ran.get();
        println!("| {what} | {loss}% | {:.1}% | {ppl:.2} | {:.1}% |", 100.0 * (1.0 - on / of), same * 100.0);
    };
    let done = std::env::var("BUDGET_DONE").ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let part = |loss: usize| f32_from_usize(loss) / 100.0;
    for &loss in &a.loss {
        let ran: Ran = Rc::new(Cell::new((0.0, 0.0)));
        let (theirs, mine) = (Rc::clone(&layers), Rc::clone(&ran));
        let got = replacing(move |at, x| Some(run_neurons(&theirs[at], part(loss), x, &mine)), || score(&g, &test, &device, &mut best, || ()));
        row("each neuron by itself", loss, &ran, got);
    }
    for (cored, folded, how) in [(false, false, "dropped"), (true, false, "a core, the rest dropped"), (true, true, "a core, the rest folded into it")] {
        for (by, name) in GROUPINGS {
            // One shuffle is enough to compare with where there is a core.
            if cored && matches!(by, Grouping::Random(1 | 2)) {
                continue;
            }
            // Measured before an earlier run was stopped: its rows are there.
            let title = format!("| {name}: {how} |");
            if done.lines().filter(|l| l.starts_with(&title)).count() >= a.loss.len() {
                continue;
            }
            let plans: Vec<Plan> = (0..count)
                .map(|l| {
                    let (core, order) = grouped(&layers[l], &seen[l], &cores[l], if cored { n / 4 } else { 0 }, size, by);
                    plan(&layers[l], &core, &order, size, folded.then(|| shares[l].clone()), &device)
                })
                .collect();
            let plans = Rc::new(plans);
            for &loss in &a.loss {
                let ran: Ran = Rc::new(Cell::new((0.0, 0.0)));
                let (theirs, these, mine) = (Rc::clone(&layers), Rc::clone(&plans), Rc::clone(&ran));
                let got = replacing(move |at, x| Some(run_plan(&theirs[at], &these[at], part(loss), x, &mine)), || score(&g, &test, &device, &mut best, || ()));
                row(&format!("{name}: {how}"), loss, &ran, got);
            }
        }
    }
    println!("\nExperts are chosen by looking at what each would have given: the best that a router could do, not what one does. A core counts as on. {} calibration tokens.", fit.len() * SEQ);
    Ok(())
}
