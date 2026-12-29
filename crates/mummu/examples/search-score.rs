//! Ranks a search model on questions, through the loaders any caller uses:
//! `search-score <model folder> <questions.json> [queries] [skip]`, on the
//! processor. A query is a multiple-choice question, its documents are its
//! options written out (`"<question> <option>"`) among one option statement
//! each of 20 other questions; one question in four is held out, and those
//! are ranked. The converter's judge uses the same items, so the numbers
//! compare: top-1 and the mean reciprocal rank (MRR) of the right option.
//!
//! `DUMP=<file>` writes the items instead of ranking them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use mummu::embed::{Embedder, TextKind};
use mummu::gguf::GgufFile;
use mummu::nn::ExpertPool;
use mummu::rerank::Reranker;

const DISTRACTORS: usize = 20;
const SEED: u64 = 11;

#[derive(serde::Deserialize)]
struct Question {
    q: String,
    choices: Vec<String>,
    answer: usize,
}

#[derive(Debug)]
struct Item {
    query: String,
    docs: Vec<String>,
    correct: usize,
}

struct Rng(u64);

impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    const fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The held-out items, in the judge's order.
fn items(file: &Path) -> Vec<Item> {
    let sets: BTreeMap<String, Vec<Question>> = serde_json::from_slice(&std::fs::read(file).expect("questions")).expect("questions");
    let mut seen = HashSet::new();
    let mut plain = Vec::new();
    for q in sets.into_values().flatten() {
        let stem = q.q.trim().to_owned();
        if q.choices.len() >= 2 && q.answer < q.choices.len() && seen.insert(stem.clone()) {
            plain.push((stem, q.choices.iter().map(|c| c.trim().to_owned()).collect::<Vec<_>>(), q.answer));
        }
    }
    let n = plain.len();
    let mut rng = Rng(SEED.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for i in (1..n).rev() {
        plain.swap(i, rng.below(i + 1));
    }
    let mut out = Vec::new();
    for (i, (stem, choices, correct)) in plain.iter().enumerate() {
        let mut docs: Vec<String> = choices.iter().map(|c| format!("{stem} {c}")).collect();
        let mut others = HashSet::new();
        while others.len() < DISTRACTORS.min(n - 1) {
            let j = rng.below(n);
            if j != i && others.insert(j) {
                let (s, c, _) = &plain[j];
                docs.push(format!("{s} {}", c[rng.below(c.len())]));
            }
        }
        // Every item draws from the generator, held out or not.
        if i % 4 == 3 {
            out.push(Item { query: stem.clone(), docs, correct: *correct });
        }
    }
    out
}

/// Place of the right document: behind every better one, and equal ones before it.
fn rank_of(scores: &[f32], correct: usize) -> usize {
    let c = scores[correct];
    1 + scores.iter().enumerate().filter(|&(j, &s)| j != correct && (s > c || (s == c && j < correct))).count()
}

enum Model {
    Embedder(Embedder, HashMap<String, Vec<f32>>),
    Reranker(Reranker),
}

impl Model {
    fn experts(&self) -> Option<Arc<ExpertPool>> {
        match self {
            Self::Embedder(e, _) => e.experts(),
            Self::Reranker(r) => r.experts(),
        }
    }

    async fn scores(&mut self, it: &Item, d: &burn::tensor::Device) -> Vec<f32> {
        let mut out = Vec::with_capacity(it.docs.len());
        match self {
            Self::Embedder(e, known) => {
                let q = e.embed(&it.query, TextKind::Query, None, d).await.expect("query").vector;
                for doc in &it.docs {
                    if !known.contains_key(doc) {
                        known.insert(doc.clone(), e.embed(doc, TextKind::Document, None, d).await.expect("document").vector);
                    }
                    out.push(q.iter().zip(&known[doc]).map(|(a, b)| a * b).sum());
                }
            }
            Self::Reranker(r) => {
                for doc in &it.docs {
                    out.push(r.score(&it.query, doc, None, d).await.expect("pair").0);
                }
            }
        }
        out
    }
}

/// Peak memory of this process so far, GiB, and whether it has a graphics
/// device open.
fn process() -> (f64, bool) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = status.lines().find_map(|l| l.strip_prefix("VmHWM:")?.trim().strip_suffix("kB")?.trim().parse::<f64>().ok()).unwrap_or(f64::NAN);
    let gpu = std::fs::read_dir("/proc/self/fd").into_iter().flatten().flatten().filter_map(|f| std::fs::read_link(f.path()).ok()).any(|p| p.starts_with("/dev/dri") || p.to_string_lossy().starts_with("/dev/nvidia"));
    (kib / 1_048_576.0, gpu)
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let number = |i: usize, or: usize| a.get(i).map_or(or, |v| v.parse().expect("a number"));
    let all = items(Path::new(&a[2]));
    if let Some(to) = std::env::var_os("DUMP") {
        let text: String = all.iter().map(|i| format!("{:?}\n", (&i.query, &i.docs, i.correct))).collect();
        std::fs::write(to, text).expect("dump");
        return;
    }
    let items: Vec<&Item> = all.iter().skip(number(4, 0)).take(number(3, 200)).collect();

    let device = mummu::backend::cpu_device();
    let file = Path::new(&a[1]).join("model.gguf");
    let ranks = {
        let f = GgufFile::open_sharded(&file).expect("model.gguf");
        let arch = f.architecture().unwrap_or_default();
        f.get(&format!("{arch}.pooling_type")).and_then(mummu::gguf::GgufValue::as_u64) == Some(4)
    };
    let t = Instant::now();
    let mut model = if ranks {
        Model::Reranker(Reranker::load_from_gguf(&file, &device).expect("load"))
    } else {
        Model::Embedder(Embedder::load_from_gguf(&file, &device).expect("load"), HashMap::new())
    };
    let pool = model.experts().expect("a mixture of experts");
    println!("{}: {} layers of {} experts, loaded in {:.1}s", if ranks { "reranker" } else { "embedder" }, pool.num_layers(), pool.experts_per_layer(), t.elapsed().as_secs_f32());
    drop(pool.take_hits());

    let t = Instant::now();
    let (mut first, mut mrr) = (0usize, 0.0f64);
    for (n, it) in items.iter().enumerate() {
        let scores = model.scores(it, &device).await;
        let rank = rank_of(&scores, it.correct);
        first += usize::from(rank == 1);
        mrr += 1.0 / rank as f64;
        let same = scores.iter().enumerate().filter(|&(j, s)| j != it.correct && *s == scores[it.correct]).count();
        println!("{n} rank {rank} score {} same {same} {:.0}s", scores[it.correct], t.elapsed().as_secs_f32());
    }
    let hits = pool.take_hits();
    let n = items.len().max(1) as f64;
    let (peak, gpu) = process();
    println!("top-1 {:.1}%, MRR {:.4} ({} queries), {:.0}s", 100.0 * first as f64 / n, mrr / n, items.len(), t.elapsed().as_secs_f32());
    println!("experts that ran: {} of {}, token rows {}..{}; peak memory {peak:.2} GiB; graphics device open: {gpu}", hits.iter().filter(|h| **h > 0).count(), hits.len(), hits.iter().min().unwrap_or(&0), hits.iter().max().unwrap_or(&0));
}
