//! Search models judged by ranking on questions (never cosine agreement): a
//! retrieval set built from multiple-choice questions, where the query is the
//! question and the documents are its options written out as statements
//! (`"<question> <option>"`) among option statements of other questions. The
//! measure is how often the right option comes first (top-1) and the mean
//! reciprocal rank of the right option (MRR), for embedders by cosine and for
//! rerankers by their score. The same ranking gives the conversion its
//! gradients: the log-softmax of the right document's score among the query's
//! candidates ([`objective`]).
//!
//! Three kinds of model, all through the same tracing and split:
//! - [`Kind::Encoder`]: a BERT-class sentence embedder ([`super::encoder`]),
//!   pooled as its `1_Pooling` says (mean for MiniLM).
//! - [`Kind::Embedder`]: a Qwen3 decoder embedder ([`super::teacher`]),
//!   final norm, last token.
//! - [`Kind::Reranker`]: a Qwen3 causal LM asked yes or no
//!   ([`crate::rerank`]'s prompt and tokens), scored `logit(yes) - logit(no)`.
//!
//! Prompts, pooling and the yes/no tokens follow [`crate::embed`] and
//! [`crate::rerank`] exactly; those modules are only read here.

use std::collections::HashMap;
use std::path::Path;

pub mod v3;
pub mod write;

use burn::tensor::{Int, Tensor, TensorData};
use serde_json::Value;
use tokenizers::Tokenizer;

use super::encoder::{Encoder, Routed, pool};
use super::teacher::Teacher;
use super::trace::{Objective, Traced, trace_with};
use super::util::{Rng, host};
use crate::embed::{MAX_EMBED_TOKENS, Pooling, SentenceConfig};

/// One query of the retrieval set.
#[derive(Debug, Clone)]
pub struct Item {
    pub query: String,
    /// Its own options as statements first, then the distractors.
    pub docs: Vec<String>,
    /// The right document.
    pub correct: usize,
    /// How many of `docs` are its own options.
    pub own: usize,
    /// Its question's place in the set.
    pub question: usize,
    /// Held out: never traced for fitting, the questions judged on.
    pub held: bool,
}

/// The retrieval set of the questions file (`{"set": [{"q", "choices",
/// "answer"}]}`): every distinct question once, in an order shuffled by
/// `seed`, one in four held out; each with its own options and one option
/// statement from each of `distractors` other questions.
///
/// # Errors
/// The file cannot be read.
pub fn items(questions: &Path, distractors: usize, seed: u64) -> Result<Vec<Item>, String> {
    let sets = super::judge::read_sets(questions)?;
    let mut seen = std::collections::HashSet::new();
    let mut qs = Vec::new();
    for q in sets.into_values().flatten() {
        let stem = q.q.trim().to_string();
        if q.choices.len() >= 2 && q.answer < q.choices.len() && seen.insert(stem.clone()) {
            qs.push((stem, q.choices.iter().map(|c| c.trim().to_string()).collect::<Vec<_>>(), q.answer));
        }
    }
    let mut rng = Rng::new(seed);
    let order = rng.order(qs.len());
    let qs: Vec<_> = order.into_iter().map(|i| qs[i].clone()).collect();
    let n = qs.len();
    let statement = |stem: &str, option: &str| format!("{stem} {option}");
    let mut out = Vec::with_capacity(n);
    for (i, (stem, choices, answer)) in qs.iter().enumerate() {
        let mut docs: Vec<String> = choices.iter().map(|c| statement(stem, c)).collect();
        let own = docs.len();
        let mut others = std::collections::HashSet::new();
        while others.len() < distractors.min(n - 1) {
            let j = (rng.next() % n as u64) as usize;
            if j != i && others.insert(j) {
                let (s, c, _) = &qs[j];
                docs.push(statement(s, &c[(rng.next() % c.len() as u64) as usize]));
            }
        }
        out.push(Item { query: stem.clone(), docs, correct: *answer, own, question: i, held: i % 4 == 3 });
    }
    Ok(out)
}

/// Place of the right document (1 first): ahead of it every document scored
/// higher, and those scored the same that come before it.
#[must_use]
pub fn rank_of(scores: &[f32], correct: usize) -> usize {
    let c = scores[correct];
    1 + scores.iter().enumerate().filter(|&(j, &s)| j != correct && (s > c || (s == c && j < correct))).count()
}

/// Top-1 accuracy and mean reciprocal rank.
#[derive(Debug, Clone, Copy, Default)]
pub struct Metrics {
    pub top1: f64,
    pub mrr: f64,
    pub n: usize,
}

impl std::fmt::Display for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "top-1 {:.1}%, MRR {:.4} ({} queries)", 100.0 * self.top1, self.mrr, self.n)
    }
}

/// The metrics of `scores` (one list per item) against each item's right document.
#[must_use]
pub fn metrics(items: &[Item], scores: &[Vec<f32>]) -> Metrics {
    let n = scores.len();
    let ranks: Vec<usize> = items.iter().zip(scores).map(|(it, s)| rank_of(s, it.correct)).collect();
    Metrics {
        top1: ranks.iter().filter(|&&r| r == 1).count() as f64 / n.max(1) as f64,
        mrr: ranks.iter().map(|&r| 1.0 / r as f64).sum::<f64>() / n.max(1) as f64,
        n,
    }
}

/// The ranking objective of one query: the log-softmax of the right
/// document's score (times `scale`) among the query's candidates, and its
/// gradient by every score.
#[must_use]
pub fn objective(scores: &[f32], correct: usize, scale: f32) -> (f32, Vec<f32>) {
    let m = scores.iter().map(|s| s * scale).fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = scores.iter().map(|s| (s * scale - m).exp()).sum();
    let lp = scores[correct] * scale - m - z.ln();
    let g = scores.iter().enumerate().map(|(j, s)| scale * (f32::from(u8::from(j == correct)) - (s * scale - m).exp() / z)).collect();
    (lp, g)
}

/// Cosines are scaled by this in the objective (a temperature of 0.05, as
/// contrastive training of embedders uses); a reranker's logits as they are.
pub const COSINE_SCALE: f32 = 20.0;

/// What kind of search model a checkpoint is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Encoder,
    Embedder,
    Reranker,
}

/// The kind of the checkpoint in `dir` (`KIND=encoder|embedder|reranker` overrides):
/// a BERT-class `model_type` is an encoder; a Qwen3 one a reranker when it
/// ships `1_LogitScore` or a chat template asking the reranker's question,
/// else an embedder.
///
/// # Errors
/// No `config.json`, or a family this does not convert.
pub fn kind(dir: &Path) -> Result<Kind, String> {
    if let Ok(k) = std::env::var("KIND") {
        return match k.as_str() {
            "encoder" => Ok(Kind::Encoder),
            "embedder" => Ok(Kind::Embedder),
            "reranker" => Ok(Kind::Reranker),
            o => Err(format!("KIND={o}: encoder, embedder or reranker")),
        };
    }
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| format!("{}: {e}", dir.display()))?).map_err(|e| e.to_string())?;
    match c.get("model_type").and_then(Value::as_str).unwrap_or_default() {
        "bert" | "roberta" | "xlm-roberta" => Ok(Kind::Encoder),
        "qwen3" => {
            let template = std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap_or_default() + &std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap_or_default();
            if dir.join("1_LogitScore").is_dir() || template.contains("Judge whether the Document meets the requirements") {
                Ok(Kind::Reranker)
            } else {
                Ok(Kind::Embedder)
            }
        }
        o => Err(format!("{}: model_type {o:?} is not a search model this converts", dir.display())),
    }
}

/// The reranker's prompt for one pair split at the document's end, as the
/// runtime renders it ([`crate::rerank::prompt`], byte for byte): what stands
/// before the document's end, and what follows it.
fn rerank_parts(instruction: &str, q: &str, d: &str) -> (String, String) {
    const MARK: &str = "\u{0}document\u{0}";
    let whole = crate::rerank::prompt(instruction, q, MARK);
    let at = whole.find(MARK).expect("the prompt holds the document");
    (format!("{}{d}", &whole[..at]), whole[at + MARK.len()..].to_owned())
}

/// How texts become token ids, as the runtime's embedder or reranker makes them.
pub enum Texts {
    /// [`crate::embed::Embedder`]: the checkpoint's prompt for a query or a
    /// document, special tokens added, cut at its longest input.
    Embed { tok: Tokenizer, query_prompt: String, doc_prompt: String, pooling: Pooling, max: usize },
    /// [`crate::rerank::Reranker`]: system turn, body, open answer; yes and no.
    Pair { tok: Tokenizer, instruction: String, yes: u32, no: u32, max: usize },
}

impl Texts {
    /// # Errors
    /// The tokenizer or the sentence-transformers files cannot be read.
    pub fn open(dir: &Path, kind: Kind) -> Result<Self, String> {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let positions = c.get("max_position_embeddings").and_then(Value::as_u64).map_or(MAX_EMBED_TOKENS, |v| v as usize);
        match kind {
            Kind::Encoder | Kind::Embedder => {
                let s = SentenceConfig::from_dir(dir).map_err(|e| e.to_string())?;
                let pooling = s.pooling.unwrap_or(if kind == Kind::Embedder { Pooling::LastToken } else { Pooling::Mean });
                let max = s.max_seq_length.unwrap_or(positions).min(positions).clamp(1, MAX_EMBED_TOKENS);
                let mut tok = tok;
                tok.with_truncation(Some(tokenizers::TruncationParams { max_length: max, ..Default::default() })).map_err(|e| e.to_string())?;
                tok.with_padding(None);
                Ok(Self::Embed { tok, query_prompt: s.query_prompt().unwrap_or("").to_string(), doc_prompt: s.document_prompt().unwrap_or("").to_string(), pooling, max })
            }
            Kind::Reranker => {
                let id = |w: &str| tok.token_to_id(w).ok_or_else(|| format!("the tokenizer has no {w:?} token"));
                let (yes, no) = (id("yes")?, id("no")?);
                let instruction = std::fs::read(dir.join("config_sentence_transformers.json"))
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .and_then(|v| v.get("prompts")?.get("query")?.as_str().map(str::to_owned))
                    .unwrap_or_else(|| crate::rerank::DEFAULT_INSTRUCTION.to_owned());
                let max = positions.min(crate::rerank::MAX_RERANK_TOKENS);
                Ok(Self::Pair { tok, instruction, yes, no, max })
            }
        }
    }

    fn embed_ids(&self, text: &str, query: bool) -> Vec<i32> {
        let Self::Embed { tok, query_prompt, doc_prompt, .. } = self else { panic!("not an embedder") };
        let p = if query { query_prompt } else { doc_prompt };
        tok.encode(format!("{p}{text}"), true).expect("tokenize").get_ids().iter().map(|&i| i as i32).collect()
    }

    /// Token ids of a query.
    #[must_use]
    pub fn query_ids(&self, q: &str) -> Vec<i32> {
        self.embed_ids(q, true)
    }

    /// Token ids of a document.
    #[must_use]
    pub fn doc_ids(&self, d: &str) -> Vec<i32> {
        self.embed_ids(d, false)
    }

    /// Token ids of a (query, document) pair, as the runtime's
    /// `Reranker::prompt_ids` makes them: the whole prompt when it fits, else
    /// what stands before the document's end cut and what follows it kept.
    #[must_use]
    pub fn pair_ids(&self, q: &str, d: &str) -> Vec<i32> {
        let Self::Pair { tok, instruction, max, .. } = self else { panic!("not a reranker") };
        let enc = |t: &str| tok.encode(t, false).expect("tokenize").get_ids().to_vec();
        let (head, tail) = rerank_parts(instruction, q, d);
        let mut ids = enc(&format!("{head}{tail}"));
        if ids.len() > *max {
            let tail = enc(&tail);
            ids = enc(&head);
            ids.truncate(max.saturating_sub(tail.len()).max(1));
            ids.extend(tail);
        }
        ids.into_iter().map(|i| i as i32).collect()
    }
}

/// A search model, whole: an encoder or a Qwen3 trunk, with its texts.
pub struct Ranker {
    pub kind: Kind,
    pub texts: Texts,
    pub encoder: Option<Encoder>,
    pub decoder: Option<Teacher>,
}

/// A converted model's feed-forward parts, to run in place of the whole ones.
pub enum Converted<'a> {
    /// A file [`super::encoder::write`] wrote, with `k` experts a token.
    Encoder(&'a Routed, usize),
    /// A split Qwen3 trunk.
    Decoder(&'a super::train::Moe),
}

fn ids_tensor(ids: &[i32], device: &burn::tensor::Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.iter().map(|&i| i64::from(i)).collect::<Vec<_>>(), [1, ids.len()]), device)
}

impl Ranker {
    /// The checkpoint in `dir`, its kind found by [`kind`]; opened through
    /// [`crate::onboard::hf`], never the runtime's loader.
    ///
    /// # Errors
    /// The checkpoint cannot be read.
    pub fn open(dir: &Path, device: &burn::tensor::Device) -> Result<Self, String> {
        let kind = kind(dir)?;
        let texts = Texts::open(dir, kind)?;
        let (encoder, decoder) = match kind {
            Kind::Encoder => (Some(Encoder::open(dir, device)?), None),
            _ => {
                let f = crate::onboard::hf::open_dense_source(dir).map_err(|e| e.to_string())?;
                (None, Some(Teacher::open(&f, device)?))
            }
        };
        Ok(Self { kind, texts, encoder, decoder })
    }

    /// Neurons of each feed-forward layer.
    #[must_use]
    pub fn inter(&self) -> usize {
        self.encoder.as_ref().map_or_else(|| self.decoder.as_ref().unwrap().inter, |e| e.inter)
    }

    /// The feed-forward activation, for the split.
    #[must_use]
    pub fn act(&self) -> super::teacher::Act {
        self.decoder.as_ref().map_or(super::teacher::Act::Gelu, |d| d.act)
    }

    /// The final state of `ids`, whole or converted.
    fn state(&self, ids: &[i32], conv: Option<&Converted>) -> Tensor<3> {
        match (&self.encoder, &self.decoder, conv) {
            (Some(e), _, None) => e.body(&ids_tensor(ids, &e.device), &mut ()),
            (Some(e), _, Some(Converted::Encoder(r, k))) => e.routed_body(&ids_tensor(ids, &e.device), r, *k),
            (_, Some(d), None) => d.body(&ids_tensor(ids, &d.device), &mut ()),
            (_, Some(d), Some(Converted::Decoder(moe))) => super::train::split_body(d, moe, ids),
            _ => panic!("a converted model of another kind"),
        }
    }

    /// The unit vector of a final state (an embedder's output, normalized: cosine ranking).
    fn vector_of(&self, x: Tensor<3>) -> Tensor<2> {
        let Texts::Embed { pooling, .. } = &self.texts else { panic!("not an embedder") };
        unit(self.decoder.as_ref(), *pooling, x)
    }

    /// `logit(yes) - logit(no)` at the last position of a final state.
    fn yes_no(&self, x: Tensor<3>) -> Tensor<1> {
        let Texts::Pair { yes, no, .. } = &self.texts else { panic!("not a reranker") };
        score(self.decoder.as_ref().expect("a reranker is a decoder"), (*yes, *no), x)
    }

    /// Every item's query vector, and every document's (embedders).
    fn vectors(&self, items: &[Item], conv: Option<&Converted>) -> (Vec<Vec<f32>>, HashMap<String, Vec<f32>>) {
        let mut docs: HashMap<String, Vec<f32>> = HashMap::new();
        let mut qs = Vec::with_capacity(items.len());
        for it in items {
            qs.push(host(self.vector_of(self.state(&self.texts.query_ids(&it.query), conv))));
            for d in &it.docs {
                if !docs.contains_key(d) {
                    let v = host(self.vector_of(self.state(&self.texts.doc_ids(d), conv)));
                    docs.insert(d.clone(), v);
                }
            }
        }
        (qs, docs)
    }

    /// Every item's document scores, whole (`conv` none) or converted.
    pub fn scores(&self, items: &[Item], conv: Option<&Converted>) -> Vec<Vec<f32>> {
        match self.kind {
            Kind::Reranker => items.iter().map(|it| it.docs.iter().map(|d| host(self.yes_no(self.state(&self.texts.pair_ids(&it.query, d), conv)))[0]).collect()).collect(),
            _ => {
                let (qs, docs) = self.vectors(items, conv);
                items.iter().zip(&qs).map(|(it, q)| it.docs.iter().map(|d| q.iter().zip(&docs[d]).map(|(a, b)| a * b).sum()).collect()).collect()
            }
        }
    }

    /// The texts a converted router is fitted on: every item's query and own documents (embedders) or pairs (rerankers).
    #[must_use]
    pub fn texts_of(&self, items: &[Item]) -> Vec<Vec<i32>> {
        let mut v = Vec::new();
        for it in items {
            match self.kind {
                Kind::Reranker => v.extend(it.docs[..it.own].iter().map(|d| self.texts.pair_ids(&it.query, d))),
                _ => {
                    v.push(self.texts.query_ids(&it.query));
                    v.extend(it.docs[..it.own].iter().map(|d| self.texts.doc_ids(d)));
                }
            }
        }
        v
    }

    /// The tracing of [`super::split_traced`] on `items`: a column is a token
    /// of a query or of one of its own documents (an embedder), or of a
    /// (query, own document) pair (a reranker); `at` of each. Gradients are
    /// the ranking objective's ([`objective`]), each text's share: by its
    /// unit vector (embedders; the other vectors held) or by its score
    /// (rerankers; all candidates scored to normalize). Held-out items'
    /// texts are only judged on.
    #[must_use]
    pub fn trace(&self, items: &[Item], at: usize, seed: u64) -> Traced {
        let t0 = std::time::Instant::now();
        let vecs = (self.kind != Kind::Reranker).then(|| self.vectors(items, None));
        let scores = match &vecs {
            Some((qs, docs)) => items.iter().zip(qs).map(|(it, q)| it.docs.iter().map(|d| q.iter().zip(&docs[d]).map(|(a, b)| a * b).sum()).collect()).collect(),
            None => self.scores(items, None),
        };
        eprintln!("scored {} queries whole in {:.0}s: {}", items.len(), t0.elapsed().as_secs_f32(), metrics(items, &scores));
        if let Some(d) = &self.decoder {
            crate::backend::return_memory(&d.device);
        }
        let mut passages = Vec::new();
        let mut held = Vec::new();
        // Per passage: the gradient of the objective by its unit vector, or by its score.
        let mut gvec: Vec<Vec<f32>> = Vec::new();
        for (n, (it, s)) in items.iter().zip(&scores).enumerate() {
            match self.kind {
                Kind::Reranker => {
                    let (_, g) = objective(s, it.correct, 1.0);
                    for (j, d) in it.docs[..it.own].iter().enumerate() {
                        passages.push(self.texts.pair_ids(&it.query, d));
                        gvec.push(vec![g[j]]);
                        held.push(it.held);
                    }
                }
                _ => {
                    let (_, g) = objective(s, it.correct, COSINE_SCALE);
                    let (qs, docs) = vecs.as_ref().expect("vectors of an embedder");
                    let q = &qs[n];
                    let ds: Vec<&Vec<f32>> = it.docs.iter().map(|d| &docs[d]).collect();
                    let w = q.len();
                    let gq: Vec<f32> = (0..w).map(|c| ds.iter().zip(&g).map(|(d, gj)| gj * d[c]).sum()).collect();
                    passages.push(self.texts.query_ids(&it.query));
                    gvec.push(gq);
                    held.push(it.held);
                    for (j, d) in it.docs[..it.own].iter().enumerate() {
                        passages.push(self.texts.doc_ids(d));
                        gvec.push(q.iter().map(|v| v * g[j]).collect());
                        held.push(it.held);
                    }
                }
            }
        }
        let pooling = match &self.texts {
            Texts::Embed { pooling, .. } => Some(*pooling),
            Texts::Pair { .. } => None,
        };
        let yes_no = match &self.texts {
            Texts::Pair { yes, no, .. } => Some((*yes, *no)),
            Texts::Embed { .. } => None,
        };
        let t = match (&self.encoder, &self.decoder) {
            (Some(e), _) => {
                let ad = e.on_autodiff();
                let f = readout(None, pooling, yes_no, &gvec);
                trace_with(e, Some(&ad), &passages, at, seed, &Objective::Readout(&f), Some(&held))
            }
            (_, Some(d)) => {
                let ad = d.on_autodiff();
                let f = readout(Some(&ad), pooling, yes_no, &gvec);
                trace_with(d, Some(&ad), &passages, at, seed, &Objective::Readout(&f), Some(&held))
            }
            _ => unreachable!("a ranker has a trunk"),
        };
        eprintln!("traced {} texts ({} held out), {} layers x {} neurons, {} tokens fitted, {} held out, {:.0}s", passages.len(), held.iter().filter(|&&h| h).count(), t.layers, t.inter, t.fit_tokens, t.held_tokens, t0.elapsed().as_secs_f32());
        t
    }
}

/// What a converted Qwen3 search model's file says of its use, in the
/// loader's names ("Names a converted search model's GGUF needs"), beside
/// the network, its experts and the tokenizer: for an embedder its pooling
/// (`qwen3.pooling_type`, 3 last token unless `1_Pooling` says otherwise),
/// normalization, prompts and longest input; for a reranker pooling 4, the
/// labels `["yes", "no"]`, the whole prompt with `{query}` and `{document}`
/// (`tokenizer.chat_template.rerank`, the bytes [`crate::rerank::prompt`]
/// renders) and its task (`search.instruction`). The reranker's
/// `cls.output.weight` is [`yes_no_rows`].
///
/// # Errors
/// The checkpoint's files cannot be read.
pub fn search_meta(dir: &Path, kind: Kind) -> Result<Vec<(String, crate::gguf::GgufValue)>, String> {
    use crate::gguf::GgufValue;
    let arch = "qwen3";
    match Texts::open(dir, kind)? {
        Texts::Embed { query_prompt, doc_prompt, pooling, max, .. } => {
            let s = SentenceConfig::from_dir(dir).map_err(|e| e.to_string())?;
            let p = match pooling {
                Pooling::Mean => 1,
                Pooling::Cls => 2,
                Pooling::LastToken => 3,
            };
            let mut v = vec![(format!("{arch}.pooling_type"), GgufValue::U32(p)), ("search.normalize".into(), GgufValue::Bool(s.normalize.unwrap_or(true)))];
            // Only what the checkpoint says (sentence-transformers' max_seq_length); else the loader's own bound stands.
            if let Some(m) = s.max_seq_length {
                v.push(("search.max_tokens".into(), GgufValue::U32(m.min(max) as u32)));
            }
            if !query_prompt.is_empty() {
                v.push(("search.prompt.query".into(), GgufValue::Str(query_prompt)));
            }
            if !doc_prompt.is_empty() {
                v.push(("search.prompt.document".into(), GgufValue::Str(doc_prompt)));
            }
            Ok(v)
        }
        Texts::Pair { instruction, .. } => Ok(vec![
            (format!("{arch}.pooling_type"), GgufValue::U32(4)),
            (format!("{arch}.classifier.output_labels"), GgufValue::Array(vec![GgufValue::Str("yes".into()), GgufValue::Str("no".into())])),
            ("tokenizer.chat_template.rerank".into(), GgufValue::Str(crate::rerank::prompt(&instruction, "{query}", "{document}"))),
            ("search.instruction".into(), GgufValue::Str(instruction)),
        ]),
    }
}

/// A reranker's `cls.output.weight`: the `yes` row then the `no` row of its
/// head (of the token table when tied), `[2, width]`.
///
/// # Panics
/// `r` is not a reranker.
#[must_use]
pub fn yes_no_rows(r: &Ranker) -> Vec<f32> {
    let Texts::Pair { yes, no, .. } = &r.texts else { panic!("not a reranker") };
    let d = r.decoder.as_ref().expect("a reranker is a decoder");
    host(d.head_weight().select(0, Tensor::<1, Int>::from_data(TensorData::new(vec![i64::from(*yes), i64::from(*no)], [2]), &d.device)))
}

/// The unit vector of a final state: a decoder's last norm first, then the pooling.
fn unit(decoder: Option<&Teacher>, pooling: Pooling, x: Tensor<3>) -> Tensor<2> {
    match decoder {
        Some(d) => pool(d.final_norm(x), pooling, true),
        None => pool(x, pooling, true),
    }
}

/// `logit(yes) - logit(no)` at the last position of a final state.
fn score(d: &Teacher, (yes, no): (u32, u32), x: Tensor<3>) -> Tensor<1> {
    let [_, t, w] = x.dims();
    let l = d.head_rows(x.slice([0..1, t - 1..t, 0..w]), &[i64::from(yes), i64::from(no)]).reshape([2]);
    l.clone().slice([0..1]) - l.slice([1..2])
}

/// Passage `i`'s share of the ranking objective from its final state (on the
/// autodiff device, `decoder` the autodiff copy): its unit vector against
/// the objective's gradient by it, or its score times the gradient by it.
fn readout<'a>(decoder: Option<&'a Teacher>, pooling: Option<Pooling>, yes_no: Option<(u32, u32)>, gvec: &'a [Vec<f32>]) -> impl Fn(usize, Tensor<3>) -> Tensor<1> + 'a {
    move |i, x| {
        let g = &gvec[i];
        match (pooling, yes_no) {
            (_, Some(yn)) => score(decoder.expect("a reranker is a decoder"), yn, x) * f64::from(g[0]),
            (Some(p), None) => {
                let gv = Tensor::<2>::from_data(TensorData::new(g.clone(), [1, g.len()]), &x.device());
                (unit(decoder, p, x) * gv).sum()
            }
            (None, None) => unreachable!("texts are an embedder's or a reranker's"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::trace::Body;

    /// A tiny random Qwen3 checkpoint (normed queries and keys, grouped key heads, tied head).
    fn tiny_qwen3(dir: &Path) {
        let (vocab, width, inter, layers, heads, kv, hd) = (40, 32, 24, 2, 2, 1, 8);
        let mut rng = Rng::new(5);
        let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut put = |name: String, dims: Vec<usize>, scale: f32, base: f32| {
            let n: usize = dims.iter().product();
            ts.push((name, dims, (0..n).map(|_| base + ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()));
        };
        put("model.embed_tokens.weight".into(), vec![vocab, width], 1.0, 0.0);
        for l in 0..layers {
            let p = format!("model.layers.{l}");
            put(format!("{p}.input_layernorm.weight"), vec![width], 0.1, 1.0);
            put(format!("{p}.self_attn.q_proj.weight"), vec![heads * hd, width], 0.4, 0.0);
            put(format!("{p}.self_attn.k_proj.weight"), vec![kv * hd, width], 0.4, 0.0);
            put(format!("{p}.self_attn.v_proj.weight"), vec![kv * hd, width], 0.4, 0.0);
            put(format!("{p}.self_attn.o_proj.weight"), vec![width, heads * hd], 0.4, 0.0);
            put(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.1, 1.0);
            put(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.1, 1.0);
            put(format!("{p}.post_attention_layernorm.weight"), vec![width], 0.1, 1.0);
            put(format!("{p}.mlp.gate_proj.weight"), vec![inter, width], 0.4, 0.0);
            put(format!("{p}.mlp.up_proj.weight"), vec![inter, width], 0.4, 0.0);
            put(format!("{p}.mlp.down_proj.weight"), vec![width, inter], 0.3, 0.0);
        }
        put("model.norm.weight".into(), vec![width], 0.1, 1.0);
        let config = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": width,
            "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv,
            "head_dim": hd, "intermediate_size": inter, "max_position_embeddings": 64, "vocab_size": vocab,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true, "hidden_act": "silu"
        });
        crate::convert::encoder::checkpoint(dir, &config, &ts);
    }

    /// What `open_dense_source` reads of a dense checkpoint is refused by the
    /// runtime's own ways in from an open file: it describes no model to run.
    #[test]
    fn a_dense_source_does_not_slip_into_the_runtime() {
        let root = std::env::temp_dir().join(format!("mummu-rank-dense-{}", std::process::id()));
        tiny_qwen3(&root.join("src"));
        let f = crate::onboard::hf::open_dense_source(&root.join("src")).unwrap();
        crate::convert::encoder::tests::refused_by_the_runtime(&f);
        crate::convert::encoder::tests::refused_by_the_runtime_from_disk(&root.join("src"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A Qwen3 file every expert on gives the checkpoint back bit for bit, and runs as the whole model.
    #[test]
    fn qwen3_all_on_file_is_the_checkpoint() {
        let root = std::env::temp_dir().join(format!("mummu-rank-write-{}", std::process::id()));
        let dev = crate::backend::cpu_device();
        tiny_qwen3(&root.join("src"));
        let f = crate::onboard::hf::open_dense_source(&root.join("src")).unwrap();
        let group: Vec<Vec<i32>> = (0..2).map(|l| (0..24).map(|j| match (j * 7 + l * 3) % 8 { 0 => -1, 1 | 2 => 0, 3 => 1, 4..=6 => 2, _ => 3 }).collect()).collect();
        let file = root.join("out/model.gguf");
        write::write_file(&f, &group, 4, &[], Vec::new(), &file).unwrap();
        let back = crate::gguf::GgufFile::open(&file).unwrap();
        let (d, g) = write::dense_from_file(&back).unwrap();
        assert_eq!(g, group);
        assert!(matches!(back.get("qwen3.expert_selection_only"), Some(crate::gguf::GgufValue::Bool(true))), "selection only");
        for t in &f.tensors {
            let want = f.read_tensor_f32(&t.name).unwrap();
            let got = d.get(&t.name).map(|(_, v)| v.clone()).unwrap_or_else(|| back.read_tensor_f32(&t.name).unwrap());
            assert_eq!(got.len(), want.len(), "{}", t.name);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{} differs", t.name);
        }
        for l in 0..2 {
            let t = |n: &str| back.tensor(&format!("blk.{l}.{n}.weight")).unwrap().clone();
            assert_eq!(t("ffn_gate_exps").dtype, f.tensor(&format!("blk.{l}.ffn_gate.weight")).unwrap().dtype, "the source's type");
            let core = group[l].iter().filter(|&&e| e < 0).count() as u64;
            assert_eq!(t("ffn_down_exps").dims, vec![24 - core, 32], "experts end to end, no padding");
            let r = back.read_tensor_f32(&format!("blk.{l}.ffn_gate_inp.weight")).unwrap();
            assert!(r.chunks_exact(32).skip(1).any(|row| row != &r[..32]), "the router can choose");
        }
        let whole = Teacher::open(&f, &dev).unwrap();
        let m = Teacher::open_over(&back, Some(&d), &dev).unwrap();
        let moe = crate::convert::train::Moe::new(&m, &g, 4, 4, 1);
        let ids = [1, 7, 3, 9, 4, 2, 30];
        let a = host(whole.body(&ids_tensor(&ids, &dev), &mut ()));
        let c = host(m.body(&ids_tensor(&ids, &dev), &mut ()));
        let b = host(crate::convert::train::split_body(&m, &moe, &ids));
        let near = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        assert!(a.iter().zip(&c).all(|(x, y)| x.to_bits() == y.to_bits()), "the file's dense model is whole");
        // Every expert on, summed plainly, is the file's dense model.
        assert!(near(&c, &b) < 1e-4, "every expert on differs from the file's dense model by {}", near(&c, &b));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The ranking gradients reach every layer's neurons, through a Qwen3
    /// trunk (scores and pooled vectors) and through an encoder.
    #[test]
    fn ranking_gradients_reach_every_layer() {
        let root = std::env::temp_dir().join(format!("mummu-rank-test-{}", std::process::id()));
        let dev = crate::backend::cpu_device();
        let passages = vec![vec![1, 7, 3, 9, 4, 2], vec![5, 6, 8, 2, 11, 12, 13, 3], vec![3, 4]];
        let held = [false, false, true];
        let check = |t: &Traced, what: &str| {
            assert_eq!(t.fit_tokens, 5 + 7, "{what}: every token but the first of the fitted texts (at 64)");
            assert_eq!(t.held_tokens, 1);
            for l in 0..t.layers {
                let g = &t.gfit[l * t.inter * t.fit_tokens..(l + 1) * t.inter * t.fit_tokens];
                assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 0.0), "{what}: layer {l} has no gradient");
            }
        };
        tiny_qwen3(&root.join("qwen3"));
        let f = crate::onboard::hf::open_dense_source(&root.join("qwen3")).unwrap();
        let m = Teacher::open(&f, &dev).unwrap();
        assert_eq!((m.arch.as_str(), m.bos, Body::layers(&m)), ("qwen3", None, 2));
        let ad = m.on_autodiff();
        let gvec = vec![vec![0.5f32], vec![-0.25], vec![1.0]];
        let f = readout(Some(&ad), None, Some((3, 5)), &gvec);
        check(&trace_with(&m, Some(&ad), &passages, 64, 1, &Objective::Readout(&f), Some(&held)), "reranker");
        let gvec: Vec<Vec<f32>> = (0..3).map(|i| (0..32).map(|c| ((i * 32 + c) % 7) as f32 - 3.0).collect()).collect();
        let f = readout(Some(&ad), Some(Pooling::LastToken), None, &gvec);
        check(&trace_with(&m, Some(&ad), &passages, 64, 1, &Objective::Readout(&f), Some(&held)), "decoder embedder");
        crate::convert::encoder::tests::tiny_bert(&root.join("bert"), 3);
        let e = Encoder::open(&root.join("bert"), &dev).unwrap();
        let ead = e.on_autodiff();
        let passages: Vec<Vec<i32>> = passages.iter().map(|p| p.iter().map(|&i| i.min(11)).collect()).collect();
        let f = readout(None, Some(Pooling::Mean), None, &gvec);
        check(&trace_with(&e, Some(&ead), &passages, 64, 1, &Objective::Readout(&f), Some(&held)), "encoder");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_rerank_prompt_is_the_runtimes() {
        let (i, q, d) = ("Find it", "What is X?", "X is Y.");
        let (head, tail) = rerank_parts(i, q, d);
        assert_eq!(format!("{head}{tail}"), crate::rerank::prompt(i, q, d));
        assert!(head.ends_with(d) && !tail.is_empty());
    }

    #[test]
    fn ranks_and_objective() {
        assert_eq!(rank_of(&[0.1, 0.9, 0.5], 1), 1);
        assert_eq!(rank_of(&[0.1, 0.9, 0.5], 0), 3);
        assert_eq!(rank_of(&[0.5, 0.5, 0.5], 1), 2, "ties ahead of it count");
        let (lp, g) = objective(&[1.0, 2.0, 0.0], 1, 1.0);
        let z = 1f32.exp() + 2f32.exp() + 1.0;
        assert!((lp - (2.0 - z.ln())).abs() < 1e-6);
        assert!(g.iter().sum::<f32>().abs() < 1e-6, "the gradient sums to zero");
        assert!(g[1] > 0.0 && g[0] < 0.0);
    }
}
