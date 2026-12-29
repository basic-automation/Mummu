//! Cross-encoder reranking with the Qwen3-Reranker family.
//!
//! A Qwen3-Reranker checkpoint *is* a Qwen3 causal LM — the arch
//! [`crate::onboard`] already runs and parity-verifies — asked one
//! question per (query, document) pair: does this document meet the
//! requirement, "yes" or "no"? The relevance score is the probability the
//! model puts on "yes" against "no" at the first answer position,
//! `sigmoid(logit_yes - logit_no)` — the softmax over those two logits that
//! the model card computes, and what sentence-transformers' `LogitScore`
//! module reports before its identity activation.
//!
//! Only two of the 151 669 head rows are ever read, so the head projection
//! is restricted to them ([`Graph::head_rows`]); everything else is the
//! ordinary prefill. A GGUF holds just those rows, as `cls.output.weight`.
//!
//! The prompt is the checkpoint's own. A GGUF says it outright
//! (`tokenizer.chat_template.rerank`, see [`Reranker::load_from_gguf`]). For
//! a checkpoint directory it is the exact bytes its `chat_template.jinja`
//! renders, built here rather than through a Jinja engine (a default build
//! carries none), and checked against the template file at load so a
//! checkpoint that asks a different question is refused instead of being
//! scored with the wrong one.

use std::path::Path;

use burn::tensor::Device;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::embed::{Pooling, key};
use crate::gguf::{GgufFile, GgufValue};
use crate::import::ImportError;
use crate::onboard::{Graph, pool};

/// The system turn every Qwen3-Reranker prompt opens with.
pub const SYSTEM: &str = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".";

/// The task instruction the checkpoints default to (their
/// `config_sentence_transformers.json` `query` prompt, and the template's
/// fallback).
pub const DEFAULT_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Before the task instruction, up to and with its marker.
fn opening() -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<Instruct>: ")
}

/// After the document: the user turn closes and the assistant opens with an
/// empty reasoning block, so the next token is the answer itself.
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// A piece of a prompt: its own words, or what a request puts there.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Text(String),
    Instruction,
    Query,
    Document,
}

/// How one pair is asked about.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Prompt {
    parts: Vec<Part>,
    /// What stands for [`Part::Instruction`] when a caller gives none.
    instruction: Option<String>,
}

impl Prompt {
    /// What `chat_template.jinja` of a Qwen3-Reranker directory renders.
    fn of_checkpoint(instruction: String) -> Self {
        use Part::{Document, Instruction, Query, Text};
        let parts = vec![Text(opening()), Instruction, Text("\n<Query>: ".into()), Query, Text("\n<Document>: ".into()), Document, Text(SUFFIX.into())];
        Self { parts, instruction: Some(instruction) }
    }

    /// A template with `{query}` and `{document}` in it, as llama.cpp's; the
    /// task in it, when the file says which words those are.
    fn parse(template: &str, instruction: Option<&str>) -> Result<Self, String> {
        let parts = match instruction {
            None => Self::words(template),
            Some(task) => {
                let pieces: Vec<&str> = if task.is_empty() { Vec::new() } else { template.split(task).collect() };
                let [before, after] = pieces[..] else { return Err(format!("{INSTRUCTION} {task:?} does not stand once in {TEMPLATE}")) };
                [Self::words(before), vec![Part::Instruction], Self::words(after)].concat()
            }
        };
        let count = |p: &Part| parts.iter().filter(|x| *x == p).count();
        if count(&Part::Query) == 0 || count(&Part::Document) != 1 {
            return Err(format!("{TEMPLATE} must have {{query}} in it, and {{document}} once"));
        }
        Ok(Self { parts, instruction: instruction.map(str::to_owned) })
    }

    /// The pieces of a template without its instruction.
    fn words(mut text: &str) -> Vec<Part> {
        let mut parts = Vec::new();
        loop {
            let next = [("{query}", Part::Query), ("{document}", Part::Document)].into_iter().filter_map(|(mark, part)| Some((text.find(mark)?, mark, part))).min_by_key(|(at, ..)| *at);
            let end = next.as_ref().map_or(text.len(), |(at, ..)| *at);
            if end > 0 {
                parts.push(Part::Text(text[..end].to_owned()));
            }
            let Some((at, mark, part)) = next else { return parts };
            parts.push(part);
            text = &text[at + mark.len()..];
        }
    }

    /// The prompt up to the end of the document, and what follows it.
    fn render(&self, instruction: Option<&str>, query: &str, document: &str) -> Result<(String, String), String> {
        if instruction.is_some() && self.instruction.is_none() {
            return Err(format!("this reranker takes no instruction of a caller's: its file does not say which words of its prompt are one ({INSTRUCTION})"));
        }
        let task = instruction.or(self.instruction.as_deref()).unwrap_or_default();
        let (mut head, mut tail, mut after) = (String::new(), String::new(), false);
        for part in &self.parts {
            let out = if after { &mut tail } else { &mut head };
            match part {
                Part::Text(t) => out.push_str(t),
                Part::Instruction => out.push_str(task),
                Part::Query => out.push_str(query),
                Part::Document => {
                    out.push_str(document);
                    after = true;
                }
            }
        }
        Ok((head, tail))
    }
}

/// The whole prompt for one pair, as a Qwen3-Reranker directory's template
/// renders it.
#[must_use]
pub fn prompt(instruction: &str, query: &str, document: &str) -> String {
    let (head, tail) = Prompt::of_checkpoint(instruction.to_owned()).render(None, query, document).expect("it has an instruction");
    head + &tail
}

const TEMPLATE: &str = "tokenizer.chat_template.rerank";
const INSTRUCTION: &str = "search.instruction";
const HEAD: &str = "cls.output.weight";
const HEAD_BIAS: &str = "cls.output.bias";

/// Where the answers' logits come from.
#[derive(Clone)]
enum Head {
    /// Rows of the language model's own head.
    Vocabulary { yes: u32, no: u32 },
    /// Rows of a file that keeps only those: one a label.
    Labels { rows: Vec<f32>, bias: Vec<f32>, yes: usize },
}

/// What a GGUF says of ranking.
#[derive(Debug)]
pub(crate) struct Ranking {
    prompt: Prompt,
    labels: usize,
    yes: usize,
    max_tokens: Option<usize>,
}

impl Ranking {
    /// Read off the header, and refused by the name of what is missing.
    pub(crate) fn of(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().ok_or("the header names no architecture")?;
        let x = crate::onboard::features::Features::of(f)?;
        if !x.causal {
            return Err("a cross-encoder that is no causal decoder is not implemented: a reranker is a decoder that answers yes or no".into());
        }
        let pooling = f.get(&format!("{arch}.pooling_type")).and_then(GgufValue::as_u64);
        if pooling != Some(4) {
            return Err(format!("not a reranker's file: {arch}.pooling_type is {}, and a reranker's is 4 (rank)", pooling.map_or("missing".into(), |p| p.to_string())));
        }
        let head = f.tensor(HEAD).ok_or_else(|| format!("a reranker's file needs its head's rows as '{HEAD}'"))?;
        let labels = match head.dims[..] {
            [h, n] if h == x.hidden as u64 && n > 0 => usize::try_from(n).map_err(|e| e.to_string())?,
            _ => return Err(format!("'{HEAD}' is {:?}, a row a label is [{}, labels]", head.dims, x.hidden)),
        };
        if let Some(b) = f.tensor(HEAD_BIAS).filter(|b| b.element_count() != labels as u64) {
            return Err(format!("'{HEAD_BIAS}' is {:?} for {labels} labels", b.dims));
        }
        let names = format!("{arch}.classifier.output_labels");
        let named = key(f, &names, "an array of strings", |v| v.as_array()?.iter().map(GgufValue::as_str).collect::<Option<Vec<_>>>())?;
        if named.as_ref().is_some_and(|n| n.len() != labels) {
            return Err(format!("{names} is {named:?}, and '{HEAD}' has {labels} rows"));
        }
        let yes = match labels {
            1 => 0,
            _ => named.iter().flatten().position(|n| *n == "yes").ok_or_else(|| format!("{names} is {named:?}: one of the {labels} rows of '{HEAD}' must be \"yes\""))?,
        };
        let template = key(f, TEMPLATE, "a string", GgufValue::as_str)?.ok_or_else(|| format!("a reranker's file needs its prompt as {TEMPLATE}, with {{query}} and {{document}} in it"))?;
        let prompt = Prompt::parse(template, key(f, INSTRUCTION, "a string", GgufValue::as_str)?)?;
        Ok(Self { prompt, labels, yes, max_tokens: crate::embed::max_tokens_of(f)? })
    }
}

/// Longest pair, in tokens, before the document's tail is cut. The model
/// card's own example uses 8192; this is a bound on work and KV memory, and
/// reranking candidates are retrieval *chunks*, well under it.
pub const MAX_RERANK_TOKENS: usize = 4096;

/// One document's relevance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// Index of the document in the caller's list.
    pub index: usize,
    /// `P(yes)`, in `[0, 1]`.
    pub relevance: f32,
    /// Prompt tokens this pair cost.
    pub tokens: usize,
}

/// A loaded reranker.
pub struct Reranker {
    lm: Graph,
    tokenizer: Tokenizer,
    head: Head,
    prompt: Prompt,
    max_tokens: usize,
}

impl Reranker {
    /// Load the reranker of one GGUF file: a causal decoder pooled by rank.
    ///
    /// The names are llama.cpp's where it has one. Needed:
    /// `{arch}.pooling_type` 4, `cls.output.weight` (a row a label, with
    /// `cls.output.bias` beside it or not), `{arch}.classifier.output_labels`
    /// with a `yes` among them (not for a single row), and the prompt as
    /// `tokenizer.chat_template.rerank`, with `{query}` and `{document}` in
    /// it. Optional: `search.instruction`, the words of that prompt a
    /// caller's own instruction replaces, and `search.max_tokens`.
    ///
    /// # Errors
    ///
    /// [`ImportError::Parse`] for a file that does not read, that is no
    /// mixture of experts, or that lacks one of the above, by its name.
    pub fn load_from_gguf(path: &Path, device: &Device) -> Result<Self, ImportError> {
        let in_file = |reason: String| ImportError::Parse { file: path.to_path_buf(), reason };
        let f = GgufFile::open_sharded(path).map_err(|e| in_file(e.to_string()))?;
        // First: a dense file is refused as one, whatever else it lacks.
        crate::onboard::features::Features::of(&f).map_err(in_file)?;
        let r = Ranking::of(&f).map_err(in_file)?;
        let lm = crate::onboard::trunk_of(&f, &crate::auto::file_id(path), device).map_err(in_file)?;
        let tokenizer = crate::tokenizer::tokenizer_from_gguf(&f).map_err(in_file)?;
        let read = |name: &str| f.read_tensor_f32(name).map_err(|e| in_file(e.to_string()));
        let bias = if f.tensor(HEAD_BIAS).is_some() { read(HEAD_BIAS)? } else { vec![0.0; r.labels] };
        let head = Head::Labels { rows: read(HEAD)?, bias, yes: r.yes };
        Self::assemble(lm, tokenizer, head, r.prompt, r.max_tokens, path)
    }

    fn assemble(lm: Graph, mut tokenizer: Tokenizer, head: Head, prompt: Prompt, most: Option<usize>, file: &Path) -> Result<Self, ImportError> {
        // The prompt is cut here, where its end is known to be needed.
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| ImportError::Parse { file: file.to_path_buf(), reason: format!("truncation: {e}") })?;
        let positions = lm.max_positions.unwrap_or(MAX_RERANK_TOKENS);
        let max_tokens = most.unwrap_or(positions).min(positions).min(MAX_RERANK_TOKENS);
        let out = Self { lm, tokenizer, head, prompt, max_tokens };
        let inconsistent = |reason| ImportError::Inconsistent { file: file.to_path_buf(), reason };
        let empty = out.prompt.render(None, "", "").and_then(|(head, tail)| out.encode(&(head + &tail))).map_err(inconsistent)?;
        if empty.len() + 16 > max_tokens {
            return Err(inconsistent("context too short to hold a prompt".into()));
        }
        Ok(out)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenizer.encode(text, false).map(|e| e.get_ids().to_vec()).map_err(|e| format!("tokenize: {e}"))
    }

    /// Load the reranker checkpoint in `dir`.
    ///
    /// The yes/no token ids come from `1_LogitScore/config.json` when the
    /// checkpoint ships one and must agree with what `tokenizer.json` calls
    /// `yes` / `no`; the default instruction from
    /// `config_sentence_transformers.json`. A `chat_template.jinja` beside
    /// the weights must render the same system turn and body markers this
    /// module builds.
    ///
    /// # Errors
    ///
    /// [`ImportError`] when the weights or tokenizer fail to load, when the
    /// tokenizer has no `yes`/`no` token or disagrees with the declared ids,
    /// or when the template asks a different question.
    pub fn load_from_dir(dir: &Path, device: &Device) -> Result<Self, ImportError> {
        // First: whether it runs here at all comes before what is beside it.
        let lm = crate::onboard::onboard_dir(dir, device)?;
        let tok_path = crate::import::required_file(dir, "tokenizer.json")?;
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| ImportError::Parse {
            file: tok_path.clone(),
            reason: e.to_string(),
        })?;
        let inconsistent = |file: &Path, reason: String| ImportError::Inconsistent {
            file: file.to_path_buf(),
            reason,
        };
        let id_of = |word: &str| {
            tokenizer.token_to_id(word).ok_or_else(|| {
                inconsistent(
                    &tok_path,
                    format!("tokenizer has no {word:?} token to score"),
                )
            })
        };
        let (yes, no) = (id_of("yes")?, id_of("no")?);

        let score_cfg = dir.join("1_LogitScore").join("config.json");
        if let Some(v) = read_json(&score_cfg)? {
            let declared = |k: &str| {
                v.get(k)
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
            };
            if declared("true_token_id").is_some_and(|d| d != yes)
                || declared("false_token_id").is_some_and(|d| d != no)
            {
                return Err(inconsistent(
                    &score_cfg,
                    format!("declared yes/no ids disagree with tokenizer.json ({yes}/{no})"),
                ));
            }
        }

        let template = dir.join("chat_template.jinja");
        if let Ok(text) = std::fs::read_to_string(&template) {
            let asks_ours = text.contains(SYSTEM)
                && text.contains("<Instruct>: ")
                && text.contains("<Query>: ")
                && text.contains("<Document>: ")
                && text.contains("<think>\n\n</think>\n\n");
            if !asks_ours {
                return Err(inconsistent(
                    &template,
                    "this chat template does not render the Qwen3-Reranker yes/no prompt".into(),
                ));
            }
        }

        let instruction = read_json(&dir.join("config_sentence_transformers.json"))?
            .and_then(|v| v.get("prompts")?.get("query")?.as_str().map(str::to_owned))
            .unwrap_or_else(|| DEFAULT_INSTRUCTION.to_owned());

        Self::assemble(lm, tokenizer, Head::Vocabulary { yes, no }, Prompt::of_checkpoint(instruction), None, dir)
    }

    /// The experts it runs (their counts say which did); `None` without any.
    #[must_use]
    pub fn experts(&self) -> Option<std::sync::Arc<crate::nn::ExpertPool>> {
        crate::onboard::moe::pool(&self.lm)
    }

    /// The instruction used when a caller gives none; `None`: this one takes
    /// no instruction.
    #[must_use]
    pub fn default_instruction(&self) -> Option<&str> {
        self.prompt.instruction.as_deref()
    }

    /// Longest pair, in tokens.
    #[must_use]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Token ids of the prompt for one pair, plus whether it was cut: past
    /// [`Self::max_tokens`] what stands before the document's end loses its
    /// tail (the model card's `truncation='only_first'` on the formatted
    /// body), and what follows the document stays.
    ///
    /// # Errors
    ///
    /// The tokenizer's own error, an instruction for a reranker that takes
    /// none, or a query that leaves no room.
    pub fn prompt_ids(
        &self,
        query: &str,
        document: &str,
        instruction: Option<&str>,
    ) -> Result<(Vec<u32>, bool), String> {
        let (head, tail) = self.prompt.render(instruction, query, document)?;
        let ids = self.encode(&format!("{head}{tail}"))?;
        if ids.len() <= self.max_tokens {
            return Ok((ids, false));
        }
        let (mut ids, tail) = (self.encode(&head)?, self.encode(&tail)?);
        let room = self.max_tokens.checked_sub(tail.len()).filter(|&r| r > 0).ok_or("the query is too long for this reranker")?;
        ids.truncate(room);
        ids.extend(tail);
        Ok((ids, true))
    }

    /// `P(yes)` for one (query, document) pair.
    ///
    /// # Errors
    ///
    /// A tokenizer error, or a failed device readback.
    pub async fn score(
        &self,
        query: &str,
        document: &str,
        instruction: Option<&str>,
        device: &Device,
    ) -> Result<(f32, usize), String> {
        let (ids, _) = self.prompt_ids(query, document, instruction)?;
        let hidden = pool::pooled(&self.lm, &ids, Pooling::LastToken, device);
        let read = match &self.head {
            Head::Vocabulary { yes, no } => self.lm.head_rows(hidden, &[*no, *yes], device),
            Head::Labels { .. } => hidden,
        };
        let read = read
            .into_data_async()
            .await
            .map_err(|e| format!("rerank readback: {e:?}"))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("rerank readback: {e:?}"))?;
        let relevance = match &self.head {
            Head::Vocabulary { .. } => share(&read, 1),
            Head::Labels { rows, bias, yes } => {
                let one = |(row, b): (&[f32], &f32)| row.iter().zip(&read).map(|(w, x)| w * x).sum::<f32>() + b;
                share(&rows.chunks(read.len()).zip(bias).map(one).collect::<Vec<_>>(), *yes)
            }
        };
        Ok((relevance, ids.len()))
    }

    /// Tune this reranker's graph for this machine ([`crate::auto::tune_retrieval`]):
    /// its knobs raced and judged on [`crate::auto::RETRIEVAL_PROBES`]
    /// scored as requests score them — by ranking (the right document
    /// first) and by the answer logits against the exact ones. `id` is the
    /// weights' [`crate::auto::file_id`]. A load that finds the picks
    /// cached applies them with [`Self::apply_picks`] instead of racing
    /// again.
    ///
    /// # Errors
    /// A probe pair does not tokenize, or the sample fails.
    pub fn tune(&mut self, id: &str, device: &Device) -> Result<Vec<usize>, String> {
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for probe in crate::auto::RETRIEVAL_PROBES {
            for doc in probe.docs {
                rows.push(self.prompt_ids(probe.query, doc, None)?.0);
            }
        }
        let head = self.head.clone();
        let device = device.clone();
        let device_cb = device.clone();
        crate::auto::tune_retrieval(&mut self.lm, id, "rerank", &device, move |graph| {
            let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
            let logits = pair_logits(graph, &head, &refs, &device_cb)?;
            let vocab = logits.first().map_or(0, Vec::len);
            let yes = match &head {
                Head::Vocabulary { .. } => 1,
                Head::Labels { yes, .. } => *yes,
            };
            let mut scores = Vec::with_capacity(crate::auto::RETRIEVAL_PROBES.len());
            let mut at = 0;
            for probe in crate::auto::RETRIEVAL_PROBES {
                scores.push(logits[at..at + probe.docs.len()].iter().map(|row| share(row, yes)).collect());
                at += probe.docs.len();
            }
            let (mrr, top1) = crate::auto::retrieval_ranking(&scores);
            if crate::auto::trace_on() {
                eprintln!("mummu::auto: retrieval sample MRR {mrr:.4}");
            }
            Ok(crate::auto::Output::Parts(vec![
                crate::auto::Output::Task { correct: top1 },
                crate::auto::Output::Logits { rows: logits.concat(), vocab },
            ]))
        })
    }

    /// Put this reranker at its cached tune picks, if it has them
    /// ([`crate::auto::apply_retrieval_picks`]): whether it did, so a load
    /// without them queues [`Self::tune`] behind it instead of waiting.
    #[must_use]
    pub fn apply_picks(&mut self, id: &str, device: &Device) -> bool {
        crate::auto::apply_retrieval_picks(&mut self.lm, id, "rerank", device)
    }

    /// The graph it runs, placed as a chat model's is
    /// ([`crate::onboard::place`]): split across host and accelerator by
    /// the one plan, and movable between requests with [`Self::follow`].
    #[must_use]
    pub fn graph(&self) -> &crate::onboard::Graph {
        &self.lm
    }

    /// [`Self::graph`], to move it.
    pub fn graph_mut(&mut self) -> &mut crate::onboard::Graph {
        &mut self.lm
    }

    /// Bytes of its weights the plan has on the accelerator; `None` when
    /// it was not placed (loaded whole, or on the host).
    #[must_use]
    pub fn held_on_card(&self) -> Option<u64> {
        crate::onboard::place::held(&self.lm)
    }

    /// Follow the machine between requests, as a chat model does: at most
    /// `most` bytes of weights on the accelerator (`0` gives the card away
    /// whole — another program, or the chat model, needs it; the weights
    /// go home and stay resident there), the devices `host_slow` /
    /// `card_slow` times slower for other programs' work. Whether weights
    /// moved. Never call while a forward runs.
    pub fn follow(&mut self, most: u64, host_slow: f64, card_slow: f64) -> bool {
        let g = &mut self.lm;
        crate::onboard::place::limit(g, most);
        crate::onboard::place::pressed(g, host_slow, card_slow);
        crate::onboard::place::due(g) && crate::onboard::place::after_request(g)
    }

    /// Score every document against `query`, most relevant first (ties keep
    /// the caller's order). Pairs go through the trunk in padded batches
    /// ([`pool::pooled_batch`]) where the graph batches, each alone where
    /// it does not; a pair's score is its [`Self::score`] either way.
    /// `on_scored` sees each score as its batch lands and may stop the
    /// pass early with `Break` — a cancelled request should not keep the
    /// device busy for the rest of the list.
    ///
    /// # Errors
    ///
    /// The first document that fails to score.
    pub async fn rank<S: AsRef<str> + Sync>(
        &self,
        query: &str,
        documents: &[S],
        instruction: Option<&str>,
        device: &Device,
        mut on_scored: impl FnMut(&Score) -> std::ops::ControlFlow<()> + Send,
    ) -> Result<Vec<Score>, String> {
        let mut rows = Vec::with_capacity(documents.len());
        for doc in documents {
            rows.push(self.prompt_ids(query, doc.as_ref(), instruction)?.0);
        }
        let lens: Vec<usize> = rows.iter().map(Vec::len).collect();
        let mut out = Vec::with_capacity(documents.len());
        // Planned batches are the cancellation grain: `on_scored` is
        // asked between them, in the caller's order within each.
        for batch in pool::plan_batches(&lens, pool::BATCH_TOKENS) {
            let group: Vec<&[u32]> = batch.iter().map(|&i| rows[i].as_slice()).collect();
            let relevances = self.score_rows(&group, device).await?;
            let mut flow = std::ops::ControlFlow::Continue(());
            for (&index, relevance) in batch.iter().zip(relevances) {
                let s = Score { index, relevance, tokens: lens[index] };
                if flow.is_continue() {
                    flow = on_scored(&s);
                }
                out.push(s);
            }
            if flow.is_break() {
                break;
            }
        }
        sort_by_relevance(&mut out);
        Ok(out)
    }

    /// `P(yes)` for every pair in `rows`, in order: one padded batch's
    /// last-token states through the head.
    async fn score_rows(&self, rows: &[&[u32]], device: &Device) -> Result<Vec<f32>, String> {
        let hidden = pool::pooled_batch(&self.lm, rows, Pooling::LastToken, device);
        let width = hidden.dims()[1];
        let read = match &self.head {
            Head::Vocabulary { yes, no } => self.lm.head_rows(hidden, &[*no, *yes], device),
            Head::Labels { .. } => hidden,
        };
        let read = read
            .into_data_async()
            .await
            .map_err(|e| format!("rerank readback: {e:?}"))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("rerank readback: {e:?}"))?;
        let stride = match &self.head {
            Head::Vocabulary { .. } => 2,
            Head::Labels { .. } => width,
        };
        Ok(read
            .chunks_exact(stride)
            .map(|row| match &self.head {
                Head::Vocabulary { .. } => share(row, 1),
                Head::Labels { rows: weights, bias, yes } => {
                    let one = |(w, b): (&[f32], &f32)| w.iter().zip(row).map(|(w, x)| w * x).sum::<f32>() + b;
                    share(&weights.chunks(width).zip(bias).map(one).collect::<Vec<_>>(), *yes)
                }
            })
            .collect())
    }
}

/// `softmax([no, yes])[1]`, computed as a sigmoid of the difference — the
/// same number without forming either exponential, so a large logit cannot
/// overflow it.
#[must_use]
pub fn relevance(yes: f32, no: f32) -> f32 {
    let d = yes - no;
    if d >= 0.0 {
        1.0 / (1.0 + (-d).exp())
    } else {
        let e = d.exp();
        e / (1.0 + e)
    }
}

/// The softmax share of answer `yes` among `logits`; of a single one, its
/// sigmoid.
fn share(logits: &[f32], yes: usize) -> f32 {
    let rest = || logits.iter().enumerate().filter(|(i, _)| *i != yes).map(|(_, v)| *v);
    let most = rest().fold(f32::NEG_INFINITY, f32::max);
    let others = if logits.len() < 2 { 0.0 } else { most + rest().map(|v| (v - most).exp()).sum::<f32>().ln() };
    relevance(logits[yes], others)
}

/// The answer logits of every pair in `rows`, in order: one padded
/// batch's last-token states through the head, read back here (the tune
/// sample's synchronous form of [`Reranker::score_rows`]).
fn pair_logits(graph: &Graph, head: &Head, rows: &[&[u32]], device: &Device) -> Result<Vec<Vec<f32>>, String> {
    let hidden = pool::pooled_batch(graph, rows, Pooling::LastToken, device);
    let width = hidden.dims()[1];
    let read = match head {
        Head::Vocabulary { yes, no } => graph.head_rows(hidden, &[*no, *yes], device),
        Head::Labels { .. } => hidden,
    };
    let read = read.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("rerank readback: {e:?}"))?;
    let stride = match head {
        Head::Vocabulary { .. } => 2,
        Head::Labels { .. } => width,
    };
    Ok(read
        .chunks_exact(stride)
        .map(|row| match head {
            Head::Vocabulary { .. } => row.to_vec(),
            Head::Labels { rows: weights, bias, .. } => {
                weights.chunks(width).zip(bias).map(|(w, b)| w.iter().zip(row).map(|(w, x)| w * x).sum::<f32>() + b).collect()
            }
        })
        .collect())
}

/// Most relevant first; equal scores keep their input order.
pub fn sort_by_relevance(scores: &mut [Score]) {
    scores.sort_by(|a, b| {
        b.relevance
            .total_cmp(&a.relevance)
            .then(a.index.cmp(&b.index))
    });
}

fn read_json(path: &Path) -> Result<Option<Value>, ImportError> {
    let Ok(bytes) = std::fs::read(path) else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| ImportError::Parse {
            file: path.to_path_buf(),
            reason: e.to_string(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint template's render, written out by hand from
    /// `Qwen/Qwen3-Reranker-0.6B`'s `chat_template.jinja` (its trailing
    /// newline is stripped by Jinja's default `keep_trailing_newline=False`).
    #[test]
    fn the_prompt_is_the_templates_bytes() {
        let p = prompt("Find it", "What is X?", "X is Y.");
        assert_eq!(
            p,
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the \
             Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".\
             <|im_end|>\n<|im_start|>user\n<Instruct>: Find it\n<Query>: What is X?\n<Document>: \
             X is Y.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn relevance_is_the_two_way_softmax_and_never_overflows() {
        assert!((relevance(0.0, 0.0) - 0.5).abs() < 1e-7);
        let (y, n) = (2.5f32, -1.0f32);
        let softmax = y.exp() / (y.exp() + n.exp());
        assert!((relevance(y, n) - softmax).abs() < 1e-6);
        assert!((relevance(1e4, -1e4) - 1.0).abs() < 1e-7);
        assert!(relevance(-1e4, 1e4).abs() < 1e-7);
        assert!(relevance(-1e4, 1e4).is_finite());
    }

    #[test]
    fn a_share_is_the_softmax_over_every_label() {
        assert!((share(&[2.5, -1.0], 0) - relevance(2.5, -1.0)).abs() < 1e-7);
        assert!((share(&[-1.0, 2.5], 1) - relevance(2.5, -1.0)).abs() < 1e-7);
        let l = [0.5f32, 2.0, -1.0];
        let want = l[1].exp() / l.iter().map(|v| v.exp()).sum::<f32>();
        assert!((share(&l, 1) - want).abs() < 1e-6);
        assert!((share(&[1.5], 0) - relevance(1.5, 0.0)).abs() < 1e-7);
        assert!(share(&[1e4, -1e4, -1e4], 1).abs() < 1e-7);
    }

    /// What a request puts in is never read as a place of its own, and only
    /// the instruction's words give way to a caller's.
    #[test]
    fn a_template_is_filled_where_it_says() {
        let p = Prompt::parse("[find] {query} | {document} ?", Some("find")).unwrap();
        let of = |i: Option<&str>| p.render(i, "{document}", "{query}").unwrap();
        assert_eq!(of(None), ("[find] {document} | {query}".into(), " ?".into()));
        assert_eq!(of(Some("{query}")), ("[{query}] {document} | {query}".into(), " ?".into()));
        let fixed = Prompt::parse("{query}{document}", None).unwrap();
        assert!(fixed.render(Some("x"), "q", "d").unwrap_err().contains("search.instruction"));
        for (bad, task) in [("{query}", None), ("{document}", None), ("{query}{document}{document}", None), ("a a {query}{document}", Some("a")), ("{query}{document}", Some("a")), ("{query}{document}", Some(""))] {
            assert!(Prompt::parse(bad, task).is_err(), "{bad} {task:?}");
        }
        // llama.cpp's converter writes these bytes for Qwen3-Reranker.
        let theirs = prompt(DEFAULT_INSTRUCTION, "{query}", "{document}");
        let read = Prompt::parse(&theirs, Some(DEFAULT_INSTRUCTION)).unwrap();
        assert_eq!(read, Prompt::of_checkpoint(DEFAULT_INSTRUCTION.into()));
    }

    #[test]
    fn ranking_is_descending_and_stable() {
        let mut s = vec![
            Score {
                index: 0,
                relevance: 0.2,
                tokens: 1,
            },
            Score {
                index: 1,
                relevance: 0.9,
                tokens: 1,
            },
            Score {
                index: 2,
                relevance: 0.2,
                tokens: 1,
            },
            Score {
                index: 3,
                relevance: 0.5,
                tokens: 1,
            },
        ];
        sort_by_relevance(&mut s);
        let order: Vec<usize> = s.iter().map(|x| x.index).collect();
        assert_eq!(order, [1, 3, 0, 2]);
    }
}
