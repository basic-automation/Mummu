//! Sentence embeddings: one API over every embedder in the zoo.
//!
//! Two shapes of embedder exist and both are here:
//!
//! - **Encoders** (`all-MiniLM`, BERT-class): bidirectional attention,
//!   mean pooling.
//! - **Decoder embedders** (`harrier-oss-v1`, `Qwen3-Embedding`): a Qwen3
//!   trunk run causally, pooled at the **last token** (the `<|endoftext|>`
//!   their tokenizer appends), L2-normalized, with an instruction prefix on
//!   the *query* side only — [`crate::onboard::onboard_trunk`].
//!
//! Nothing here is per-checkpoint code. How a checkpoint pools, whether it
//! normalizes, and which prompt it wants in front of a query are all read
//! from the sentence-transformers files that ship beside the weights
//! (`modules.json`, `1_Pooling/config.json`,
//! `config_sentence_transformers.json`, `sentence_bert_config.json`), so a
//! new checkpoint of a supported architecture embeds the way its authors
//! evaluated it without a line changing here. A GGUF says the same in its
//! header ([`SentenceConfig::from_gguf`]). When those files are absent
//! the architecture's own convention stands in (mean + normalize for BERT,
//! last-token + normalize for a decoder).

use std::path::Path;

use burn::tensor::Device;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::gguf::{GgufFile, GgufValue};
use crate::import::ImportError;

/// How token states become one sentence vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Pooling {
    /// The mean over every (non-padding) position.
    Mean,
    /// The first position (`[CLS]`).
    Cls,
    /// The last position — for a causal decoder the only one that has seen
    /// the whole input.
    LastToken,
}

/// Which side of a retrieval pair a text is. Asymmetric embedders (every
/// decoder embedder here) put an instruction in front of a query and
/// nothing in front of a document; symmetric ones treat both alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextKind {
    Query,
    Document,
}

/// Longest input an embedder takes, in tokens, before it truncates.
///
/// A bound on work and memory, not on the model: the decoder embedders here
/// train at 32k, and an input that long costs a 0.6B model ~2 GB of f32 KV
/// state on its way through. Retrieval embeds *chunks*, which
/// [`crate::rag::chunk_text`] keeps far below this; past it the tail is
/// dropped, as sentence-transformers does at its own `max_seq_length`.
pub const MAX_EMBED_TOKENS: usize = 4096;

/// The embedding-relevant half of a sentence-transformers checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SentenceConfig {
    /// `1_Pooling/config.json`'s mode, when the file is present.
    pub pooling: Option<Pooling>,
    /// `modules.json` lists a `Normalize` module. `None` when there is no
    /// `modules.json` to say either way.
    pub normalize: Option<bool>,
    /// Named prompts from `config_sentence_transformers.json`, in file order.
    pub prompts: Vec<(String, String)>,
    /// `sentence_bert_config.json`'s `max_seq_length`.
    pub max_seq_length: Option<usize>,
}

/// `name` in `f` as `read` takes it; there and not `what`, an error.
pub(crate) fn key<'a, T>(f: &'a GgufFile, name: &str, what: &str, read: impl Fn(&'a GgufValue) -> Option<T>) -> Result<Option<T>, String> {
    f.get(name).map(|v| read(v).ok_or_else(|| format!("{name} must be {what}"))).transpose()
}

/// The longest input a search model's GGUF wants, prompt included.
pub(crate) fn max_tokens_of(f: &GgufFile) -> Result<Option<usize>, String> {
    key(f, "search.max_tokens", "a number above 0", |v| usize::try_from(v.as_u64()?).ok().filter(|&n| n > 0))
}

/// Largest sentence-transformers JSON file read (they are a few hundred bytes).
const MAX_ST_FILE: u64 = 1 << 20;

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>, ImportError> {
    let Ok(meta) = std::fs::metadata(path) else {
        return Ok(None);
    };
    if !meta.is_file() {
        return Ok(None);
    }
    if meta.len() > MAX_ST_FILE {
        return Err(ImportError::Parse {
            file: path.to_path_buf(),
            reason: format!("{} bytes is over the {MAX_ST_FILE}-byte cap", meta.len()),
        });
    }
    std::fs::read(path)
        .map(Some)
        .map_err(|e| ImportError::Parse {
            file: path.to_path_buf(),
            reason: e.to_string(),
        })
}

impl SentenceConfig {
    /// Read whatever sentence-transformers files sit in `dir`. Every file
    /// is optional; one that is present but malformed is a loud error.
    ///
    /// # Errors
    ///
    /// [`ImportError::Parse`] naming the file that does not parse.
    pub fn from_dir(dir: &Path) -> Result<Self, ImportError> {
        let modules_path = dir.join("modules.json");
        let modules = read_optional(&modules_path)?;
        // The pooling module's directory is named in modules.json; the
        // conventional `1_Pooling` stands in when it is not.
        let pooling_dir = modules
            .as_deref()
            .and_then(|b| module_path(b, "Pooling"))
            .unwrap_or_else(|| "1_Pooling".to_owned());
        let pooling_path = dir.join(&pooling_dir).join("config.json");
        let pooling = read_optional(&pooling_path)?;
        let st_path = dir.join("config_sentence_transformers.json");
        let st = read_optional(&st_path)?;
        let sbert_path = dir.join("sentence_bert_config.json");
        let sbert = read_optional(&sbert_path)?;

        let parse = |path: &Path, bytes: &[u8]| -> Result<Value, ImportError> {
            serde_json::from_slice(bytes).map_err(|e| ImportError::Parse {
                file: path.to_path_buf(),
                reason: e.to_string(),
            })
        };
        let mut out = Self::default();
        if let Some(b) = &modules {
            let v = parse(&modules_path, b)?;
            let list = v.as_array().ok_or_else(|| ImportError::Parse {
                file: modules_path.clone(),
                reason: "not a JSON array".into(),
            })?;
            out.normalize = Some(list.iter().any(|m| {
                m.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.ends_with(".Normalize"))
            }));
        }
        if let Some(b) = &pooling {
            let v = parse(&pooling_path, b)?;
            out.pooling = Some(pooling_mode(&v).map_err(|reason| ImportError::Parse {
                file: pooling_path.clone(),
                reason,
            })?);
        }
        if let Some(b) = &st {
            let v = parse(&st_path, b)?;
            if let Some(map) = v.get("prompts").and_then(Value::as_object) {
                for (name, text) in map {
                    let text = text.as_str().ok_or_else(|| ImportError::Parse {
                        file: st_path.clone(),
                        reason: format!("prompt {name:?} is not a string"),
                    })?;
                    out.prompts.push((name.clone(), text.to_owned()));
                }
            }
        }
        if let Some(b) = &sbert {
            let v = parse(&sbert_path, b)?;
            out.max_seq_length = v
                .get("max_seq_length")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0);
        }
        Ok(out)
    }

    /// What a GGUF says of it: `{arch}.pooling_type` (llama.cpp's), and
    /// `search.normalize`, `search.max_tokens`, `search.prompt.query` and
    /// `search.prompt.document`, which llama.cpp has no names for. Each is
    /// optional; one of the wrong type is a loud error.
    ///
    /// # Errors
    ///
    /// The key, and what it should be.
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let pooling = format!("{}.pooling_type", f.architecture().unwrap_or_default());
        let pooling = match key(f, &pooling, "a number", GgufValue::as_u64)? {
            None | Some(0) => None,
            Some(1) => Some(Pooling::Mean),
            Some(2) => Some(Pooling::Cls),
            Some(3) => Some(Pooling::LastToken),
            Some(other) => return Err(format!("pooling type {other} makes no sentence vector")),
        };
        let normalize = key(f, "search.normalize", "true or false", |v| if let GgufValue::Bool(b) = v { Some(*b) } else { None })?;
        let mut prompts = Vec::new();
        for kind in ["query", "document"] {
            if let Some(text) = key(f, &format!("search.prompt.{kind}"), "a string", GgufValue::as_str)? {
                prompts.push((kind.to_owned(), text.to_owned()));
            }
        }
        Ok(Self { pooling, normalize, prompts, max_seq_length: max_tokens_of(f)? })
    }

    /// The prompt a **query** gets: the checkpoint's `query` prompt, else
    /// its web-search one (`harrier-oss-v1` names it `web_search_query`),
    /// else none.
    #[must_use]
    pub fn query_prompt(&self) -> Option<&str> {
        self.prompt("query")
            .or_else(|| self.prompt("web_search_query"))
    }

    /// The prompt a **document** gets: `document` or `passage`, else none.
    /// (Qwen3-Embedding declares an empty `document` prompt — documents are
    /// embedded bare.)
    #[must_use]
    pub fn document_prompt(&self) -> Option<&str> {
        self.prompt("document").or_else(|| self.prompt("passage"))
    }

    fn prompt(&self, name: &str) -> Option<&str> {
        self.prompts
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p.as_str())
    }
}

/// The directory of the first `modules.json` entry whose type ends in
/// `.{kind}`.
fn module_path(modules: &[u8], kind: &str) -> Option<String> {
    let v: Value = serde_json::from_slice(modules).ok()?;
    let suffix = format!(".{kind}");
    v.as_array()?.iter().find_map(|m| {
        let t = m.get("type")?.as_str()?;
        if !t.ends_with(&suffix) {
            return None;
        }
        let p = m.get("path")?.as_str()?;
        // A path from a checkpoint file is spliced into a filesystem path:
        // one plain component only.
        (!p.is_empty() && crate::manage::is_safe_component(p)).then(|| p.to_owned())
    })
}

/// The single pooling mode a `1_Pooling/config.json` turns on.
fn pooling_mode(v: &Value) -> Result<Pooling, String> {
    let on = |k: &str| v.get(k).and_then(Value::as_bool).unwrap_or(false);
    let modes = [
        ("pooling_mode_mean_tokens", Some(Pooling::Mean)),
        ("pooling_mode_cls_token", Some(Pooling::Cls)),
        ("pooling_mode_lasttoken", Some(Pooling::LastToken)),
        ("pooling_mode_max_tokens", None),
        ("pooling_mode_mean_sqrt_len_tokens", None),
        ("pooling_mode_weightedmean_tokens", None),
    ];
    let set: Vec<_> = modes.iter().filter(|(k, _)| on(k)).collect();
    match set.as_slice() {
        [(_, Some(p))] => Ok(*p),
        [(k, None)] => Err(format!("pooling mode {k} is not implemented")),
        [] => Err("no pooling mode is turned on".into()),
        _ => Err(format!(
            "{} pooling modes are on at once (concatenated pooling is not implemented)",
            set.len()
        )),
    }
}

/// A custom retrieval instruction in the checkpoint's own query-prompt
/// shape.
///
/// The decoder embedders train with `Instruct: {task}\nQuery:` and differ in
/// the byte after the colon (Qwen3-Embedding: nothing; harrier: a space).
/// Splicing the task into the checkpoint's own prompt keeps that byte right
/// for every checkpoint. `None` when the checkpoint has no query prompt of
/// that shape — a symmetric embedder, which takes no instruction.
#[must_use]
pub fn instructed_prompt(query_prompt: &str, instruction: &str) -> Option<String> {
    let rest = query_prompt.strip_prefix("Instruct: ")?;
    let at = rest.rfind("\nQuery:")?;
    let tail = &rest[at..];
    (tail == "\nQuery:" || tail == "\nQuery: ").then(|| format!("Instruct: {instruction}{tail}"))
}

/// One embedded text.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    pub vector: Vec<f32>,
    /// Tokens the model saw (prompt included, after truncation) — what an
    /// API reports as usage.
    pub tokens: usize,
    /// The input was longer than [`Embedder::max_tokens`] and lost its tail.
    pub truncated: bool,
}

/// A loaded embedder: model, tokenizer, and the checkpoint's own pooling,
/// normalization and prompt conventions.
pub struct Embedder {
    /// The encoder as an onboarded graph (no head): every embedder runs
    /// it, then the shared pooling ([`crate::onboard::pool`]).
    encoder: crate::onboard::Graph,
    tokenizer: Tokenizer,
    sentence: SentenceConfig,
    pooling: Pooling,
    normalize: bool,
    max_tokens: usize,
}

impl Embedder {
    /// Load the embedder checkpoint in `dir`: an encoder, or a decoder up to
    /// its final norm, as its files say.
    ///
    /// # Errors
    ///
    /// [`ImportError`] for a missing or malformed `config.json` /
    /// `tokenizer.json` / sentence-transformers file, a `model_type` that is
    /// not an embedder this crate implements, a pooling mode it does not
    /// implement, or a weight load that fails its check.
    pub fn load_from_dir(dir: &Path, device: &Device) -> Result<Self, ImportError> {
        // First: whether it runs here at all comes before what is beside it.
        let trunk = crate::onboard::onboard_trunk(dir, device)?;
        let sentence = SentenceConfig::from_dir(dir)?;
        let tok_path = crate::import::required_file(dir, "tokenizer.json")?;
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| ImportError::Parse {
            file: tok_path.clone(),
            reason: e.to_string(),
        })?;
        let positions = trunk.max_positions.unwrap_or(MAX_EMBED_TOKENS);
        // Only a decoder's last token has seen the whole input.
        let decoder = !trunk.state.is_empty();
        Self::assemble(trunk, decoder, tokenizer, sentence, positions, &tok_path)
    }

    /// Load the embedder of one GGUF file: the network, the tokenizer
    /// and what [`SentenceConfig::from_gguf`] reads are all in it.
    ///
    /// # Errors
    ///
    /// [`ImportError::Parse`] for a file that does not read, or whose
    /// network, tokenizer or pooling this crate does not implement.
    pub fn load_from_gguf(path: &Path, device: &Device) -> Result<Self, ImportError> {
        let in_file = |reason: String| ImportError::Parse { file: path.to_path_buf(), reason };
        let f = GgufFile::open_sharded(path).map_err(|e| in_file(e.to_string()))?;
        let trunk = crate::onboard::trunk_of(&f, &crate::auto::file_id(path), device).map_err(in_file)?;
        let tokenizer = crate::tokenizer::tokenizer_from_gguf(&f).map_err(in_file)?;
        let sentence = SentenceConfig::from_gguf(&f).map_err(in_file)?;
        let positions = trunk.max_positions.unwrap_or(MAX_EMBED_TOKENS);
        let decoder = !trunk.state.is_empty();
        Self::assemble(trunk, decoder, tokenizer, sentence, positions, path)
    }

    fn assemble(
        encoder: crate::onboard::Graph,
        decoder: bool,
        mut tokenizer: Tokenizer,
        sentence: SentenceConfig,
        positions: usize,
        tok_path: &Path,
    ) -> Result<Self, ImportError> {
        let pooling = sentence.pooling.unwrap_or(if decoder {
            Pooling::LastToken
        } else {
            Pooling::Mean
        });
        let max_tokens = sentence
            .max_seq_length
            .unwrap_or(positions)
            .min(positions)
            .clamp(1, MAX_EMBED_TOKENS);
        // Truncation inside the tokenizer is post-processor aware: the EOS a
        // decoder embedder pools at (or BERT's [SEP]) survives the cut.
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: max_tokens,
                ..Default::default()
            }))
            .map_err(|e| ImportError::Parse {
                file: tok_path.to_path_buf(),
                reason: format!("truncation: {e}"),
            })?;
        tokenizer.with_padding(None);
        Ok(Self {
            encoder,
            tokenizer,
            normalize: sentence.normalize.unwrap_or(true),
            sentence,
            pooling,
            max_tokens,
        })
    }

    /// The experts it runs (their counts say which did); `None` without any.
    #[must_use]
    pub fn experts(&self) -> Option<std::sync::Arc<crate::nn::ExpertPool>> {
        crate::onboard::moe::pool(&self.encoder)
    }

    /// Width of the vectors this embedder returns.
    #[must_use]
    pub const fn dims(&self) -> usize {
        self.encoder.hidden
    }

    /// Longest input, in tokens, before truncation.
    #[must_use]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// How this checkpoint pools.
    #[must_use]
    pub const fn pooling(&self) -> Pooling {
        self.pooling
    }

    /// The sentence-transformers conventions it was loaded with.
    #[must_use]
    pub const fn sentence_config(&self) -> &SentenceConfig {
        &self.sentence
    }

    /// The prompt `kind` gets in front of it (empty when none).
    #[must_use]
    pub fn prompt(&self, kind: TextKind) -> &str {
        match kind {
            TextKind::Query => self.sentence.query_prompt(),
            TextKind::Document => self.sentence.document_prompt(),
        }
        .unwrap_or("")
    }

    /// `text` with the prompt `kind` gets, or with a custom task
    /// `instruction` in the checkpoint's own query-prompt shape. An
    /// instruction is ignored by an embedder that takes none.
    #[must_use]
    pub fn prompted(&self, text: &str, kind: TextKind, instruction: Option<&str>) -> String {
        let custom = instruction
            .filter(|_| kind == TextKind::Query)
            .and_then(|i| instructed_prompt(self.sentence.query_prompt()?, i));
        custom.map_or_else(
            || format!("{}{text}", self.prompt(kind)),
            |prefix| format!("{prefix}{text}"),
        )
    }

    /// Token ids for an already-prompted text, truncated to
    /// [`Self::max_tokens`], plus whether the cut happened.
    ///
    /// # Errors
    ///
    /// The tokenizer's own error, or an empty encoding.
    pub fn tokenize(&self, prompted: &str) -> Result<(Vec<u32>, bool), String> {
        let enc = self
            .tokenizer
            .encode(prompted, true)
            .map_err(|e| format!("tokenize: {e}"))?;
        let ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            return Err("the input tokenized to nothing".into());
        }
        Ok((ids, !enc.get_overflowing().is_empty()))
    }

    /// Embed `text` as a `kind`, with the checkpoint's prompt for that kind
    /// (or `instruction` in its place, for a query).
    ///
    /// # Errors
    ///
    /// A tokenizer error, or a failed device readback.
    pub async fn embed(
        &self,
        text: &str,
        kind: TextKind,
        instruction: Option<&str>,
        device: &Device,
    ) -> Result<Embedding, String> {
        let prompted = self.prompted(text, kind, instruction);
        self.embed_prompted(&prompted, device).await
    }

    /// Embed a text exactly as given — no prompt added. What an
    /// OpenAI/ollama-style API serves: those callers send the prompt
    /// themselves, as they would to any other server.
    ///
    /// # Errors
    ///
    /// A tokenizer error, or a failed device readback.
    pub async fn embed_prompted(
        &self,
        prompted: &str,
        device: &Device,
    ) -> Result<Embedding, String> {
        let (ids, truncated) = self.tokenize(prompted)?;
        let vector = self.embed_ids(&ids, device).await?;
        Ok(Embedding {
            vector,
            tokens: ids.len(),
            truncated,
        })
    }

    /// Embed pre-tokenized ids (truncated to [`Self::max_tokens`] here too,
    /// keeping the head: ids from a caller carry no post-processor to
    /// respect).
    ///
    /// # Errors
    ///
    /// An empty `ids`, or a failed device readback.
    pub async fn embed_ids(&self, ids: &[u32], device: &Device) -> Result<Vec<f32>, String> {
        if ids.is_empty() {
            return Err("empty token input".into());
        }
        let ids = &ids[..ids.len().min(self.max_tokens)];
        let out = crate::onboard::pool::embed(&self.encoder, ids, self.pooling, self.normalize, device);
        out.into_data_async()
            .await
            .map_err(|e| format!("embedding readback: {e:?}"))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("embedding readback: {e:?}"))
    }

    /// Embed every already-prompted text of `prompted`, in order, in
    /// padded batches through the trunk ([`crate::onboard::pool::embed_batch`])
    /// where the graph batches and each alone where it does not. Each
    /// vector is the one [`Self::embed_prompted`] returns for that text.
    ///
    /// # Errors
    ///
    /// A tokenizer error, or a failed device readback.
    pub async fn embed_many(&self, prompted: &[&str], device: &Device) -> Result<Vec<Embedding>, String> {
        let mut rows = Vec::with_capacity(prompted.len());
        let mut meta = Vec::with_capacity(prompted.len());
        for text in prompted {
            let (ids, truncated) = self.tokenize(text)?;
            meta.push((ids.len(), truncated));
            rows.push(ids);
        }
        let vectors = self.embed_rows(&rows, device).await?;
        Ok(vectors.into_iter().zip(meta).map(|(vector, (tokens, truncated))| Embedding { vector, tokens, truncated }).collect())
    }

    /// [`Self::embed_ids`] for a list, in order, batched as
    /// [`Self::embed_many`] is.
    ///
    /// # Errors
    ///
    /// An empty input in the list, or a failed device readback.
    pub async fn embed_ids_many(&self, inputs: &[&[u32]], device: &Device) -> Result<Vec<Vec<f32>>, String> {
        let rows: Vec<Vec<u32>> = inputs
            .iter()
            .map(|ids| {
                if ids.is_empty() {
                    return Err("empty token input".to_owned());
                }
                Ok(ids[..ids.len().min(self.max_tokens)].to_vec())
            })
            .collect::<Result<_, _>>()?;
        self.embed_rows(&rows, device).await
    }

    /// Tune this embedder's graph for this machine ([`crate::auto::tune_retrieval`]):
    /// its knobs raced and judged on [`crate::auto::RETRIEVAL_PROBES`]
    /// embedded as requests embed them — the query with its prompt, the
    /// documents with theirs — by ranking (the right document first) and
    /// by cosine against the exact vectors. `id` is the weights'
    /// [`crate::auto::file_id`]. A load that finds the picks cached applies
    /// them with [`Self::apply_picks`] instead of racing again.
    ///
    /// # Errors
    /// A probe text does not tokenize, or the sample fails.
    pub fn tune(&mut self, id: &str, device: &Device) -> Result<Vec<usize>, String> {
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for probe in crate::auto::RETRIEVAL_PROBES {
            rows.push(self.tokenize(&self.prompted(probe.query, TextKind::Query, None))?.0);
            for doc in probe.docs {
                rows.push(self.tokenize(&self.prompted(doc, TextKind::Document, None))?.0);
            }
        }
        let (pooling, normalize, dim) = (self.pooling, self.normalize, self.dims());
        let device = device.clone();
        let device_cb = device.clone();
        crate::auto::tune_retrieval(&mut self.encoder, id, "embed", &device, move |graph| {
            let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
            let flat = crate::onboard::pool::embed_batch(graph, &refs, pooling, normalize, &device_cb)
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .map_err(|e| format!("embedding readback: {e:?}"))?;
            let vectors: Vec<&[f32]> = flat.chunks_exact(dim).collect();
            let mut scores = Vec::with_capacity(crate::auto::RETRIEVAL_PROBES.len());
            let mut at = 0;
            for probe in crate::auto::RETRIEVAL_PROBES {
                let query = vectors[at];
                scores.push(probe.docs.iter().enumerate().map(|(i, _)| cosine(query, vectors[at + 1 + i])).collect());
                at += 1 + probe.docs.len();
            }
            let (mrr, top1) = crate::auto::retrieval_ranking(&scores);
            if crate::auto::trace_on() {
                eprintln!("mummu::auto: retrieval sample MRR {mrr:.4}");
            }
            Ok(crate::auto::Output::Parts(vec![
                crate::auto::Output::Task { correct: top1 },
                crate::auto::Output::Embeddings { rows: flat, dim },
            ]))
        })
    }

    /// Put this embedder at its cached tune picks, if it has them
    /// ([`crate::auto::apply_retrieval_picks`]): whether it did, so a load
    /// without them queues [`Self::tune`] behind it instead of waiting.
    #[must_use]
    pub fn apply_picks(&mut self, id: &str, device: &Device) -> bool {
        crate::auto::apply_retrieval_picks(&mut self.encoder, id, "embed", device)
    }

    /// The graph it runs, placed as a chat model's is
    /// ([`crate::onboard::place`]): split across host and accelerator by
    /// the one plan, and movable between requests with [`Self::follow`].
    #[must_use]
    pub fn graph(&self) -> &crate::onboard::Graph {
        &self.encoder
    }

    /// [`Self::graph`], to move it.
    pub fn graph_mut(&mut self) -> &mut crate::onboard::Graph {
        &mut self.encoder
    }

    /// Bytes of its weights the plan has on the accelerator; `None` when
    /// it was not placed (loaded whole, or on the host).
    #[must_use]
    pub fn held_on_card(&self) -> Option<u64> {
        crate::onboard::place::held(&self.encoder)
    }

    /// Follow the machine between requests, as a chat model does: at most
    /// `most` bytes of weights on the accelerator (`0` gives the card away
    /// whole — another program, or the chat model, needs it; the weights
    /// go home and stay resident there), the devices `host_slow` /
    /// `card_slow` times slower for other programs' work. Whether weights
    /// moved. Never call while a forward runs.
    pub fn follow(&mut self, most: u64, host_slow: f64, card_slow: f64) -> bool {
        let g = &mut self.encoder;
        crate::onboard::place::limit(g, most);
        crate::onboard::place::pressed(g, host_slow, card_slow);
        crate::onboard::place::due(g) && crate::onboard::place::after_request(g)
    }

    async fn embed_rows(&self, rows: &[Vec<u32>], device: &Device) -> Result<Vec<Vec<f32>>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        let out = crate::onboard::pool::embed_batch(&self.encoder, &refs, self.pooling, self.normalize, device);
        let flat = out
            .into_data_async()
            .await
            .map_err(|e| format!("embedding readback: {e:?}"))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("embedding readback: {e:?}"))?;
        Ok(flat.chunks_exact(self.dims()).map(<[f32]>::to_vec).collect())
    }
}

/// Cosine similarity of two vectors (their dot product when both are
/// unit-norm, which every normalizing embedder's are).
///
/// # Panics
///
/// When the lengths differ.
#[must_use]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine: length mismatch");
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mummu-embed-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The real files `harrier-oss-v1-0.6b` ships, verbatim.
    #[test]
    fn harrier_sentence_files_read_as_last_token_normalized_with_a_spaced_query() {
        let dir = scratch("harrier");
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},
                {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
                {"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#,
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            r#"{"word_embedding_dimension":1024,"pooling_mode_cls_token":false,
                "pooling_mode_mean_tokens":false,"pooling_mode_max_tokens":false,
                "pooling_mode_mean_sqrt_len_tokens":false,"pooling_mode_weightedmean_tokens":false,
                "pooling_mode_lasttoken":true,"include_prompt":true}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("config_sentence_transformers.json"),
            r#"{"prompts":{
                "web_search_query":"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
                "sts_query":"Instruct: Retrieve semantically similar text\nQuery: ",
                "bitext_query":"Instruct: Retrieve parallel sentences\nQuery: "},
                "default_prompt_name":null,"similarity_fn_name":"cosine"}"#,
        )
        .unwrap();
        let cfg = SentenceConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.pooling, Some(Pooling::LastToken));
        assert_eq!(cfg.normalize, Some(true));
        assert_eq!(
            cfg.query_prompt(),
            Some(
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
            )
        );
        assert_eq!(cfg.document_prompt(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dir_without_sentence_files_is_all_defaults() {
        let dir = scratch("bare");
        assert_eq!(
            SentenceConfig::from_dir(&dir).unwrap(),
            SentenceConfig::default()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unimplemented_or_ambiguous_pooling_is_refused_by_name() {
        let max = serde_json::json!({"pooling_mode_max_tokens": true});
        assert!(pooling_mode(&max).unwrap_err().contains("max_tokens"));
        let two =
            serde_json::json!({"pooling_mode_mean_tokens": true, "pooling_mode_cls_token": true});
        assert!(pooling_mode(&two).is_err());
        assert!(pooling_mode(&serde_json::json!({})).is_err());
        let mean = serde_json::json!({"pooling_mode_mean_tokens": true});
        assert_eq!(pooling_mode(&mean).unwrap(), Pooling::Mean);
    }

    /// The two decoder-embedder prompt shapes differ by one trailing space,
    /// and a custom instruction must keep each checkpoint's own byte.
    #[test]
    fn a_custom_instruction_keeps_the_checkpoints_own_query_suffix() {
        let qwen = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";
        let harrier = "Instruct: Retrieve semantically similar text\nQuery: ";
        assert_eq!(
            instructed_prompt(qwen, "Find the statute").as_deref(),
            Some("Instruct: Find the statute\nQuery:")
        );
        assert_eq!(
            instructed_prompt(harrier, "Find the statute").as_deref(),
            Some("Instruct: Find the statute\nQuery: ")
        );
        assert_eq!(instructed_prompt("query: ", "x"), None);
        assert_eq!(instructed_prompt("Instruct: a\nQuestion:", "x"), None);
    }

    #[test]
    fn a_traversing_module_path_is_ignored() {
        let modules = br#"[{"path":"../../etc","type":"sentence_transformers.models.Pooling"}]"#;
        assert_eq!(module_path(modules, "Pooling"), None);
        let ok = br#"[{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"}]"#;
        assert_eq!(module_path(ok, "Pooling").as_deref(), Some("1_Pooling"));
    }

    #[test]
    fn cosine_is_scale_free_and_bounded() {
        let a = [1.0, 2.0, 3.0];
        let b = [2.0, 4.0, 6.0];
        assert!((cosine(&a, &b) - 1.0).abs() < 1e-6);
        let c = [-1.0, -2.0, -3.0];
        assert!((cosine(&a, &c) + 1.0).abs() < 1e-6);
        assert!(cosine(&[0.0, 0.0], &[1.0, 0.0]).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_makes_unit_rows_and_leaves_zero_alone() {
        let device = crate::backend::cpu_device();
        let x = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vec![3.0f32, 4.0], [1, 2]),
            (&device, crate::backend::float_dtype(&device)),
        );
        let v = crate::onboard::pool::l2_normalize(x).into_data().try_to_vec::<f32>().unwrap();
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let z = Tensor::<2>::zeros([1, 2], &device);
        let v = crate::onboard::pool::l2_normalize(z).into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| x.is_finite() && *x == 0.0));
    }
}
