//! The model registry: declarative [`ModelSpec`]s and a small built-in
//! catalog of known-good models.
//!
//! Adding a model to Mummu is a manifest entry here (or an app-supplied
//! spec), not new code — the spec names the source repo, the architecture
//! that loads it, and the files it needs; `fetch` hands it to the P3
//! downloader, or to [`crate::release`] when its files are at addresses of
//! their own.

use std::path::{Path, PathBuf};

use crate::hub::{self, HubError, Progress};
use crate::release::{Part, Release};

/// What this checkpoint is, as the catalogue lists it: which task it serves.
/// Loading does not ask, and neither does talking to it once its file is on
/// disk: [`crate::onboard`] reads the features off the file, and the prompt
/// format is the file's own chat template. The name is only what a model
/// not yet downloaded is advertised by, and the fallback for a file that
/// carries no usable template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Architecture {
    /// Qwen2 / Qwen2.5 decoder tiers.
    Qwen2,
    /// Qwen3 dense decoder (per-head q/k norm, no qkv bias,
    /// decoupled `head_dim`); the function-calling tier (4B / 9B).
    Qwen3,
    /// LFM2 / LFM2.5 hybrid conv+attention.
    Lfm2,
    /// All-MiniLM: a BERT sentence embedder.
    MiniLm,
    /// `OLMoE` sparse mixture-of-experts decoder (the zoo's
    /// first `MoE`).
    Olmoe,
    /// Qwen3.5/3.8 hybrid: Gated `DeltaNet` linear
    /// attention + gated full attention every 4th layer.
    Qwen35,
    /// `embed::Embedder` over a Qwen3 trunk — a decoder embedder
    /// (`harrier-oss-v1`, `Qwen3-Embedding`): last-token pooling, an
    /// instruction on the query side, both read from the checkpoint's
    /// sentence-transformers files.
    Qwen3Embed,
    /// `rerank::Reranker` — a Qwen3-Reranker cross-encoder: the qwen3 causal
    /// LM scoring "yes" against "no" per (query, document) pair.
    Qwen3Rerank,
    /// Any other language model [`crate::onboard`] takes: it is spoken to by
    /// the chat template in its own file ([`ModelSpec::file`]).
    Other,
    /// Any other sentence embedder, pooled as its own file says.
    Embedder,
    /// Speech to text ([`crate::models::whisper`]).
    Transcriber,
    /// Text to speech ([`crate::models::kokoro`]).
    Speaker,
}

/// What a model is for — which API surface can serve it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    /// Chat / completion: a causal LM.
    Generate,
    /// Text → vector.
    Embed,
    /// (query, documents) → relevance scores.
    Rerank,
    /// Speech → text.
    Transcribe,
    /// Text → speech.
    Speak,
}

impl Architecture {
    /// The catalogue's word for a language model whose header says `arch`,
    /// where it has one. Nothing depends on there being one: the rest is
    /// read off the file.
    pub(crate) fn generating(arch: &str) -> Self {
        match arch {
            "qwen2" => Self::Qwen2,
            "qwen3" => Self::Qwen3,
            "qwen35" => Self::Qwen35,
            "lfm2" => Self::Lfm2,
            "olmoe" => Self::Olmoe,
            _ => Self::Other,
        }
    }

    /// The task every checkpoint of this architecture serves.
    #[must_use]
    pub const fn task(self) -> Task {
        match self {
            Self::Qwen2 | Self::Qwen3 | Self::Lfm2 | Self::Olmoe | Self::Qwen35 | Self::Other => {
                Task::Generate
            },
            Self::MiniLm | Self::Qwen3Embed | Self::Embedder => Task::Embed,
            Self::Qwen3Rerank => Task::Rerank,
            Self::Transcriber => Task::Transcribe,
            Self::Speaker => Task::Speak,
        }
    }
}

/// How the checkpoint's weights are stored — which fetch + load path a spec
/// takes.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WeightFormat {
    /// `config.json` + `tokenizer.json` + `model.safetensors` (or a shard
    /// index); fetched by [`hub::fetch_model`], loaded by [`crate::onboard::onboard_dir`].
    #[default]
    Safetensors,
    /// One self-contained `.gguf` file in the repo (config + tokenizer +
    /// weights in the metadata); loaded by [`crate::onboard::onboard_gguf`].
    Gguf {
        /// The file name inside the repo, e.g. `qwen2.5-1.5b-instruct-q4_k_m.gguf`.
        file: String,
    },
}

/// What a model found in the models folder says about itself (see
/// [`crate::discover`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFacts {
    /// `general.architecture`, or `model_type` of a `config.json`.
    pub arch: String,
    /// Its chat template and the tokens a template may name.
    pub words: crate::tok_config::TokenizerConfig,
}

/// A declarative model manifest entry.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelSpec {
    /// Short cache-dir-safe name, e.g. `qwen2.5-1.5b-instruct`.
    pub name: String,
    /// `HuggingFace` repo id (`owner/name`).
    pub repo: String,
    /// Git revision (tag, branch, or commit) — pin for reproducibility.
    pub revision: String,
    pub architecture: Architecture,
    /// Weight storage (absent in older manifests = safetensors).
    #[serde(default)]
    pub format: WeightFormat,
    /// Where its files are, when not in a `HuggingFace` repo: `repo` and
    /// `revision` then only say whose release it is (absent in older
    /// manifests = none).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<Release>,
    /// Rough on-disk size, for settings UIs and fit checks (0 = unknown).
    pub disk_bytes_estimate: u64,
    /// Read off the files of a model found in the models folder; `None` for
    /// a manifest entry.
    #[serde(skip)]
    pub file: Option<std::sync::Arc<FileFacts>>,
}

impl ModelSpec {
    /// Sanity for manifest entries (also the deserialization gate).
    ///
    /// # Errors
    ///
    /// A message when the name is empty or has characters outside
    /// `[A-Za-z0-9._-]`, the repo is not `owner/name`, the revision is
    /// empty, a GGUF file name is empty, absolute, contains `..`, or does
    /// not end in `.gguf`, or one of [`Self::files`] is refused by
    /// [`Release::validate`] or none of them can hold the weights.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty()
            || !self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(format!("bad spec name {:?}", self.name));
        }
        if !self.repo.contains('/') {
            return Err(format!("repo must be owner/name, got {:?}", self.repo));
        }
        if self.revision.is_empty() {
            return Err("revision must be non-empty (pin something)".into());
        }
        if let WeightFormat::Gguf { file } = &self.format {
            // Case-sensitive on purpose: the name is spliced verbatim into
            // the Hub URL, and `.GGUF` is not the same file there.
            let safe = !file.is_empty()
                && !file.contains("..")
                && !file.starts_with('/')
                && file.strip_suffix(".gguf").is_some();
            if !safe {
                return Err(format!("bad gguf file name {file:?}"));
            }
            if !self.files.is_empty() && !self.files.iter().any(|f| f.unpack || f.name == *file) {
                return Err(format!("{file:?} is not among the files of {}", self.name));
            }
        }
        self.files.iter().try_for_each(Release::validate)
    }

    /// What this model is for (see [`Architecture::task`]).
    #[must_use]
    pub const fn task(&self) -> Task {
        self.architecture.task()
    }

    /// The name of its architecture: the file's own word for a model found
    /// in the models folder, else the catalogue's.
    #[must_use]
    pub fn family(&self) -> String {
        self.file.as_ref().map_or_else(|| format!("{:?}", self.architecture).to_lowercase(), |f| f.arch.clone())
    }

    /// Is how it is spoken to, or pooled, read from its file once that is on
    /// disk ([`crate::discover`])? Of every chat and embedding model: the
    /// catalogue's name for one is data, and its file's own template is what
    /// it is spoken to by. Voice models are not read this way; nothing in
    /// their file is a prompt format.
    pub(crate) const fn read_from_file(&self) -> bool {
        matches!(self.task(), Task::Generate | Task::Embed)
    }

    /// Are its files on disk?
    #[must_use]
    pub fn is_installed(&self, models_root: &Path) -> bool {
        self.gguf_path(models_root).map_or_else(
            || {
                let has = |f: &str| self.dir(models_root).join(f).is_file();
                (has("model.safetensors") || has("model.safetensors.index.json") || has("pytorch_model.bin"))
                    && has("config.json")
                    && has("tokenizer.json")
            },
            |p| p.is_file(),
        )
    }

    /// The cache directory this model lives in under `models_root`.
    #[must_use]
    pub fn dir(&self, models_root: &Path) -> PathBuf {
        models_root.join(&self.name)
    }

    /// For a GGUF spec: the local path of the model file after [`Self::fetch`].
    #[must_use]
    pub fn gguf_path(&self, models_root: &Path) -> Option<PathBuf> {
        match &self.format {
            WeightFormat::Gguf { file } => Some(self.dir(models_root).join(file)),
            WeightFormat::Safetensors => None,
        }
    }

    /// The identity of the files its load reads. A file beside them that it
    /// does not read changes nothing.
    #[must_use]
    pub fn source(&self, models_root: &Path) -> crate::source::SourceId {
        let dir = self.dir(models_root);
        let there = |wanted: &dyn Fn(&str) -> bool| {
            let names = std::fs::read_dir(&dir).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok());
            let mut files: Vec<PathBuf> = names.filter(|n| wanted(n)).map(|n| dir.join(n)).collect();
            files.sort();
            files
        };
        let files = match &self.format {
            WeightFormat::Gguf { file } => match crate::discover::shard(file) {
                Some((set, _)) => there(&|n| crate::discover::shard(n).is_some_and(|(s, _)| s == set)),
                None => vec![dir.join(file)],
            },
            WeightFormat::Safetensors => there(&|n| {
                n.ends_with(".safetensors") || ["config.json", "tokenizer.json", "pytorch_model.bin", crate::tok_config::FILE_NAME].contains(&n)
            }),
        };
        crate::source::SourceId::of(&files)
    }

    /// Download this model into `models_root` (resumable, cache-first; see
    /// [`hub::fetch_model`] / [`hub::fetch_file`]) and return its directory,
    /// ready for [`crate::onboard::open`].
    ///
    /// # Errors
    ///
    /// Everything [`Release::fetch`] (files at addresses of their own),
    /// [`hub::fetch_model`] (safetensors) or [`hub::fetch_file`] (GGUF)
    /// returns — transport, I/O, a short or corrupt stream, a bad
    /// shard index — plus [`HubError::Io`] when the model directory cannot
    /// be created for a GGUF download.
    ///
    /// # Panics
    ///
    /// When the spec does not pass [`Self::validate`].
    pub fn fetch(
        &self,
        models_root: &Path,
        mut on_progress: impl FnMut(Progress<'_>),
    ) -> Result<PathBuf, HubError> {
        assert!(self.validate().is_ok(), "fetch of an invalid spec");
        let dir = self.dir(models_root);
        if !self.files.is_empty() {
            self.files.iter().try_for_each(|f| f.fetch(&dir, &mut on_progress))?;
            return Ok(dir);
        }
        match &self.format {
            WeightFormat::Safetensors => {
                hub::fetch_model(&self.repo, &self.revision, &dir, on_progress)
            }
            WeightFormat::Gguf { file } => {
                let url = hub::hub_file_url(&self.repo, &self.revision, file);
                std::fs::create_dir_all(&dir).map_err(|e| HubError::Io {
                    path: dir.clone(),
                    reason: e.to_string(),
                })?;
                hub::fetch_file(&url, &dir.join(file), on_progress)?;
                Ok(dir)
            }
        }
    }
}

/// The built-in catalog: the models Mummu has ported and parity-verified (or
/// is actively gating — see the ROADMAP P2 checklist for each one's status).
#[must_use]
pub fn catalog() -> Vec<ModelSpec> {
    let mut entries = olmoe_entries();
    entries.extend(converted());
    entries.extend(voices());
    debug_assert!(
        entries.iter().all(|s| s.validate().is_ok()),
        "built-in catalog must validate"
    );
    entries
}

/// The zoo's first `MoE`: 64 experts, 8 active per token (1B active / 7B
/// total). Resident-everything first cut — ~28 GB dequantized to f32, sized
/// for the CPU backend (128 GB reference machine).
fn olmoe_entries() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            name: "olmoe-1b-7b-0125-instruct-q4km".into(),
            repo: "allenai/OLMoE-1B-7B-0125-Instruct-GGUF".into(),
            revision: "main".into(),
            architecture: Architecture::Olmoe,
            format: WeightFormat::Gguf {
                file: "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf".into(),
            },
            files: Vec::new(),
            disk_bytes_estimate: 4_210_000_000,
            file: None,
        },
        // The same MoE from its HF source: 3 bf16 safetensors shards + an
        // index, with the 64 experts stored separately. They become rows
        // of the expert pool like the stacked ones.
        ModelSpec {
            name: "olmoe-1b-7b-0125-instruct".into(),
            repo: "allenai/OLMoE-1B-7B-0125-Instruct".into(),
            revision: "main".into(),
            architecture: Architecture::Olmoe,
            format: WeightFormat::Safetensors,
            files: Vec::new(),
            disk_bytes_estimate: 13_800_000_000,
            file: None,
        },
    ]
}

/// Whose release the converted models are, and where its files are served.
const RELEASES: &str = "basic-automation/mummu-models";

/// A model whose weights are `weights` (or are in it, when it is a tar) in
/// release `tag`, as `parts` of (bytes, sha256): one is served under its own
/// name, several with `.part0`, `.part1`… after it.
fn released(tag: &str, name: &str, architecture: Architecture, asset: &str, sha256: &str, parts: &[(u64, &str)]) -> ModelSpec {
    let unpack = asset.ends_with(".tar");
    let url = |i: usize| {
        let part = if parts.len() > 1 { format!(".part{i}") } else { String::new() };
        format!("https://github.com/{RELEASES}/releases/download/{tag}/{asset}{part}")
    };
    let parts: Vec<Part> = parts.iter().enumerate().map(|(i, (bytes, sha256))| Part { url: url(i), bytes: *bytes, sha256: (*sha256).into() }).collect();
    ModelSpec {
        name: name.into(),
        repo: RELEASES.into(),
        revision: tag.into(),
        architecture,
        format: WeightFormat::Gguf { file: if unpack { "model.gguf" } else { asset }.into() },
        disk_bytes_estimate: parts.iter().map(|p| p.bytes).sum(),
        files: vec![Release { name: asset.into(), sha256: sha256.into(), unpack, parts }],
        file: None,
    }
}

/// Small language models converted to mixtures of experts. Their own files
/// say what they are and how they are spoken to.
fn converted() -> Vec<ModelSpec> {
    let model = |name: &str, sha256: &str, parts: &[(u64, &str)]| {
        released("lowdown-moe-v2", name, Architecture::Other, &format!("{name}.gguf"), sha256, parts)
    };
    vec![
        model("lfm2.5-350m-q4km-moe-v2", "18ac6aad09579e33332111a24e4521e3fa98bd3e24cad99ae6712d569fa5352b", &[(1_345_575_904, "18ac6aad09579e33332111a24e4521e3fa98bd3e24cad99ae6712d569fa5352b")]),
        model("gemma-3-270m-it-q4km-moe-v2", "a49acfe84525a43802578bc58ba9eb5049edfac042479a46e4e270fcf71c06ae", &[(634_336_128, "a49acfe84525a43802578bc58ba9eb5049edfac042479a46e4e270fcf71c06ae")]),
        model(
            "qwen2.5-0.5b-instruct-q4km-moe-v2",
            "d9561e1df245b7abb740df9bff569c5e61b6240291eca6bed044139dbed2b0a7",
            &[
                (1_900_000_000, "37bd51db5babe8f4c718b9849719827a921fe82a0a59654aa31d6bf36026619f"),
                (260_455_136, "0e336143845d1d652ca787d19bf49d680b0b4daeb942360a975e346402b73090"),
            ],
        ),
        model(
            "qwen3.5-0.8b-q4km-moe-v2",
            "2066428a53e61e6338c7e9ba8eb601756c60cf74fe15091cbe3b607b4395074e",
            &[
                (1_900_000_000, "7309361d8973efaaafa6abbab38a4d714e42d228c476be9f3d45c38d46b4dba1"),
                (333_397_152, "9d25bd2905f50f02fe6dc3301c1013b106fff28506a8830248e95460a46703a0"),
            ],
        ),
        model(
            "lfm2.5-1.2b-q4km-moe-v2",
            "4dc704ce8b681ee2b1ad7d69ff5aa5468307f2f96c1afeb1a1b2f9b58644295e",
            &[
                (1_900_000_000, "3294e24993c089c5712ebfcb6e96cc5945af6f8aafb1a85d3a8e49e8b809246e"),
                (1_900_000_000, "4cbc5f4842b3b6038d0faf728e75f2dbb20d37832aa978b50cb7841cd274e2c5"),
                (901_137_344, "64fa12843ec4a8dee522e5d0097ebf9ac79027aa683388bf43516ff08127bf25"),
            ],
        ),
        model(
            "gemma-3-1b-it-q4km-moe-v2",
            "6dea228504817162cf48ede6e8289f4136191383bd3f48cda458b421601034b3",
            &[
                (1_900_000_000, "b4e042eb19e77d1961952e3f43faad0f00390cee8909c2761816ebb4adadc5dd"),
                (1_900_000_000, "49802ec35458fe9bb4b2c5dfa9340b139a43a1215f15a86da07821f49cd4e7b6"),
                (516_019_456, "5f011c11ee06a705111bfc3ad5b60fc119317fb4fe3b6a7b3d41e891dc922177"),
            ],
        ),
    ]
}

/// The converted voice models: a tar each, of the GGUF and what is read
/// beside it.
fn voices() -> Vec<ModelSpec> {
    let model = |name: &str, architecture, bytes, sha256: &str| {
        released("voice-moe-v1", name, architecture, &format!("{name}.tar"), sha256, &[(bytes, sha256)])
    };
    vec![
        model("whisper-tiny.en-moe", Architecture::Transcriber, 153_671_680, "b44d55aae89d22c0a6f2c3b7a5ab854feb6ed1645c08b9f5790c77c83842e33f"),
        model("whisper-base.en-moe", Architecture::Transcriber, 293_201_920, "f8ba26a95dbb1668952eaa823bdeee671c2f98cf9d830e10b12a61bd47c154b8"),
        model("whisper-small.en-moe", Architecture::Transcriber, 970_577_920, "d097a33b750a76252ba6c38e559e7ad9b5e5a5a355cc4a4935b1f2ef54b27be0"),
        model("kokoro-82m-moe", Architecture::Speaker, 326_092_800, "270c9c18eacbc86c155ec2269740a605f18636155c3773325153a991ad46a221"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_follow_the_architecture() {
        assert_eq!(Architecture::MiniLm.task(), Task::Embed);
        assert_eq!(Architecture::Qwen3Embed.task(), Task::Embed);
        assert_eq!(Architecture::Qwen3Rerank.task(), Task::Rerank);
        assert_eq!(Architecture::Qwen3.task(), Task::Generate);
        assert_eq!(serde_json::to_string(&Task::Rerank).unwrap(), r#""rerank""#);
    }

    #[test]
    fn builtin_catalog_validates_and_names_are_unique() {
        let cat = catalog();
        assert!(!cat.is_empty());
        for spec in &cat {
            spec.validate().unwrap_or_else(|e| panic!("{e}"));
        }
        let mut names: Vec<&str> = cat.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), cat.len(), "duplicate names in the catalog");
    }

    #[test]
    fn spec_dir_is_rooted_and_named() {
        let spec = &catalog()[0];
        let dir = spec.dir(Path::new("root/models"));
        assert_eq!(dir, Path::new("root/models").join(&spec.name));
    }

    #[test]
    fn traversal_names_are_rejected() {
        let mut spec = catalog()[0].clone();
        spec.name = "../escape".into();
        assert!(spec.validate().is_err(), "path traversal must not validate");
    }

    #[test]
    fn bare_repo_is_rejected() {
        let mut spec = catalog()[0].clone();
        spec.repo = "qwen".into();
        assert!(spec.validate().is_err());
    }

    #[test]
    fn specs_round_trip_through_json() {
        let spec = &catalog()[0];
        let json = serde_json::to_string(spec).unwrap();
        let back: ModelSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.name, spec.name);
        assert_eq!(back.architecture, spec.architecture);
    }

    #[test]
    fn gguf_specs_round_trip_and_old_manifests_default_to_safetensors() {
        let gguf = catalog()
            .into_iter()
            .find(|s| matches!(s.format, WeightFormat::Gguf { .. }))
            .expect("catalog has a gguf entry");
        let json = serde_json::to_string(&gguf).unwrap();
        let back: ModelSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.format, gguf.format);
        let file = match &gguf.format {
            WeightFormat::Gguf { file } => file.clone(),
            WeightFormat::Safetensors => unreachable!(),
        };
        assert_eq!(
            gguf.gguf_path(Path::new("root")),
            Some(Path::new("root").join(&gguf.name).join(file))
        );

        // A manifest written before `format` existed still deserializes.
        let old = r#"{"name":"m","repo":"a/b","revision":"main",
                      "architecture":"Qwen2","disk_bytes_estimate":1}"#;
        let back: ModelSpec = serde_json::from_str(old).unwrap();
        assert_eq!(back.format, WeightFormat::Safetensors);
        assert_eq!(back.gguf_path(Path::new("root")), None);
        assert!(back.files.is_empty());
        back.validate().unwrap();
        // And one from a repo is still written as it was.
        assert!(!serde_json::to_string(&catalog()[0]).unwrap().contains("files"));
    }

    /// What is published as converted, each file with its checksum, the parts
    /// as long as the whole; the names in the release's own spelling.
    #[test]
    fn converted_models_come_from_their_release() {
        let from: Vec<ModelSpec> = catalog().into_iter().filter(|s| !s.files.is_empty()).collect();
        assert_eq!(from.len(), 10);
        for s in &from {
            let [f] = &s.files[..] else { panic!("{}: one file each", s.name) };
            assert_eq!(f.bytes(), s.disk_bytes_estimate);
            for (i, p) in f.parts.iter().enumerate() {
                let part = if f.parts.len() > 1 { format!(".part{i}") } else { String::new() };
                assert_eq!(p.url, format!("https://github.com/{}/releases/download/{}/{}{part}", s.repo, s.revision, f.name));
            }
            let back: ModelSpec = serde_json::from_str(&serde_json::to_string(s).unwrap()).unwrap();
            assert_eq!(back.files, s.files);
        }
        let of = |t: Task| from.iter().filter(|s| s.task() == t).count();
        assert_eq!((of(Task::Generate), of(Task::Transcribe), of(Task::Speak)), (6, 3, 1));
    }

    #[test]
    fn files_without_a_checksum_or_out_of_the_folder_are_rejected() {
        let good = catalog().into_iter().find(|s| s.files.first().is_some_and(|f| f.parts.len() > 1)).unwrap();
        good.validate().unwrap();
        let bad: [fn(&mut Release); 8] = [
            |f| f.sha256.clear(),
            |f| f.parts[1].sha256.truncate(40),
            |f| f.parts[0].sha256.make_ascii_uppercase(),
            |f| f.parts[0].bytes = 0,
            |f| f.parts[0].bytes = u64::MAX,
            |f| f.parts[0].url = "http://example.com/x".into(),
            |f| f.parts.clear(),
            |f| f.name = "../x.gguf".into(),
        ];
        for (i, change) in bad.iter().enumerate() {
            let mut s = good.clone();
            change(&mut s.files[0]);
            assert!(s.validate().is_err(), "{i}");
            assert!(s.files[0].validate().is_err(), "{i}");
        }
        let mut other = good;
        other.format = WeightFormat::Gguf { file: "another.gguf".into() };
        assert!(other.validate().unwrap_err().contains("not among the files"));
    }

    #[test]
    fn bad_gguf_file_names_are_rejected() {
        let mut spec = catalog()[0].clone();
        for bad in ["", "../up.gguf", "/abs.gguf", "weights.bin"] {
            spec.format = WeightFormat::Gguf { file: bad.into() };
            assert!(spec.validate().is_err(), "{bad:?} must not validate");
        }
        spec.format = WeightFormat::Gguf {
            file: "ok-model.q4_k_m.gguf".into(),
        };
        assert!(spec.validate().is_ok());
    }
}
