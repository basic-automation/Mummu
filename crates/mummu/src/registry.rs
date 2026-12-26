//! The model registry: declarative [`ModelSpec`]s and a small built-in
//! catalog of known-good models.
//!
//! Adding a model to Mummu is a manifest entry here (or an app-supplied
//! spec), not new code — the spec names the source repo, the architecture
//! that loads it, and the files it needs; `fetch` hands it to the P3
//! downloader.

use std::path::{Path, PathBuf};

use crate::hub::{self, HubError, Progress};

/// What this checkpoint is, as the catalogue lists it: which task it serves
/// and how it is talked to. Loading does not ask: [`crate::onboard`] reads the
/// features off the file.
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
    /// empty, or a GGUF file name is empty, absolute, contains `..`, or does
    /// not end in `.gguf`.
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
        }
        Ok(())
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

    /// Are its files on disk?
    #[must_use]
    pub fn is_installed(&self, models_root: &Path) -> bool {
        self.gguf_path(models_root).map_or_else(
            || {
                let has = |f: &str| self.dir(models_root).join(f).is_file();
                (has("model.safetensors") || has("model.safetensors.index.json"))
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
                n.ends_with(".safetensors") || ["config.json", "tokenizer.json", crate::tok_config::FILE_NAME].contains(&n)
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
    /// Everything [`hub::fetch_model`] (safetensors) or [`hub::fetch_file`]
    /// (GGUF) returns — transport, I/O, a short or corrupt stream, a bad
    /// shard index — plus [`HubError::Io`] when the model directory cannot
    /// be created for a GGUF download.
    ///
    /// # Panics
    ///
    /// When the spec does not pass [`Self::validate`].
    pub fn fetch(
        &self,
        models_root: &Path,
        on_progress: impl FnMut(Progress<'_>),
    ) -> Result<PathBuf, HubError> {
        assert!(self.validate().is_ok(), "fetch of an invalid spec");
        let dir = self.dir(models_root);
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
    let entries = olmoe_entries();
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
            disk_bytes_estimate: 13_800_000_000,
            file: None,
        },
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
