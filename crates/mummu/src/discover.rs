//! The models a user put in the models folder: each `<root>/<name>/` that
//! holds a GGUF or a safetensors checkpoint is one, called by its folder.
//!
//! What a model is comes from its own header, never from its name: whatever
//! [`crate::onboard`] takes is found, and what it does not take is kept with
//! the reason ([`Refused`]). A header is read once and again only when a file
//! in the folder changed (name, size, time, or which file it is), so looking on every request
//! costs a directory listing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::gguf::{GgufFile, GgufValue};
use crate::onboard::features::{Features, Output};
use crate::registry::{Architecture, FileFacts, ModelSpec, WeightFormat};
use crate::source::Stamp;
use crate::tok_config::{SpecialToken, TokenizerConfig};

/// Something in the models folder that is a model, and cannot be served.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Refused {
    pub name: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
enum Found {
    Model(Box<ModelSpec>),
    Refused(String),
    Nothing,
}

/// Every file that says what the folder holds: name, bytes, and whether it
/// is still the same file.
type Files = Vec<(String, u64, Stamp)>;
type Entry = Arc<Mutex<Option<(Files, Found)>>>;

static SEEN: Mutex<Option<HashMap<PathBuf, Entry>>> = Mutex::new(None);

/// The files of `dir` that matter, sorted by name. Links are followed;
/// hidden files (a download's or a copy's) and unfinished ones, which end in
/// `.part` or `.tmp`, are not here.
fn files(dir: &Path) -> Files {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Files = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let ext = Path::new(&name).extension()?.to_str()?;
            if name.starts_with('.') || !["gguf", "safetensors", "json", "jinja", "bin"].contains(&ext) {
                return None;
            }
            let m = std::fs::metadata(e.path()).ok().filter(std::fs::Metadata::is_file)?;
            Some((name, m.len(), Stamp::of(&m)))
        })
        .collect();
    out.sort();
    out
}

/// What `root` holds besides the `known` names: the models, and what could
/// not be one. A known name is looked at too where its folder lacks the
/// known files, to be served from what is there, and wherever its file says
/// how it is spoken to — which is every chat and embedding model, catalogue
/// entry or not.
pub(crate) fn discover(root: &Path, known: &[ModelSpec]) -> (Vec<ModelSpec>, Vec<Refused>) {
    let (mut models, mut refused) = (Vec::new(), Vec::new());
    let Ok(entries) = std::fs::read_dir(root) else { return (models, refused) };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        if name.starts_with('.') || known.iter().any(|s| s.name == name && !s.read_from_file() && s.is_installed(root)) {
            continue;
        }
        // A catalogue name installed as the catalogue says is read from the
        // catalogue's own file, not from a larger neighbour in its folder:
        // that file's template is the one it will be spoken to by.
        let own = known.iter().find(|s| s.name == name).and_then(|s| match &s.format {
            WeightFormat::Gguf { file } => Some(file.as_str()),
            WeightFormat::Safetensors => None,
        });
        let found = if path.is_dir() { look(&path, &name, own) } else { loose(&path) };
        match found {
            Found::Model(spec) => models.push(*spec),
            Found::Refused(reason) => refused.push(Refused { name, reason }),
            Found::Nothing => {}
        }
    }
    (models, refused)
}

/// A model file beside the folders, where nothing can be kept with it.
fn loose(path: &Path) -> Found {
    let is_model = path.extension().is_some_and(|e| e == "gguf") && !is_tower(&path.to_string_lossy());
    if is_model {
        Found::Refused("a model needs a folder of its own: move the file to <models folder>/<name>/, and <name> is what it is called".into())
    } else {
        Found::Nothing
    }
}

/// [`read`], from memory while nothing in `dir` changed.
fn look(dir: &Path, name: &str, own: Option<&str>) -> Found {
    let entry = Arc::clone(SEEN.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default().entry(dir.to_path_buf()).or_default());
    // Held over the read: whoever asks meanwhile waits for it instead of
    // reading the same header beside it.
    let mut entry = entry.lock().unwrap_or_else(PoisonError::into_inner);
    let now = files(dir);
    if let Some((then, found)) = entry.as_ref()
        && *then == now
    {
        return found.clone();
    }
    let found = match read(dir, name, &now, own) {
        Ok(Some(spec)) => {
            eprintln!("[mummu] found {name}: {}, {:?}", spec.family(), spec.task());
            Found::Model(Box::new(spec))
        }
        Ok(None) => Found::Nothing,
        Err(reason) => {
            eprintln!("[mummu] {name} in the models folder is not served: {reason}");
            Found::Refused(reason)
        }
    };
    *entry = Some((now, found.clone()));
    found
}

/// A vision tower: it belongs to the model beside it.
fn is_tower(file: &str) -> bool {
    file.to_ascii_lowercase().contains("mmproj")
}

/// The set and the number of a split file: `<set>-00001-of-00003.gguf`.
pub(crate) fn shard(file: &str) -> Option<(&str, u32)> {
    let (rest, count) = file.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (set, number) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (digits(count) && digits(number)).then(|| Some((set, number.parse().ok()?)))?
}

/// The model's GGUF among `files`, and its bytes over all shards; `own`,
/// the catalogue's file for this folder, where it is there, else of several
/// models the largest.
fn main_gguf(files: &Files, own: Option<&str>) -> Result<Option<(String, u64)>, String> {
    let mut sets: Vec<(String, Option<String>, u64)> = Vec::new();
    for (file, bytes, _) in files.iter().filter(|(f, ..)| f.ends_with(".gguf") && !is_tower(f)) {
        let (set, first) = shard(file).map_or((file.as_str(), true), |(set, n)| (set, n == 1));
        let first = first.then(|| file.clone());
        match sets.iter_mut().find(|(s, ..)| s == set) {
            Some((_, f, b)) => {
                *f = f.take().or(first);
                *b += bytes;
            }
            None => sets.push((set.to_owned(), first, *bytes)),
        }
    }
    let own_set = own.map(|f| shard(f).map_or(f, |(set, _)| set));
    let Some((set, first, bytes)) = sets
        .into_iter()
        .max_by(|a, b| (Some(a.0.as_str()) == own_set).cmp(&(Some(b.0.as_str()) == own_set)).then_with(|| a.2.cmp(&b.2)).then_with(|| b.0.cmp(&a.0)))
    else {
        return Ok(None);
    };
    first.map(|f| Some((f, bytes))).ok_or_else(|| format!("the first file of the split set '{set}' is missing"))
}

/// The model in `dir`; `None`: there is none.
fn read(dir: &Path, name: &str, files: &Files, own: Option<&str>) -> Result<Option<ModelSpec>, String> {
    let has = |f: &str| files.iter().any(|(n, ..)| n == f);
    let spec = |architecture, format, bytes, file| ModelSpec {
        name: name.to_owned(),
        repo: format!("local/{name}"),
        revision: "local".into(),
        architecture,
        format,
        files: Vec::new(),
        disk_bytes_estimate: bytes,
        file: Some(Arc::new(file)),
    };
    let found = if let Some((file, bytes)) = main_gguf(files, own)? {
        let (architecture, facts) = gguf(&dir.join(&file))?;
        spec(architecture, WeightFormat::Gguf { file }, bytes, facts)
    } else if has("config.json") && (has("model.safetensors") || has("model.safetensors.index.json") || has("pytorch_model.bin")) {
        if !has("tokenizer.json") {
            return Err("there is no tokenizer.json beside its weights".into());
        }
        // A single pytorch_model.bin is read as the state dict it is
        // (onboard::hf); only the sharded form is not.
        let bytes = files.iter().filter(|(f, ..)| f.ends_with(".safetensors") || *f == "pytorch_model.bin").map(|(_, b, _)| b).sum();
        let (architecture, facts) = checkpoint(dir)?;
        spec(architecture, WeightFormat::Safetensors, bytes, facts)
    } else if has("config.json") && has("pytorch_model.bin.index.json") {
        return Err("its weights are a sharded pytorch_model.bin set; the server takes safetensors, a single pytorch_model.bin, or a GGUF".into());
    } else {
        return Ok(None);
    };
    found.validate().map_err(|e| format!("{e}; a name is letters, digits, '.', '-' and '_'"))?;
    Ok(Some(found))
}

/// Does this network continue a text, or only encode one?
fn network(f: &GgufFile) -> Result<bool, String> {
    let x = Features::of(f)?;
    if x.given || !x.stem.is_empty() {
        return Err("it does not read text".into());
    }
    Ok(x.causal && x.output != Output::Hidden)
}

/// Do its own words say it scores a document against a query? Such a model
/// is an ordinary language model by its tensors.
fn ranks(words: &str) -> bool {
    let words = words.to_ascii_lowercase();
    words.contains("rerank") || words.contains("judge whether the document")
}

fn gguf(path: &Path) -> Result<(Architecture, FileFacts), String> {
    let f = GgufFile::open_sharded(path).map_err(|e| e.to_string())?;
    let text = |k: &str| f.get(k).and_then(GgufValue::as_str);
    let arch = f.architecture().ok_or("the header names no architecture")?.to_owned();
    if let Some(kind) = text("general.type").filter(|t| *t != "model") {
        return Err(format!("the file is of type '{kind}', not a model"));
    }
    let generative = network(&f)?;
    whole(&f)?;
    crate::tokenizer::tokenizer_from_gguf(&f)?;
    let token = |key: &str| {
        let id = f.get(&format!("tokenizer.ggml.{key}_token_id")).and_then(GgufValue::as_u64)?;
        let content = f.get("tokenizer.ggml.tokens")?.as_array()?.get(usize::try_from(id).ok()?)?.as_str()?.to_owned();
        Some(SpecialToken { content, id: u32::try_from(id).ok(), special: true })
    };
    let words = TokenizerConfig {
        bos_token: token("bos"),
        eos_token: token("eos"),
        pad_token: token("padding"),
        unk_token: token("unknown"),
        chat_template: text("tokenizer.chat_template").filter(|t| !t.trim().is_empty()).map(str::to_owned),
        ..TokenizerConfig::default()
    };
    let pooling = f.get(&format!("{arch}.pooling_type")).and_then(GgufValue::as_u64);
    let architecture = match pooling {
        Some(4) => {
            crate::rerank::Ranking::of(&f)?;
            Architecture::Qwen3Rerank
        }
        // Its template asks the question, and it has no rows to answer with.
        _ if words.chat_template.as_deref().is_some_and(ranks) => return Err(format!("a reranker's file needs {arch}.pooling_type 4 (rank) and its head's rows as 'cls.output.weight'")),
        Some(1..) => {
            crate::embed::SentenceConfig::from_gguf(&f)?;
            Architecture::Embedder
        }
        _ if !generative => Architecture::Embedder,
        _ => Architecture::generating(&arch),
    };
    Ok((architecture, FileFacts { arch, words }))
}

/// Is every tensor inside its file? A copy that stopped halfway is not.
fn whole(f: &GgufFile) -> Result<(), String> {
    let mut ends: HashMap<&Path, u64> = HashMap::new();
    for (i, t) in f.tensors.iter().enumerate() {
        let (path, at) = f.payload_location(i);
        let end = ends.entry(path).or_default();
        *end = (*end).max(at.saturating_add(t.offset).saturating_add(t.byte_len()));
    }
    for (path, end) in ends {
        let there = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        if there < end {
            return Err(format!("{} is not complete: {there} of {end} bytes", path.display()));
        }
    }
    Ok(())
}

fn checkpoint(dir: &Path) -> Result<(Architecture, FileFacts), String> {
    let config = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
    let config: serde_json::Value = serde_json::from_str(&config).map_err(|e| format!("config.json: {e}"))?;
    let class = config.get("architectures").and_then(|a| a.get(0)).and_then(serde_json::Value::as_str).unwrap_or_default();
    if class.ends_with("ForSequenceClassification") {
        return Err(format!(
            "{class}: a classifier's head is not implemented. A reranker is served from the checkpoint of a language model that \
             answers yes or no (Qwen3-Reranker), converted to a mixture of experts"
        ));
    }
    let words = if dir.join(crate::tok_config::FILE_NAME).is_file() {
        TokenizerConfig::from_dir(dir).map_err(|e| e.to_string())?
    } else {
        TokenizerConfig::default()
    };
    // A sentence-transformers checkpoint says how its rows become a vector,
    // or a score.
    let scores = dir.join("1_LogitScore").is_dir();
    let sentence = ["modules.json", "config_sentence_transformers.json"].iter().any(|f| dir.join(f).is_file());
    let named = [config.get("_name_or_path").and_then(serde_json::Value::as_str), words.chat_template.as_deref()].into_iter().flatten().any(ranks);
    let retrieval = scores || sentence || named;
    let f = crate::onboard::hf::open(dir, !retrieval && class.ends_with("ForCausalLM")).map_err(|e| e.to_string())?;
    let arch = f.architecture().unwrap_or_default().to_owned();
    let generative = network(&f)?;
    // It says it has a head of its own, and brings none: it is pooled.
    let headless = config.get("tie_word_embeddings").and_then(serde_json::Value::as_bool) == Some(false) && f.tensor("output.weight").is_none();
    let architecture = if scores || named {
        Architecture::Qwen3Rerank
    } else if sentence || !generative || headless {
        Architecture::Embedder
    } else {
        Architecture::generating(&arch)
    };
    Ok((architecture, FileFacts { arch, words }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::TestGguf;
    use crate::manage::ModelManager;
    use crate::onboard::toys::{Toy, VOCAB, Written, write};

    /// A models folder, gone when the test is.
    struct Root(PathBuf);
    impl Root {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("mummu-discover-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn put(&self, name: &str, file: &str, from: &Path) {
            std::fs::create_dir_all(self.0.join(name)).unwrap();
            std::fs::copy(from, self.0.join(name).join(file)).unwrap();
        }
        fn manager(&self) -> ModelManager {
            ModelManager::new(self.0.clone())
        }
        fn find(&self, name: &str) -> Option<ModelSpec> {
            self.manager().catalog().iter().find(|s| s.name == name).cloned()
        }
        fn why(&self, name: &str) -> String {
            self.manager().refusal(name).unwrap_or_default().to_owned()
        }
    }
    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn spoken(header: TestGguf) -> TestGguf {
        let tokens: Vec<String> = (0..VOCAB).map(|i| format!("w{i}")).collect();
        let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
        header
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", "qwen2")
            .kv_str_array("tokenizer.ggml.tokens", &tokens)
            .kv_i32_array("tokenizer.ggml.token_type", &[1; VOCAB])
            .kv_str_array("tokenizer.ggml.merges", &[])
    }

    /// `toy` as a file of architecture `arch`, with a tokenizer, a chat
    /// template and whatever `more` adds.
    fn file(mut toy: Toy, arch: &'static str, more: impl FnOnce(TestGguf) -> TestGguf) -> Written {
        toy.arch = arch;
        let made = toy.weights(&crate::backend::cpu_device());
        let tensors = toy.x.tensors().into_iter().map(|w| {
            let (dims, v) = made.stored(&w.name).expect("a toy's tensor");
            (w.name, dims, v)
        });
        write(more(spoken(toy.header()).kv_str("tokenizer.chat_template", "{{ messages[0].content }}")), tensors, false)
    }

    #[test]
    fn a_folder_is_a_model_under_its_name_whatever_its_architecture() {
        let root = Root::new("any");
        root.put("my-notes.v2", "weights.gguf", &file(Toy::plain(), "qwen2", |g| g));
        root.put("zorblax-7b", "z.gguf", &file(Toy::plain(), "zorblax", |g| g));
        let known = root.find("my-notes.v2").expect("found");
        assert_eq!((known.architecture, known.task()), (Architecture::Qwen2, crate::registry::Task::Generate));
        assert!(known.is_installed(&root.0));
        assert_eq!(known.gguf_path(&root.0), Some(root.0.join("my-notes.v2/weights.gguf")));
        let other = root.find("zorblax-7b").expect("no list of names decides");
        assert_eq!(other.architecture, Architecture::Other);
        assert_eq!(other.family(), "zorblax");
        assert_eq!(other.file.unwrap().words.chat_template.as_deref(), Some("{{ messages[0].content }}"));
        assert_eq!(root.manager().refused(), []);
    }

    #[test]
    fn towers_and_unfinished_files_are_no_models_and_bad_names_are_refused() {
        let root = Root::new("ignored");
        let toy = file(Toy::plain(), "qwen2", |g| g);
        for (name, f) in [("a", "mmproj-F16.gguf"), ("b", "m.gguf.part"), ("c", "m.gguf.tmp"), ("d", ".m.gguf")] {
            root.put(name, f, &toy);
            assert!(root.find(name).is_none() && root.why(name).is_empty(), "{f}");
        }
        root.put("a", "model.gguf", &toy);
        assert_eq!(root.find("a").unwrap().gguf_path(&root.0), Some(root.0.join("a/model.gguf")));
        root.put("two words", "m.gguf", &toy);
        assert!(root.find("two words").is_none());
        assert!(root.why("two words").contains("bad spec name"));
        std::fs::copy(&*toy, root.0.join("loose.gguf")).unwrap();
        assert!(root.why("loose.gguf").contains("folder of its own"));
        assert!(root.why("loose").contains("folder of its own"));
    }

    #[test]
    fn a_split_model_needs_every_file() {
        let root = Root::new("split");
        let toy = Toy::plain();
        let made = toy.weights(&crate::backend::cpu_device());
        let mut tensors: Vec<_> = toy
            .x
            .tensors()
            .into_iter()
            .map(|w| {
                let (dims, v) = made.stored(&w.name).unwrap();
                (w.name, dims, v)
            })
            .collect();
        let rest = tensors.split_off(tensors.len() / 2);
        root.put("s", "m-00001-of-00002.gguf", &write(spoken(toy.header()).kv_u32("split.count", 2), tensors, false));
        assert!(root.find("s").is_none());
        assert!(root.why("s").contains("00002-of-00002"), "{}", root.why("s"));
        root.put("s", "m-00002-of-00002.gguf", &write(TestGguf::new().kv_u32("split.count", 2), rest, false));
        assert_eq!(root.find("s").unwrap().format, WeightFormat::Gguf { file: "m-00001-of-00002.gguf".into() });
        std::fs::remove_file(root.0.join("s/m-00001-of-00002.gguf")).unwrap();
        assert!(root.why("s").contains("first file"));
    }

    #[test]
    fn a_change_in_the_folder_is_seen_and_no_change_reads_nothing() {
        let root = Root::new("change");
        assert!(root.find("m").is_none());
        root.put("m", "m.gguf", &file(Toy::plain(), "qwen2", |g| g));
        let first = root.find("m").unwrap();
        assert!(Arc::ptr_eq(first.file.as_ref().unwrap(), root.find("m").unwrap().file.as_ref().unwrap()), "read once");
        root.put("m", "m.gguf", &file(Toy::plain(), "another-name", |g| g));
        assert_eq!(root.find("m").unwrap().family(), "another-name");
        std::fs::remove_dir_all(root.0.join("m")).unwrap();
        assert!(root.find("m").is_none());
    }

    /// Neither its size nor its time says that a file is another one.
    #[test]
    fn a_file_of_the_same_size_and_time_is_seen_to_be_another() {
        let root = Root::new("twin");
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        for arch in ["zorblax", "blaxzor"] {
            root.put("m", "m.part", &file(Toy::plain(), arch, |g| g));
            let part = root.0.join("m/m.part");
            std::fs::File::options().write(true).open(&part).unwrap().set_modified(time).unwrap();
            std::fs::rename(&part, root.0.join("m/m.gguf")).unwrap();
            assert_eq!(root.find("m").unwrap().family(), arch);
        }
    }

    #[test]
    fn what_cannot_be_loaded_says_why() {
        let root = Root::new("why");
        root.put("one", "m.gguf", &file(Toy::plain(), "smollm3", |g| g));
        assert!(root.find("one").is_none());
        let why = crate::onboard::arch::facts("smollm3").unsupported.expect("no block for it yet");
        assert!(root.why("one").contains(why), "{}", root.why("one"));
        for dense in [Toy::plain().dense(), Toy::plain().plain_dense()] {
            root.put("dense", "m.gguf", &file(dense, "zorblax", |g| g));
            assert!(root.find("dense").is_none());
            assert!(root.why("dense").contains("must be converted to a mixture of experts first"), "{}", root.why("dense"));
        }
        let whole = file(Toy::plain(), "qwen2", |g| g);
        let bytes = std::fs::read(&*whole).unwrap();
        std::fs::create_dir_all(root.0.join("cut")).unwrap();
        std::fs::write(root.0.join("cut/m.gguf"), &bytes[..bytes.len() - 100]).unwrap();
        assert!(root.why("cut").contains("not complete"), "{}", root.why("cut"));
        let e = root.manager().install("one", |_| {}).unwrap_err();
        assert!(e.contains("models folder"), "{e}");
    }

    #[test]
    fn a_catalog_name_over_another_file_is_that_file() {
        let root = Root::new("catalog");
        let name = "olmoe-1b-7b-0125-instruct-q4km";
        root.put(name, "mine.gguf", &file(Toy::plain(), "zorblax", |g| g));
        let manager = root.manager();
        let same: Vec<_> = manager.catalog().iter().filter(|s| s.name == name).collect();
        assert_eq!(same.len(), 1);
        assert_eq!(same[0].format, WeightFormat::Gguf { file: "mine.gguf".into() });
        assert_eq!(same[0].family(), "zorblax");
        // Its own file, once there, is the one read — beside the other
        // file, not instead of it — and what it says is what the model is:
        // a catalogue name lends its file no template of its own.
        root.put(name, "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf", &file(Toy::plain(), "qwen2", |g| g));
        let own = root.find(name).unwrap();
        assert_eq!(own.format, WeightFormat::Gguf { file: "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf".into() });
        assert_eq!(own.family(), "qwen2");
        assert_eq!(own.file.unwrap().words.chat_template.as_deref(), Some("{{ messages[0].content }}"));
    }

    /// A converted language model of the catalogue is spoken to by the
    /// template in its file; a voice model is not looked for in it.
    #[test]
    fn an_installed_release_is_read_where_its_file_says_how_it_is_spoken_to() {
        use crate::registry::Task;
        let root = Root::new("release");
        let of = |t: Task| crate::registry::catalog().into_iter().find(|s| !s.files.is_empty() && s.task() == t).unwrap();
        let (chat, voice) = (of(Task::Generate), of(Task::Transcribe));
        for s in [&chat, &voice] {
            let WeightFormat::Gguf { file: name } = &s.format else { panic!("a GGUF") };
            root.put(&s.name, name, &file(Toy::plain(), "zorblax", |g| g));
        }
        let found = root.find(&chat.name).unwrap();
        assert_eq!(found.file.unwrap().words.chat_template.as_deref(), Some("{{ messages[0].content }}"));
        let found = root.find(&voice.name).unwrap();
        assert_eq!((found.task(), found.file), (Task::Transcribe, None));
        assert_eq!(root.manager().refused(), []);
        assert!(root.manager().pullable(&chat.name).unwrap().files == chat.files);
    }

    #[test]
    fn a_sharded_state_dict_is_refused_by_name_and_a_single_one_is_not() {
        let root = Root::new("bin");
        std::fs::create_dir_all(root.0.join("sharded")).unwrap();
        for f in ["config.json", "tokenizer.json", "pytorch_model.bin.index.json"] {
            std::fs::write(root.0.join("sharded").join(f), "{}").unwrap();
        }
        assert!(root.why("sharded").contains("sharded pytorch_model.bin"), "{}", root.why("sharded"));
        // A single bin goes to the checkpoint reader, whose own refusal
        // (here: no model_type) is what is reported — not a format refusal.
        std::fs::create_dir_all(root.0.join("single")).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::write(root.0.join("single").join(f), "{}").unwrap();
        }
        std::fs::write(root.0.join("single/pytorch_model.bin"), b"not a state dict").unwrap();
        assert!(!root.why("single").contains("safetensors or a GGUF"), "{}", root.why("single"));
    }

    #[test]
    fn a_model_that_pools_is_never_a_chat_model() {
        let root = Root::new("pool");
        root.put("e", "m.gguf", &file(Toy::plain(), "qwen3", |g| g.kv_u32("qwen3.pooling_type", 3)));
        assert_eq!(root.find("e").unwrap().task(), crate::registry::Task::Embed);
        // Ranked, without the rows that rank; asked a reranker's question,
        // and not said to rank.
        root.put("r", "m.gguf", &file(Toy::plain(), "qwen3", |g| g.kv_u32("qwen3.pooling_type", 4)));
        let mut asked = Toy::plain();
        asked.arch = "qwen3";
        let made = asked.weights(&crate::backend::cpu_device());
        let tensors = asked.x.tensors().into_iter().map(|w| made.stored(&w.name).map(|(d, v)| (w.name, d, v)).unwrap());
        root.put("n", "m.gguf", &write(spoken(asked.header()).kv_str("tokenizer.chat_template", "Judge whether the Document fits"), tensors, false));
        for name in ["r", "n"] {
            assert!(root.find(name).is_none() && root.why(name).contains("cls.output.weight"), "{name}: {}", root.why(name));
        }
        // What a model is called decides nothing.
        root.put("c", "m.gguf", &file(Toy::plain(), "qwen3", |g| g.kv_str("general.name", "Some Reranker")));
        assert_eq!(root.find("c").unwrap().task(), crate::registry::Task::Generate);
        root.put("bad", "m.gguf", &file(Toy::plain(), "qwen3", |g| g.kv_u32("qwen3.pooling_type", 3).kv_str("search.normalize", "no")));
        assert!(root.why("bad").contains("search.normalize"), "{}", root.why("bad"));
    }
}
