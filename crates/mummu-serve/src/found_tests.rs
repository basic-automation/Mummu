//! Models put in the models folder, through the handlers the routers serve:
//! a file of an architecture no code here names is found, listed and chatted
//! with by the template it brings.

use mummu::chat::{ToolSpec, Turn};
use mummu::registry::{Architecture, ModelSpec};
use serde_json::{Value, json};

use crate::engine::{self, BackendChoice, test_support};
use crate::test_seams::{self, Scratch};

/// Its architecture is a word that is nowhere else.
const ARCH: &str = "zorblax";
const VOCAB: usize = 100;
/// The tokens a template below names.
const SPECIAL: [&str; 4] = ["<s>", "</s>", "<turn>", "</turn>"];
/// A format of its own, and no system turns.
const TEMPLATE: &str = "{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}\
    {{ raise_exception('System role not supported') }}{% endif %}<turn>\
    {{ 'model' if m.role == 'assistant' else m.role }}\n{{ m.content }}</turn>\n{% endfor %}\
    {% if add_generation_prompt %}<turn>model\n{% endif %}";

/// A GGUF, written by hand.
#[derive(Default)]
struct Gguf {
    keys: Vec<u8>,
    count: u64,
}

impl Gguf {
    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    fn key(&mut self, key: &str, kind: u32) -> &mut Vec<u8> {
        self.count += 1;
        Self::text(&mut self.keys, key);
        self.keys.extend(kind.to_le_bytes());
        &mut self.keys
    }
    fn str(mut self, key: &str, v: &str) -> Self {
        Self::text(self.key(key, 8), v);
        self
    }
    fn int(mut self, key: &str, v: u32) -> Self {
        self.key(key, 4).extend(v.to_le_bytes());
        self
    }
    fn float(mut self, key: &str, v: f32) -> Self {
        self.key(key, 6).extend(v.to_le_bytes());
        self
    }
    fn strs(mut self, key: &str, v: &[String]) -> Self {
        let out = self.key(key, 9);
        out.extend(8u32.to_le_bytes());
        out.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|s| Self::text(out, s));
        self
    }
    fn ints(mut self, key: &str, v: &[i32]) -> Self {
        let out = self.key(key, 9);
        out.extend(5u32.to_le_bytes());
        out.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|i| out.extend(i.to_le_bytes()));
        self
    }
    /// With F32 `tensors` of small made-up values: other ones for each `seed`.
    fn file(self, tensors: &[(String, Vec<u64>)], seed: u64) -> Vec<u8> {
        let (mut table, mut data) = (Vec::new(), Vec::<u8>::new());
        for (i, (name, dims)) in tensors.iter().enumerate() {
            data.resize(data.len().next_multiple_of(32), 0);
            Self::text(&mut table, name);
            table.extend(u32::try_from(dims.len()).expect("few").to_le_bytes());
            dims.iter().for_each(|d| table.extend(d.to_le_bytes()));
            table.extend(0u32.to_le_bytes());
            table.extend((data.len() as u64).to_le_bytes());
            for k in 0..dims.iter().product::<u64>() {
                let small = f32::from(u8::try_from((k * 7 + i as u64 * 13) % 11).expect("small"));
                let v = if name.ends_with("norm.weight") {
                    1.0
                } else if seed == 0 {
                    (small - 5.0) * 0.02
                } else {
                    // splitmix64, so that no two rows are alike.
                    let mut z = (seed << 40 | (i as u64) << 24 | k).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    (f32::from(u16::try_from((z ^ (z >> 31)) >> 48).expect("16 bits")) / 65535.0 - 0.5) * 0.5
                };
                data.extend(v.to_le_bytes());
            }
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend(self.count.to_le_bytes());
        out.extend(self.keys);
        out.extend(table);
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(data);
        out
    }
}

/// A two-layer model with llama's tensors, called `arch` by its header.
fn model(arch: &str, template: Option<&str>) -> Vec<u8> {
    Make::seeded(0).model(arch, template)
}

/// What sets one [`model`] apart from another of the same shape.
#[derive(Clone, Copy)]
struct Make {
    /// Of its weights.
    seed: u64,
    /// Its ordinary tokens in the opposite order.
    reversed: bool,
    pooling: Option<u32>,
    /// A reranker's rows, and its prompt.
    ranks: Option<&'static str>,
    /// Its feed-forward layers whole instead of in 4 experts.
    dense: bool,
    /// How many of 4 experts run, says its header; 0: it says nothing.
    top_k: u32,
}

impl Make {
    const fn seeded(seed: u64) -> Self {
        Self { seed, reversed: false, pooling: None, ranks: None, dense: false, top_k: 2 }
    }

    fn model(self, arch: &str, template: Option<&str>) -> Vec<u8> {
        // Every byte's own token, so any text encodes; then the special ones.
        let mut tokens: Vec<String> = ('!'..='~').map(String::from).collect();
        tokens.extend(["Ġ", "Ċ"].map(String::from));
        if self.reversed {
            tokens.reverse();
        }
        tokens.extend(SPECIAL.map(String::from));
        assert_eq!(tokens.len(), VOCAB);
        let types: Vec<i32> = (0..VOCAB).map(|i| if i < VOCAB - SPECIAL.len() { 1 } else { 3 }).collect();
        let k = |s: &str| format!("{arch}.{s}");
        let id = |t: &str| u32::try_from(tokens.iter().position(|x| x == t).expect("a token")).expect("small");
        let mut g = Gguf::default()
            .str("general.architecture", arch)
            .int(&k("block_count"), 2)
            .int(&k("embedding_length"), 32)
            .int(&k("feed_forward_length"), 64)
            .int(&k("attention.head_count"), 2)
            .int(&k("attention.head_count_kv"), 1)
            .int(&k("context_length"), 512)
            .float(&k("attention.layer_norm_rms_epsilon"), 1e-6)
            .float(&k("rope.freq_base"), 1e4)
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen2")
            .int("tokenizer.ggml.bos_token_id", id("<s>"))
            .int("tokenizer.ggml.eos_token_id", id("</s>"))
            .strs("tokenizer.ggml.tokens", &tokens)
            .ints("tokenizer.ggml.token_type", &types)
            .strs("tokenizer.ggml.merges", &[]);
        if self.top_k > 0 {
            g = g.int(&k("expert_count"), 4).int(&k("expert_used_count"), self.top_k);
        }
        if let Some(t) = template {
            g = g.str("tokenizer.chat_template", t);
        }
        if let Some(kind) = self.pooling {
            g = g.int(&k("pooling_type"), kind);
        }
        let mut tensors = vec![
            ("token_embd.weight".to_owned(), vec![32, VOCAB as u64]),
            ("output_norm.weight".to_owned(), vec![32]),
            ("output.weight".to_owned(), vec![32, VOCAB as u64]),
        ];
        for l in 0..2 {
            for (name, dims) in [
                ("attn_norm", vec![32]),
                ("ffn_norm", vec![32]),
                ("attn_q", vec![32, 32]),
                ("attn_k", vec![32, 16]),
                ("attn_v", vec![32, 16]),
                ("attn_output", vec![32, 32]),
            ] {
                tensors.push((format!("blk.{l}.{name}.weight"), dims));
            }
            let ffn = if self.dense {
                vec![("ffn_gate", vec![32, 64]), ("ffn_up", vec![32, 64]), ("ffn_down", vec![64, 32])]
            } else {
                vec![("ffn_gate_inp", vec![32, 4]), ("ffn_gate_exps", vec![32, 64, 4]), ("ffn_up_exps", vec![32, 64, 4]), ("ffn_down_exps", vec![64, 32, 4])]
            };
            tensors.extend(ffn.into_iter().map(|(name, dims)| (format!("blk.{l}.{name}.weight"), dims)));
        }
        if let Some(prompt) = self.ranks {
            g = g.strs(&k("classifier.output_labels"), &["yes", "no"].map(String::from)).str("tokenizer.chat_template.rerank", prompt);
            tensors.push(("cls.output.weight".to_owned(), vec![32, 2]));
        }
        g.file(&tensors, self.seed)
    }
}

/// A models folder served on the CPU, put away with the test.
struct Folder {
    root: Scratch,
    _serial: tokio::sync::MutexGuard<'static, ()>,
}

impl Folder {
    async fn new(name: &str) -> Self {
        let serial = crate::progress_serial().await;
        crate::recovery::reset_for_tests();
        test_support::reset();
        crate::shim::forget_tags();
        let root = Scratch::new(name);
        test_seams::set_models_root(Some(root.path().to_path_buf()));
        test_seams::set_backend(Some(BackendChoice::Cpu));
        Self { root, _serial: serial }
    }
    fn put(&self, name: &str, bytes: &[u8]) {
        let dir = self.root.path().join(name);
        std::fs::create_dir_all(&dir).expect("folder");
        // As a download or a copy ends: under its name all at once.
        std::fs::write(dir.join("whatever.gguf.part"), bytes).expect("file");
        std::fs::rename(dir.join("whatever.gguf.part"), dir.join("whatever.gguf")).expect("in place");
    }
    fn find(&self, name: &str) -> ModelSpec {
        let m = crate::manager_of(self.root.path());
        m.catalog().iter().find(|s| s.name == name).cloned().unwrap_or_else(|| panic!("{name}: {:?}", m.refused()))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        test_support::reset();
        test_seams::set_models_root(None);
        test_seams::set_backend(None);
        crate::shim::forget_tags();
        mummu::progress::idle();
    }
}

/// One request over a real connection to `router`: its status and body.
async fn call(router: axum::Router, path: &str, body: Option<Value>) -> (u16, String) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let at = listener.local_addr().expect("address");
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let (method, body) = body.map_or(("GET", String::new()), |b| ("POST", b.to_string()));
    let mut s = tokio::net::TcpStream::connect(at).await.expect("connects");
    // 1.0: the answer is not chunked, and ends with the connection.
    let head = format!("{method} {path} HTTP/1.0\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    s.write_all(head.as_bytes()).await.expect("sent");
    let mut out = Vec::new();
    s.read_to_end(&mut out).await.expect("answered");
    server.abort();
    let out = String::from_utf8_lossy(&out).into_owned();
    let (head, body) = out.split_once("\r\n\r\n").expect("a head");
    (head.split(' ').nth(1).and_then(|s| s.parse().ok()).expect("a status"), body.trim().to_owned())
}

async fn native(path: &str, body: Option<Value>) -> (u16, String) {
    call(crate::router(), path, body).await
}

async fn ollama(path: &str, body: Option<Value>) -> (u16, String) {
    call(crate::ollama_router(), path, body).await
}

fn ask(model: &str) -> Value {
    json!({
        "model": model, "stream": false,
        "messages": [{"role": "user", "content": "Hi there"}],
        "options": {"temperature": 0, "num_predict": 3, "max_tokens": 3},
        "max_tokens": 3,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_of_an_unnamed_architecture_is_listed_and_chats_on_every_surface() {
    let f = Folder::new("found").await;
    f.put("my-zorblax", &model(ARCH, Some(TEMPLATE)));
    let (_, listed) = native("/api/models", None).await;
    let listed: Value = serde_json::from_str(&listed).expect("json");
    let it = listed["models"].as_array().expect("a list").iter().find(|m| m["name"] == "my-zorblax").expect("listed");
    assert_eq!((&it["architecture"], &it["installed"]), (&json!(ARCH), &json!(true)));
    let (_, tags) = ollama("/api/tags", None).await;
    let tags: Value = serde_json::from_str(&tags).expect("json");
    assert_eq!(tags["models"][0]["name"], "my-zorblax");
    assert_eq!(tags["models"][0]["details"]["family"], ARCH);
    let (_, v1) = ollama("/v1/models", None).await;
    assert!(v1.contains("my-zorblax"), "{v1}");
    let (status, show) = ollama("/api/show", Some(json!({"model": "my-zorblax:latest"}))).await;
    let show: Value = serde_json::from_str(&show).expect("json");
    assert_eq!((status, &show["capabilities"]), (200, &json!(["completion"])));

    let (status, sse) = native("/api/chat", Some(ask("my-zorblax"))).await;
    assert!(status == 200 && sse.contains("\"type\":\"done\""), "{sse}");
    for path in ["/api/chat", "/v1/chat/completions"] {
        let (status, answer) = ollama(path, Some(ask("my-zorblax"))).await;
        assert_eq!(status, 200, "{path}: {answer}");
    }
    let (status, answer) = ollama("/api/generate", Some(json!({"model": "my-zorblax", "prompt": "Hi", "stream": false, "options": {"num_predict": 2}}))).await;
    assert_eq!(status, 200, "{answer}");

    // Its template takes no system turn, and that is what the client hears.
    let mut with_system = ask("my-zorblax");
    with_system["messages"] = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]);
    for (status, e) in [
        native("/api/chat", Some(with_system.clone())).await,
        ollama("/api/chat", Some(with_system.clone())).await,
        ollama("/v1/chat/completions", Some(with_system)).await,
    ] {
        assert!(status == 400 && e.contains("System role not supported"), "{status} {e}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_template_it_completes_and_does_not_chat() {
    let f = Folder::new("bare").await;
    f.put("base", &model(ARCH, None));
    assert_eq!(test_support::prompt(&f.find("base"), &[Turn::user("Once upon")], &[], false).as_deref(), Ok("Once upon"));
    let (status, answer) = ollama("/api/generate", Some(json!({"model": "base", "prompt": "Once", "stream": false, "options": {"num_predict": 2}}))).await;
    assert_eq!(status, 200, "{answer}");
    for (status, e) in [
        native("/api/chat", Some(ask("base"))).await,
        ollama("/api/chat", Some(ask("base"))).await,
        ollama("/v1/chat/completions", Some(ask("base"))).await,
    ] {
        assert!(status == 400 && e.contains("no chat_template") && e.contains("/api/generate"), "{status} {e}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn what_is_not_supported_is_listed_with_its_reason_and_answers_with_it() {
    let f = Folder::new("refused").await;
    // The first is a name of the catalogue's.
    let names = ["olmoe-1b-7b-0125-instruct-q4km", "smol"];
    for name in names {
        f.put(name, &model("smollm3", None));
    }
    let why = "layers without rotary positions";
    let (_, listed) = native("/api/models", None).await;
    let listed: Value = serde_json::from_str(&listed).expect("json");
    for (i, name) in names.into_iter().enumerate() {
        assert_eq!(listed["refused"][i]["name"], name);
        assert!(listed["refused"][i]["reason"].as_str().is_some_and(|r| r.contains(why)), "{listed}");
        for (status, e) in [
            native("/api/chat", Some(ask(name))).await,
            ollama("/api/chat", Some(ask(name))).await,
            ollama("/v1/chat/completions", Some(ask(name))).await,
            ollama("/api/show", Some(json!({"model": name}))).await,
            ollama("/api/embed", Some(json!({"model": name, "input": "x"}))).await,
        ] {
            assert!(status == 400 && e.contains(why), "{name}: {status} {e}");
        }
    }
    // What the name downloads is still there to be downloaded.
    assert!(crate::manager_of(f.root.path()).pullable("olmoe-1b-7b-0125-instruct-q4km").is_ok());
    let (status, e) = ollama("/api/pull", Some(json!({"model": "nobody-has-this"}))).await;
    assert!(status == 404 && e.contains("models folder"), "{status} {e}");
}

/// A dense model is never served: neither found in the folder nor put under a
/// name of the catalogue's, nor called a mixture by its header; and the
/// client is told why. A mixture whose router runs every expert is one (no
/// limit on how many run, user 2026-12-27): it is listed to run.
#[tokio::test(flavor = "multi_thread")]
async fn a_dense_model_is_listed_as_refused_and_never_answers() {
    let f = Folder::new("dense").await;
    let of = |dense, top_k| Make { dense, top_k, ..Make::seeded(1) }.model(ARCH, Some(TEMPLATE));
    let names = ["olmoe-1b-7b-0125-instruct-q4km", "whole", "claims"];
    names.iter().zip([of(true, 0), of(true, 0), of(true, 2)]).for_each(|(n, bytes)| f.put(n, &bytes));
    f.put("every", &of(false, 4));
    let loads = test_support::loads();
    let why = "must be converted to a mixture of experts first";
    let (_, listed) = native("/api/models", None).await;
    let listed: Value = serde_json::from_str(&listed).expect("json");
    assert!(listed["models"].as_array().is_some_and(|m| m.iter().any(|m| m["name"] == "every")), "every expert on is listed to run: {listed}");
    assert!(!listed["refused"].as_array().is_some_and(|r| r.iter().any(|r| r["name"] == "every")), "{listed}");
    for name in names {
        let said = listed["refused"].as_array().and_then(|r| r.iter().find(|r| r["name"] == name)).unwrap_or_else(|| panic!("{name} in {listed}"));
        assert!(said["reason"].as_str().is_some_and(|r| r.contains(why)), "{listed}");
        for (status, e) in [
            native("/api/chat", Some(ask(name))).await,
            ollama("/api/chat", Some(ask(name))).await,
            ollama("/v1/chat/completions", Some(ask(name))).await,
            ollama("/api/generate", Some(json!({"model": name, "prompt": "Hi", "stream": false}))).await,
            ollama("/api/embed", Some(json!({"model": name, "input": "x"}))).await,
        ] {
            assert!(status == 400 && e.contains(why), "{name}: {status} {e}");
        }
    }
    assert_eq!(test_support::loads(), loads, "nothing was loaded");
}

/// A dense search model is refused wherever search asks: by its name, and
/// when a request names none and it is all there is.
#[tokio::test(flavor = "multi_thread")]
async fn a_dense_search_model_is_refused_by_every_search_request() {
    let f = Folder::new("dense-search").await;
    // Pooled, as harrier; ranked, as Qwen3-Reranker's GGUF.
    f.put("finder", &Make { dense: true, top_k: 0, pooling: Some(3), ..Make::seeded(1) }.model("qwen3", None));
    f.put("ranker", &Make { dense: true, top_k: 0, pooling: Some(4), ..Make::seeded(1) }.model("qwen3", None));
    let loads = test_support::loads();
    let why = "must be converted to a mixture of experts first";
    let docs = json!(["one", "two"]);
    for (path, body) in [
        ("/api/embed", json!({"model": "finder", "input": "x"})),
        ("/v1/embeddings", json!({"model": "finder", "input": "x"})),
        ("/v1/rerank", json!({"model": "ranker", "query": "q", "documents": docs})),
        ("/v1/rerank", json!({"query": "q", "documents": docs})),
        ("/api/rag", json!({"query": "q", "documents": docs, "embed_model": "finder"})),
        ("/api/rag", json!({"query": "q", "documents": docs, "rerank_model": "ranker"})),
        ("/api/rag", json!({"query": "q", "documents": docs})),
    ] {
        let named = body.get("model").or(body.get("embed_model")).or(body.get("rerank_model")).is_some();
        let (status, e) = if path == "/api/rag" { native(path, Some(body.clone())).await } else { ollama(path, Some(body.clone())).await };
        assert!(status == if named { 400 } else { 409 } && e.contains(why), "{path} {body}: {status} {e}");
    }
    assert_eq!(test_support::loads(), loads, "nothing was loaded");
}

/// A reranker's GGUF of experts is found, is the one a request that names none
/// gets, and is no chat model; an instruction it has no place for is refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_rerankers_file_of_experts_is_served() {
    let f = Folder::new("ranks").await;
    f.put("ranker", &Make { pooling: Some(4), ranks: Some("Q: {query} D: {document} A:"), ..Make::seeded(1) }.model("qwen3", None));
    let docs = json!(["one", "two and more", "three"]);
    for body in [json!({"model": "ranker", "query": "q", "documents": docs}), json!({"query": "q", "documents": docs})] {
        let (status, said) = ollama("/v1/rerank", Some(body)).await;
        assert_eq!(status, 200, "{said}");
        let said: Value = serde_json::from_str(&said).expect("json");
        let scores: Vec<f64> = said["results"].as_array().expect("results").iter().map(|r| r["relevance_score"].as_f64().expect("a score")).collect();
        assert!(scores.len() == 3 && scores.iter().all(|s| (0.0..=1.0).contains(s)) && scores.windows(2).all(|w| w[0] >= w[1]), "{said}");
    }
    let (status, e) = ollama("/v1/rerank", Some(json!({"model": "ranker", "query": "q", "documents": docs, "instruction": "x"}))).await;
    assert!(status == 400 && e.contains("search.instruction"), "{status} {e}");
    let (status, e) = ollama("/api/generate", Some(json!({"model": "ranker", "prompt": "Hi", "stream": false}))).await;
    assert!(status == 400 && e.contains("reranker"), "{status} {e}");
}

/// The text `model` answers with, greedily.
async fn answer(model: &str, json: bool) -> String {
    let mut body = json!({"model": model, "prompt": "Hi there", "stream": false, "options": {"temperature": 0, "num_predict": 12}});
    if json {
        body["format"] = json!("json");
    }
    let (status, said) = ollama("/api/generate", Some(body)).await;
    assert_eq!(status, 200, "{said}");
    serde_json::from_str::<Value>(&said).expect("json")["response"].as_str().expect("text").to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_replaced_under_a_resident_model_is_loaded_for_the_next_request() {
    let f = Folder::new("replaced").await;
    let (old, new) = (Make::seeded(1).model(ARCH, Some(TEMPLATE)), Make::seeded(2).model(ARCH, Some(TEMPLATE)));
    f.put("new", &new);
    let want = answer("new", false).await;
    f.put("m", &old);
    assert_ne!(answer("m", false).await, want);
    // Another file beside it changes nothing about the model.
    std::fs::write(f.root.path().join("m/notes.json"), b"{}").expect("file");
    let loads = test_support::loads();
    answer("m", false).await;
    assert_eq!(test_support::loads(), loads, "still resident");
    f.put("m", &new);
    assert_eq!(answer("m", false).await, want);
    assert_eq!(test_support::loads(), loads + 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_replaced_under_a_resident_embedder_is_loaded_for_the_next_request() {
    let f = Folder::new("embedder").await;
    let make = |seed| Make { pooling: Some(1), ..Make::seeded(seed) }.model(ARCH, None);
    let vector = |model: &'static str| async move {
        let (status, said) = ollama("/api/embed", Some(json!({"model": model, "input": "Hi there"}))).await;
        assert_eq!(status, 200, "{said}");
        let said: Value = serde_json::from_str(&said).expect("json");
        serde_json::from_value::<Vec<f32>>(said["embeddings"][0].clone()).expect("a vector")
    };
    let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
    f.put("new", &make(2));
    let want = vector("new").await;
    f.put("m", &make(1));
    assert!(!near(&vector("m").await, &want), "the two models differ");
    f.put("m", &make(2));
    assert!(near(&vector("m").await, &want));
}

#[tokio::test(flavor = "multi_thread")]
async fn json_mode_reads_the_vocabulary_of_the_file_that_is_there() {
    let f = Folder::new("vocabulary").await;
    let old = Make::seeded(1).model(ARCH, Some(TEMPLATE));
    let new = Make { reversed: true, ..Make::seeded(1) }.model(ARCH, Some(TEMPLATE));
    f.put("new", &new);
    let want = answer("new", true).await;
    f.put("m", &old);
    answer("m", true).await;
    // Nothing else of the old file is left.
    assert!(engine::unload_all());
    std::fs::remove_dir_all(f.root.path().join("m")).expect("removed");
    f.put("m", &new);
    assert_eq!(answer("m", true).await, want);
}

/// The prompt is what the file's template writes; a family's renderer is
/// kept exactly where it writes the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_spoken_to_by_the_template_in_its_file() {
    let f = Folder::new("voice").await;
    let turns = [Turn::user("Hi")];
    f.put("z", &model(ARCH, Some(TEMPLATE)));
    assert_eq!(test_support::prompt(&f.find("z"), &turns, &[], false).as_deref(), Ok("<s><turn>user\nHi</turn>\n<turn>model\n"));

    // ChatML as the Qwen3 family writes it, thinking switch and tool
    // convention included.
    let chatml = "{% if tools %}<tool_call>{{ tools | tojson }}</tool_call>\n{% endif %}\
        {% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n\
        {% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}";
    f.put("same", &model("qwen3", Some(chatml)));
    let same = f.find("same");
    assert_eq!(same.architecture, Architecture::Qwen3);
    assert!(!test_support::own(&same) && engine::calls_of(&same).is_some() && engine::thinks_of(&same));

    // The same prompt from a template that shows no tool convention: the
    // family name lends it no tools, and it is spoken to as itself.
    let notools = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n\
        {% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}";
    f.put("notools", &model("qwen3", Some(notools)));
    let notools = f.find("notools");
    assert!(test_support::own(&notools) && engine::calls_of(&notools).is_none() && engine::thinks_of(&notools));

    // A fine-tune of the same family that is spoken to in another way.
    f.put("tuned", &model("qwen3", Some(TEMPLATE)));
    let tuned = f.find("tuned");
    assert!(test_support::own(&tuned) && engine::calls_of(&tuned).is_none() && !engine::thinks_of(&tuned));
    assert_eq!(test_support::prompt(&tuned, &turns, &[], false).as_deref(), Ok("<s><turn>user\nHi</turn>\n<turn>model\n"));

    // Thinking and tools of an unnamed one are read off its template: the
    // block a template opens is left for the model to open.
    let able = "{% if tools %}Answer calls as <tool_call>JSON</tool_call>: {{ tools | tojson }}\n{% endif %}\
        {% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}[assistant]{% if enable_thinking %}<think>\n{% endif %}";
    f.put("able", &model(ARCH, Some(able)));
    let able = f.find("able");
    assert!(engine::thinks_of(&able) && engine::calls_of(&able).is_some_and(|c| c.open == "<tool_call>"));
    assert_eq!(test_support::prompt(&able, &turns, &[], true).as_deref(), Ok("[user]Hi[assistant]"));
    let tool = ToolSpec { name: "weather".into(), description: String::new(), parameters: json!({}) };
    let offered = test_support::prompt(&able, &turns, &[tool], false).expect("renders");
    assert!(offered.contains("\"name\": \"weather\"") || offered.contains("\"name\":\"weather\""), "{offered}");
}
