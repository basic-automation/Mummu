//! A BERT-class encoder, whole, for its conversion (MiniLM and its kin):
//! word, position and token-type embeddings with a norm, then per layer
//! bidirectional attention and an ungated feed-forward part with biases
//! (exact gelu), each added back and normed after (post-LN). Every
//! feed-forward part is a layer of the conversion.
//!
//! Read from a Hugging Face checkpoint through [`crate::onboard::hf`] (never
//! the runtime's loader), and written back as a mixture of experts in the
//! Whisper style ([`write`]): a shared expert and the experts packed at their
//! true widths, every expert on. [`Routed`] runs such a file with `k` experts
//! chosen per token, for judging ([`super::rank`]).

use std::collections::HashMap;
use std::path::Path;

use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use super::kokoro::Dict;
use super::teacher::{Ffn, Watch};
use super::whisper::Ln;
use crate::embed::Pooling;
use crate::gguf::{GgufFile, GgufValue};

#[derive(Clone)]
struct Layer {
    q: (Tensor<2>, Tensor<1>),
    k: (Tensor<2>, Tensor<1>),
    v: (Tensor<2>, Tensor<1>),
    o: (Tensor<2>, Tensor<1>),
    attn_norm: Ln,
    /// `up` and `down`; `gate` repeats `up` (no gate here).
    ffn: Ffn,
    up_b: Tensor<1>,
    down_b: Tensor<1>,
    out_norm: Ln,
}

/// A whole encoder, in f32.
pub struct Encoder {
    pub width: usize,
    pub inter: usize,
    heads: usize,
    eps: f64,
    embed: Tensor<2>,
    pos: Tensor<2>,
    types: Tensor<2>,
    embed_norm: Ln,
    layers: Vec<Layer>,
    /// `general.architecture` of the checkpoint (`bert`).
    pub arch: String,
    pub device: Device,
}

fn lin(x: &Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    x.clone().matmul(w.clone().transpose().unsqueeze())
}

fn lin_b(x: &Tensor<3>, (w, b): &(Tensor<2>, Tensor<1>)) -> Tensor<3> {
    let n = b.dims()[0];
    lin(x, w) + b.clone().reshape([1, 1, n])
}

fn number(f: &GgufFile, key: &str) -> Result<f64, String> {
    match f.get(key) {
        Some(GgufValue::U64(v)) => Ok(*v as f64),
        Some(GgufValue::U32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::I32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::F32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::F64(v)) => Ok(*v),
        _ => Err(format!("{key} is not a number in {}", f.path.display())),
    }
}

/// Every tensor of `f` as f32, by its GGUF name, dimensions outermost first.
///
/// # Errors
/// A tensor cannot be read.
pub fn read_all(f: &GgufFile) -> Result<Dict, String> {
    let mut d = Dict::new();
    for t in &f.tensors {
        let dims: Vec<usize> = t.dims.iter().rev().map(|&v| v as usize).collect();
        d.insert(t.name.clone(), (dims, f.read_tensor_f32(&t.name).map_err(|e| format!("{}: {e}", t.name))?));
    }
    Ok(d)
}

/// Every tensor of a converted file, its down parts without the zero units
/// layout v3 pads each expert with.
///
/// # Errors
/// A tensor cannot be read, or a down part is not the size its widths say.
pub fn read_converted(f: &GgufFile) -> Result<Dict, String> {
    let mut d = read_all(f)?;
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let experts = number(f, &format!("{arch}.expert_count"))? as usize;
    let lengths: Vec<usize> = u32s(f, &format!("{arch}.expert_feed_forward_lengths"))?.into_iter().map(|w| w as usize).collect();
    super::rank::v3::unpad_dict(&mut d, &lengths, experts, "up")?;
    Ok(d)
}

/// The header numbers an encoder needs: heads and the norms' epsilon.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub heads: usize,
    pub eps: f64,
}

impl Shape {
    /// From a header (the checkpoint's, or a converted file's, which keeps it).
    ///
    /// # Errors
    /// A number is missing.
    pub fn of(f: &GgufFile) -> Result<(String, Self), String> {
        let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
        let heads = number(f, &format!("{arch}.attention.head_count"))? as usize;
        let eps = number(f, &format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-12);
        Ok((arch, Self { heads, eps }))
    }
}

impl Encoder {
    /// The checkpoint in `dir`.
    ///
    /// # Errors
    /// The directory is not a BERT-class checkpoint.
    pub fn open(dir: &Path, device: &Device) -> Result<Self, String> {
        let f = crate::onboard::hf::open_dense_source(dir).map_err(|e| e.to_string())?;
        let (arch, shape) = Shape::of(&f)?;
        Self::from_dict(&read_all(&f)?, arch, shape, device)
    }

    /// From tensors by GGUF name (a checkpoint's, or a converted file rebuilt by [`dense_from_file`]).
    ///
    /// # Errors
    /// A tensor is missing or of the wrong rank.
    pub fn from_dict(d: &Dict, arch: String, shape: Shape, device: &Device) -> Result<Self, String> {
        let get = |name: &str| d.get(name).ok_or_else(|| format!("{name} is missing"));
        let w1 = |name: &str| -> Result<Tensor<1>, String> {
            let (dims, v) = get(name)?;
            if dims.len() != 1 {
                return Err(format!("{name} is {dims:?}, not a vector"));
            }
            Ok(Tensor::from_data(TensorData::new(v.clone(), [dims[0]]), device))
        };
        let w2 = |name: &str| -> Result<Tensor<2>, String> {
            let (dims, v) = get(name)?;
            if dims.len() != 2 {
                return Err(format!("{name} is {dims:?}, not a matrix"));
            }
            Ok(Tensor::from_data(TensorData::new(v.clone(), [dims[0], dims[1]]), device))
        };
        let ln = |p: &str| Ok::<_, String>(Ln(w1(&format!("{p}.weight"))?, w1(&format!("{p}.bias"))?));
        let wb = |p: &str| Ok::<_, String>((w2(&format!("{p}.weight"))?, w1(&format!("{p}.bias"))?));
        let mut layers = Vec::new();
        while d.contains_key(&format!("blk.{}.ffn_up.weight", layers.len())) {
            let p = format!("blk.{}", layers.len());
            let up = w2(&format!("{p}.ffn_up.weight"))?;
            layers.push(Layer {
                q: wb(&format!("{p}.attn_q"))?,
                k: wb(&format!("{p}.attn_k"))?,
                v: wb(&format!("{p}.attn_v"))?,
                o: wb(&format!("{p}.attn_output"))?,
                attn_norm: ln(&format!("{p}.attn_output_norm"))?,
                ffn: Ffn { gate: up.clone(), up, down: w2(&format!("{p}.ffn_down.weight"))? },
                up_b: w1(&format!("{p}.ffn_up.bias"))?,
                down_b: w1(&format!("{p}.ffn_down.bias"))?,
                out_norm: ln(&format!("{p}.layer_output_norm"))?,
            });
        }
        if layers.is_empty() {
            return Err("no blk.0.ffn_up.weight: not an encoder".into());
        }
        let embed = w2("token_embd.weight")?;
        let [_, width] = embed.dims();
        if width % shape.heads != 0 {
            return Err(format!("width {width} is not a multiple of {} heads", shape.heads));
        }
        Ok(Self {
            width,
            inter: layers[0].ffn.up.dims()[0],
            heads: shape.heads,
            eps: shape.eps,
            embed,
            pos: w2("position_embd.weight")?,
            types: w2("token_types.weight")?,
            embed_norm: ln("token_embd_norm")?,
            layers,
            arch,
            device: device.clone(),
        })
    }

    /// The same model on the autodiff device over the same buffers.
    #[must_use]
    pub fn on_autodiff(&self) -> Self {
        fn a<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
            Tensor::from_inner(t.clone())
        }
        let ln = |l: &Ln| Ln(a(&l.0), a(&l.1));
        let wb = |(w, b): &(Tensor<2>, Tensor<1>)| (a(w), a(b));
        Self {
            width: self.width,
            inter: self.inter,
            heads: self.heads,
            eps: self.eps,
            embed: a(&self.embed),
            pos: a(&self.pos),
            types: a(&self.types),
            embed_norm: ln(&self.embed_norm),
            layers: self
                .layers
                .iter()
                .map(|w| Layer {
                    q: wb(&w.q),
                    k: wb(&w.k),
                    v: wb(&w.v),
                    o: wb(&w.o),
                    attn_norm: ln(&w.attn_norm),
                    ffn: Ffn { gate: a(&w.ffn.gate), up: a(&w.ffn.up), down: a(&w.ffn.down) },
                    up_b: a(&w.up_b),
                    down_b: a(&w.down_b),
                    out_norm: ln(&w.out_norm),
                })
                .collect(),
            arch: self.arch.clone(),
            device: self.device.clone().autodiff(),
        }
    }

    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    #[must_use]
    pub fn ffn(&self, l: usize) -> &Ffn {
        &self.layers[l].ffn
    }

    /// Longest input the position table holds.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos.dims()[0]
    }

    fn norm(&self, w: &Ln, x: Tensor<3>) -> Tensor<3> {
        let d = w.0.dims()[0];
        let mean = x.clone().mean_dim(2);
        let c = x - mean;
        let var = c.clone().powi_scalar(2).mean_dim(2);
        c * (var + self.eps).sqrt().recip() * w.0.clone().reshape([1, 1, d]) + w.1.clone().reshape([1, 1, d])
    }

    /// Token ids `[1, t]` (one segment, type 0) to the first state `[1, t, width]`.
    pub fn embed(&self, ids: &Tensor<2, Int>) -> Tensor<3> {
        let [n, t] = ids.dims();
        let w = self.width;
        let x = self.embed.clone().select(0, ids.clone().reshape([n * t])).reshape([n, t, w])
            + self.pos.clone().slice([0..t, 0..w]).unsqueeze()
            + self.types.clone().slice([0..1, 0..w]).unsqueeze();
        self.norm(&self.embed_norm, x)
    }

    fn attend(&self, w: &Layer, x: &Tensor<3>) -> Tensor<3> {
        let [n, t, d] = x.dims();
        let (h, hd) = (self.heads, d / self.heads);
        let split = |y: Tensor<3>| y.reshape([n, t, h, hd]).swap_dims(1, 2);
        let q = split(lin_b(x, &w.q));
        let k = split(lin_b(x, &w.k));
        let v = split(lin_b(x, &w.v));
        let p = activation::softmax(q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt(), 3);
        lin_b(&p.matmul(v).swap_dims(1, 2).reshape([n, t, d]), &w.o)
    }

    /// The neurons of layer `l` for its input `x` (the state after attention and its norm).
    pub fn fire(&self, l: usize, x: &Tensor<3>) -> Tensor<3> {
        let w = &self.layers[l];
        activation::gelu(lin_b(x, &(w.ffn.up.clone(), w.up_b.clone())))
    }

    /// The dense feed-forward part of layer `l`, output bias included, telling `watch`.
    fn dense(&self, l: usize, h: &Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let w = &self.layers[l];
        let f = watch.nudge(l, self.fire(l, h));
        watch.fired(l, h, &f);
        let d = w.down_b.dims()[0];
        f.matmul(w.ffn.down.clone().transpose().unsqueeze()) + w.down_b.clone().reshape([1, 1, d])
    }

    /// Layer `l` around a feed-forward part `ffn` (given the state after
    /// attention and its norm; returns the part's output, bias included).
    pub fn layer(&self, l: usize, x: Tensor<3>, ffn: impl FnOnce(&Tensor<3>) -> Tensor<3>) -> Tensor<3> {
        let w = &self.layers[l];
        let h = self.norm(&w.attn_norm, x.clone() + self.attend(w, &x));
        let y = ffn(&h);
        self.norm(&w.out_norm, h + y)
    }

    /// The state after the last layer, `[1, t, width]`.
    pub fn body(&self, ids: &Tensor<2, Int>, watch: &mut impl Watch) -> Tensor<3> {
        let mut x = self.embed(ids);
        for l in 0..self.layers.len() {
            x = self.layer(l, x, |h| self.dense(l, h, watch));
            watch.after(l, &x);
        }
        x
    }

    /// The same with `k` experts of `moe` chosen per token at every layer
    /// (every expert when `k` is the expert count).
    pub fn routed_body(&self, ids: &Tensor<2, Int>, moe: &Routed, k: usize) -> Tensor<3> {
        let mut x = self.embed(ids);
        for l in 0..self.layers.len() {
            x = self.layer(l, x, |h| moe.ffn(l, h, k));
        }
        x
    }
}

impl super::trace::Body for Encoder {
    fn layers(&self) -> usize {
        self.layers.len()
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn ffn(&self, l: usize) -> Ffn {
        self.layers[l].ffn.clone()
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3> {
        Encoder::body(self, ids, watch)
    }
}

/// One vector `[1, width]` from final states `[1, t, width]`, L2-normalized
/// when `normalize` (as [`crate::onboard::pool`] does).
pub fn pool(x: Tensor<3>, pooling: Pooling, normalize: bool) -> Tensor<2> {
    let [_, t, w] = x.dims();
    let p: Tensor<2> = match pooling {
        Pooling::Mean => x.mean_dim(1).reshape([1, w]),
        Pooling::Cls => x.slice([0..1, 0..1, 0..w]).reshape([1, w]),
        Pooling::LastToken => x.slice([0..1, t - 1..t, 0..w]).reshape([1, w]),
    };
    if normalize {
        let n = p.clone().powi_scalar(2).sum_dim(1).sqrt().clamp_min(1e-12);
        p / n
    } else {
        p
    }
}

/// The feed-forward parts of a converted file, as written by [`write`].
pub struct Routed {
    pub experts: usize,
    layers: Vec<RoutedLayer>,
}

struct RoutedLayer {
    sh: Option<(Tensor<2>, Tensor<1>, Tensor<2>)>,
    up: Tensor<2>,
    up_b: Tensor<1>,
    down: Tensor<2>,
    down_b: Tensor<1>,
    /// The expert of each packed unit.
    owner: Tensor<1, Int>,
    router: Tensor<2>,
}

impl Routed {
    /// The experts of a converted file.
    ///
    /// # Errors
    /// The file is not one [`write`] wrote.
    pub fn open(f: &GgufFile, device: &Device) -> Result<Self, String> {
        let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
        let experts = number(f, &format!("{arch}.expert_count"))? as usize;
        let lengths = u32s(f, &format!("{arch}.expert_feed_forward_lengths"))?;
        let d = read_converted(f)?;
        let t1 = |n: &str| d.get(n).map(|(dims, v)| Tensor::<1>::from_data(TensorData::new(v.clone(), [dims[0]]), device)).ok_or_else(|| format!("{n} is missing"));
        let t2 = |n: &str| d.get(n).map(|(dims, v)| Tensor::<2>::from_data(TensorData::new(v.clone(), [dims[0], dims[1]]), device)).ok_or_else(|| format!("{n} is missing"));
        let mut layers = Vec::new();
        while d.contains_key(&format!("blk.{}.ffn_up_exps.weight", layers.len())) {
            let l = layers.len();
            let p = format!("blk.{l}");
            let widths = &lengths[l * experts..(l + 1) * experts];
            let owner: Vec<i64> = widths.iter().enumerate().flat_map(|(e, &w)| std::iter::repeat_n(e as i64, w as usize)).collect();
            let sh = if d.get(&format!("{p}.ffn_up_shexp.weight")).is_some_and(|(dims, _)| dims[0] > 0) {
                Some((t2(&format!("{p}.ffn_up_shexp.weight"))?, t1(&format!("{p}.ffn_up_shexp.bias"))?, t2(&format!("{p}.ffn_down_shexp.weight"))?))
            } else {
                None
            };
            let n = owner.len();
            layers.push(RoutedLayer {
                sh,
                up: t2(&format!("{p}.ffn_up_exps.weight"))?,
                up_b: t1(&format!("{p}.ffn_up_exps.bias"))?,
                down: t2(&format!("{p}.ffn_down_exps.weight"))?,
                down_b: t1(&format!("{p}.ffn_down.bias"))?,
                owner: Tensor::from_data(TensorData::new(owner, [n]), device),
                router: t2(&format!("{p}.ffn_gate_inp.weight"))?,
            });
        }
        Ok(Self { experts, layers })
    }

    /// Layer `l`'s feed-forward output for `h` `[1, t, width]` with the `k`
    /// experts of largest router logit per token, chosen ones summed as they are.
    pub fn ffn(&self, l: usize, h: &Tensor<3>, k: usize) -> Tensor<3> {
        let w = &self.layers[l];
        let e = self.experts;
        let units = w.up.dims()[0];
        let mut fire = activation::gelu(lin(h, &w.up) + w.up_b.clone().reshape([1, 1, units]));
        if k < e {
            let logits = lin(h, &w.router); // [n, t, e]
            let kth = logits.clone().topk(k, 2).min_dim(2);
            let chosen = logits.greater_equal(kth.repeat_dim(2, e)).float(); // [n, t, e]
            fire = fire * chosen.select(2, w.owner.clone());
        }
        let d = w.down_b.dims()[0];
        let mut y = fire.matmul(w.down.clone().transpose().unsqueeze()) + w.down_b.clone().reshape([1, 1, d]);
        if let Some((up, b, down)) = &w.sh {
            let c = b.dims()[0];
            y = y + activation::gelu(lin(h, up) + b.clone().reshape([1, 1, c])).matmul(down.clone().transpose().unsqueeze());
        }
        y
    }
}

fn u32s(f: &GgufFile, key: &str) -> Result<Vec<u32>, String> {
    match f.get(key) {
        Some(GgufValue::Array(a)) => a
            .iter()
            .map(|v| match v {
                GgufValue::U32(x) => Ok(*x),
                GgufValue::I32(x) => u32::try_from(*x).map_err(|e| e.to_string()),
                GgufValue::U64(x) => u32::try_from(*x).map_err(|e| e.to_string()),
                _ => Err(format!("{key} holds a non-integer")),
            })
            .collect(),
        _ => Err(format!("{key} is not in {}", f.path.display())),
    }
}

/// The files beside the weights a converted directory keeps (tokenizer,
/// sentence-transformers modules), copied as they are.
const BESIDE: [&str; 12] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "generation_config.json",
    "README.md",
];

/// Write the encoder in `src_dir` as a mixture of experts, every expert on,
/// in the Whisper style: per layer the neurons of `group` (-1: always on) as
/// a shared expert (`ffn_up_shexp` with its bias, `ffn_down_shexp`), the
/// experts packed one after another at their true widths (`ffn_up_exps`
/// `[N, width]` with its bias, `ffn_down_exps` `[width, N]`), the output bias
/// once (`ffn_down.bias`) and a router (`ffn_gate_inp`, each expert's mean
/// `up` row times 0.01). Every other tensor is kept as it is, under its GGUF
/// name. `convert.blk.{l}.order` lists the checkpoint neuron of every written
/// one (shared first), so [`dense_from_file`] puts them back.
///
/// # Errors
/// The checkpoint cannot be read, `group` does not fit it, or `out` cannot be written.
pub fn write(src_dir: &Path, group: &[Vec<i32>], experts: usize, out: &Path) -> Result<(), String> {
    let f = crate::onboard::hf::open_dense_source(src_dir).map_err(|e| e.to_string())?;
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let mut extra = search_meta(src_dir, &arch)?;
    extra.extend(word_pieces(&src_dir.join("tokenizer.json"))?);
    write_file(&f, group, experts, &extra, &out.join("model.gguf"))?;
    for name in BESIDE {
        let from = src_dir.join(name);
        if from.is_file() {
            let to = out.join(name);
            if let Some(p) = to.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    Ok(())
}

/// What a converted embedder's file says of its use, in the loader's names
/// ("Names a converted search model's GGUF needs"): how it pools
/// (`A.pooling_type`, llama.cpp's: 1 mean, 2 first, 3 last), whether it
/// normalizes, its prompts and its longest input
/// (`search.normalize`, `search.prompt.query`, `search.prompt.document`,
/// `search.max_tokens`), from the sentence-transformers files.
///
/// # Errors
/// Those files cannot be read.
pub fn search_meta(src_dir: &Path, arch: &str) -> Result<Vec<(String, GgufValue)>, String> {
    let s = crate::embed::SentenceConfig::from_dir(src_dir).map_err(|e| e.to_string())?;
    let pooling = match s.pooling.unwrap_or(Pooling::Mean) {
        Pooling::Mean => 1,
        Pooling::Cls => 2,
        Pooling::LastToken => 3,
    };
    let mut v = vec![(format!("{arch}.pooling_type"), GgufValue::U32(pooling)), ("search.normalize".to_string(), GgufValue::Bool(s.normalize.unwrap_or(true)))];
    if let Some(q) = s.query_prompt().filter(|q| !q.is_empty()) {
        v.push(("search.prompt.query".into(), GgufValue::Str(q.into())));
    }
    if let Some(d) = s.document_prompt().filter(|d| !d.is_empty()) {
        v.push(("search.prompt.document".into(), GgufValue::Str(d.into())));
    }
    if let Some(m) = s.max_seq_length {
        v.push(("search.max_tokens".into(), GgufValue::U32(m as u32)));
    }
    Ok(v)
}

/// A WordPiece `tokenizer.json` as llama.cpp's `tokenizer.ggml.*` keys for
/// `bert`: a word's first piece marked with `▁`, a continuation (`##x`) bare,
/// the special tokens as they are (control); `[CLS]` before a text and
/// `[SEP]` after it.
///
/// # Errors
/// The file cannot be read, is not WordPiece, or lacks a special token.
pub fn word_pieces(path: &Path) -> Result<Vec<(String, GgufValue)>, String> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
    let model = &v["model"];
    if model["type"].as_str() != Some("WordPiece") {
        return Err(format!("{}: a {:?} tokenizer, not WordPiece", path.display(), model["type"]));
    }
    let vocab = model["vocab"].as_object().ok_or("no vocab")?;
    let mut tokens = vec![None; vocab.len()];
    for (t, id) in vocab {
        let id = id.as_u64().ok_or("a vocab id is not a number")? as usize;
        if id >= tokens.len() {
            tokens.resize(id + 1, None);
        }
        tokens[id] = Some(t.clone());
    }
    let special: HashMap<usize, String> = v["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["special"].as_bool() == Some(true))
        .filter_map(|t| Some((t["id"].as_u64()? as usize, t["content"].as_str()?.to_string())))
        .collect();
    let (mut texts, mut types) = (Vec::new(), Vec::new());
    for (id, t) in tokens.iter().enumerate() {
        let t = t.clone().or_else(|| special.get(&id).cloned()).ok_or_else(|| format!("no token at id {id}"))?;
        if special.contains_key(&id) {
            texts.push(GgufValue::Str(t));
            types.push(GgufValue::I32(3));
        } else {
            texts.push(GgufValue::Str(t.strip_prefix("##").map_or_else(|| format!("\u{2581}{t}"), str::to_string)));
            types.push(GgufValue::I32(1));
        }
    }
    let id = |name: &str| -> Result<GgufValue, String> {
        let s = v["model"]["unk_token"].as_str().filter(|_| name == "unk").map(str::to_string).unwrap_or_else(|| format!("[{}]", name.to_uppercase()));
        vocab.get(&s).and_then(serde_json::Value::as_u64).or_else(|| special.iter().find(|(_, t)| **t == s).map(|(i, _)| *i as u64)).map(|i| GgufValue::U32(i as u32)).ok_or_else(|| format!("{}: no {s} token", path.display()))
    };
    let lower = v["normalizer"]["lowercase"].as_bool().unwrap_or(true);
    Ok(vec![
        ("tokenizer.ggml.model".into(), GgufValue::Str("bert".into())),
        ("tokenizer.ggml.tokens".into(), GgufValue::Array(texts)),
        ("tokenizer.ggml.token_type".into(), GgufValue::Array(types)),
        ("tokenizer.ggml.bos_token_id".into(), id("cls")?),
        ("tokenizer.ggml.seperator_token_id".into(), id("sep")?),
        ("tokenizer.ggml.unknown_token_id".into(), id("unk")?),
        ("tokenizer.ggml.padding_token_id".into(), id("pad")?),
        ("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true)),
        ("tokenizer.ggml.add_sep_token".into(), GgufValue::Bool(true)),
        ("tokenizer.ggml.normalizer.lowercase".into(), GgufValue::Bool(lower)),
    ])
}

/// [`write`] of an already opened checkpoint header to the file `out`.
///
/// # Errors
/// As [`write`].
pub fn write_file(f: &GgufFile, group: &[Vec<i32>], experts: usize, extra: &[(String, GgufValue)], out: &Path) -> Result<(), String> {
    use super::rank::v3::{part_down, part_rows, router, shared_len};
    use super::write::{emit, f32_out};
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let read = |name: &str| f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"));
    let is_ffn = |name: &str| name.starts_with("blk.") && [".ffn_up.weight", ".ffn_up.bias", ".ffn_down.weight", ".ffn_down.bias"].iter().any(|s| name.ends_with(s));
    let layers = (0..).take_while(|l| f.tensor(&format!("blk.{l}.ffn_up.weight")).is_some()).count();
    if group.len() != layers {
        return Err(format!("the grouping has {} layers, the checkpoint {layers}", group.len()));
    }
    let mut tensors = Vec::new();
    for t in f.tensors.iter().filter(|t| !is_ffn(&t.name)) {
        let dims: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        tensors.push(f32_out(t.name.clone(), &dims, &read(&t.name)?));
    }
    let mut meta: Vec<(String, GgufValue)> = f.metadata.clone();
    let (mut lengths, mut cores, mut widest) = (Vec::new(), Vec::new(), 0usize);
    for (l, g) in group.iter().enumerate() {
        let p = format!("blk.{l}");
        let (up, upb, down, downb) = (read(&format!("{p}.ffn_up.weight"))?, read(&format!("{p}.ffn_up.bias"))?, read(&format!("{p}.ffn_down.weight"))?, read(&format!("{p}.ffn_down.bias"))?);
        let inter = upb.len();
        if g.len() != inter {
            return Err(format!("layer {l}: the grouping has {} neurons, the checkpoint {inter}", g.len()));
        }
        if let Some(&bad) = g.iter().find(|&&e| e >= experts as i32 || e < -1) {
            return Err(format!("layer {l}: group {bad} is not an expert of {experts} (or -1)"));
        }
        let width = up.len() / inter;
        let out_w = down.len() / inter;
        let biases = |idx: &[usize]| idx.iter().map(|&j| upb[j]).collect::<Vec<f32>>();
        let core: Vec<usize> = (0..inter).filter(|&j| g[j] < 0).collect();
        let each: Vec<Vec<usize>> = (0..experts as i32).map(|e| (0..inter).filter(|&j| g[j] == e).collect()).collect();
        if let Some(e) = each.iter().position(Vec::is_empty) {
            return Err(format!("layer {l}: expert {e} has no neurons (the loader takes experts of one neuron or more)"));
        }
        let packed: Vec<usize> = each.iter().flatten().copied().collect();
        lengths.extend(each.iter().map(|m| GgufValue::I32(m.len() as i32)));
        cores.push(core.len());
        widest = widest.max(each.iter().map(Vec::len).max().unwrap_or(0));
        let n = packed.len();
        // Layout v3, a direct conversion: up and down parts in the
        // checkpoint's own type, experts end to end; biases and the router f32.
        let ty = |n: &str| f.tensor(&format!("{p}.{n}.weight")).map_or(crate::gguf::GgmlType::F32, |t| t.dtype);
        let (tu, td) = (ty("ffn_up"), ty("ffn_down"));
        if !core.is_empty() {
            tensors.push(part_rows(format!("{p}.ffn_up_shexp.weight"), &up, width, &core, tu));
            tensors.push(f32_out(format!("{p}.ffn_up_shexp.bias"), &[core.len()], &biases(&core)));
            tensors.push(part_down(format!("{p}.ffn_down_shexp.weight"), &down, inter, &[&core], td));
        }
        tensors.push(part_rows(format!("{p}.ffn_up_exps.weight"), &up, width, &packed, tu));
        tensors.push(f32_out(format!("{p}.ffn_up_exps.bias"), &[n], &biases(&packed)));
        let parts: Vec<&[usize]> = each.iter().map(Vec::as_slice).collect();
        tensors.push(part_down(format!("{p}.ffn_down_exps.weight"), &down, inter, &parts, td));
        tensors.push(f32_out(format!("{p}.ffn_down.bias"), &[out_w], &downb));
        let r = router(&up, width, &each).map_err(|e| format!("layer {l}: {e}"))?;
        tensors.push(f32_out(format!("{p}.ffn_gate_inp.weight"), &[experts, width], &r));
        let order: Vec<GgufValue> = core.iter().chain(&packed).map(|&j| GgufValue::U32(j as u32)).collect();
        meta.push((format!("convert.{p}.order"), GgufValue::Array(order)));
    }
    let k = |s: &str| format!("{arch}.{s}");
    meta.extend([
        (k("expert_count"), GgufValue::U32(experts as u32)),
        (k("expert_used_count"), GgufValue::U32(experts as u32)),
        (k("expert_weights_norm"), GgufValue::Bool(false)),
        (k("expert_gating_func"), GgufValue::U32(1)),
        (k("expert_route_block"), GgufValue::U32(1)),
        (k("expert_shared_count"), GgufValue::U32(u32::from(cores.iter().any(|&c| c > 0)))),
        (k("expert_feed_forward_length"), GgufValue::U32(widest as u32)),
        (k("expert_feed_forward_lengths"), GgufValue::Array(lengths)),
        (k("expert_shared_feed_forward_length"), shared_len(&cores)),
        (k(super::rank::v3::SELECTION_ONLY), GgufValue::Bool(true)),
        ("convert.layout".to_string(), GgufValue::U32(3)),
    ]);
    meta.extend(extra.iter().cloned());
    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    emit(&meta, &tensors, 32, out)
}

/// The dense checkpoint back from a file [`write`] wrote: every tensor under
/// the checkpoint's GGUF names, each feed-forward neuron at its own place.
///
/// # Errors
/// The file is not one [`write`] wrote.
pub fn dense_from_file(f: &GgufFile) -> Result<Dict, String> {
    let all = read_converted(f)?;
    let mut d: Dict = HashMap::new();
    let mut l = 0;
    let get = |n: &str| all.get(n).ok_or_else(|| format!("{n} is missing"));
    while all.contains_key(&format!("blk.{l}.ffn_up_exps.weight")) {
        let p = format!("blk.{l}");
        let order = u32s(f, &format!("convert.{p}.order"))?;
        let inter = order.len();
        let none = (vec![0, 0], Vec::new());
        let (none_b, none_d) = ((vec![0], Vec::new()), (vec![0, 0], Vec::new()));
        let shared = all.contains_key(&format!("{p}.ffn_up_shexp.weight"));
        let (su, sb, sd) = if shared {
            (get(&format!("{p}.ffn_up_shexp.weight"))?, get(&format!("{p}.ffn_up_shexp.bias"))?, get(&format!("{p}.ffn_down_shexp.weight"))?)
        } else {
            (&none, &none_b, &none_d)
        };
        let (eu, eb, ed) = (get(&format!("{p}.ffn_up_exps.weight"))?, get(&format!("{p}.ffn_up_exps.bias"))?, get(&format!("{p}.ffn_down_exps.weight"))?);
        let core = sb.1.len();
        if core + eb.1.len() != inter {
            return Err(format!("{p}: {core} shared and {} packed neurons, {inter} in the order", eb.1.len()));
        }
        let width = eu.0[1];
        let out_w = ed.0[0];
        let (mut up, mut ub, mut down) = (vec![0.0f32; inter * width], vec![0.0f32; inter], vec![0.0f32; out_w * inter]);
        for (i, &j) in order.iter().enumerate() {
            let j = j as usize;
            let (rows, bias, cols, at, n) = if i < core { (&su.1, &sb.1, &sd.1, i, core) } else { (&eu.1, &eb.1, &ed.1, i - core, inter - core) };
            up[j * width..(j + 1) * width].copy_from_slice(&rows[at * width..(at + 1) * width]);
            ub[j] = bias[at];
            for o in 0..out_w {
                down[o * inter + j] = cols[o * n + at];
            }
        }
        d.insert(format!("{p}.ffn_up.weight"), (vec![inter, width], up));
        d.insert(format!("{p}.ffn_up.bias"), (vec![inter], ub));
        d.insert(format!("{p}.ffn_down.weight"), (vec![out_w, inter], down));
        d.insert(format!("{p}.ffn_down.bias"), get(&format!("{p}.ffn_down.bias"))?.clone());
        l += 1;
    }
    let written = |n: &str| ["ffn_up_shexp", "ffn_down_shexp", "ffn_up_exps", "ffn_down_exps", "ffn_down.bias", "ffn_gate_inp"].iter().any(|s| n.contains(s));
    for (n, v) in all {
        if !written(&n) {
            d.insert(n, v);
        }
    }
    Ok(d)
}

/// An encoder rebuilt dense from a converted file, with its experts for routing.
///
/// # Errors
/// The file is not one [`write`] wrote.
pub fn open_converted(path: &Path, device: &Device) -> Result<(Encoder, Routed), String> {
    let f = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (arch, shape) = Shape::of(&f)?;
    let m = Encoder::from_dict(&dense_from_file(&f)?, arch, shape, device)?;
    let r = Routed::open(&f, device)?;
    Ok((m, r))
}

/// Write a Hugging Face directory of `config` and the tensors `ts` (one
/// `model.safetensors`, f32), for tests of tiny models made in code.
#[cfg(test)]
pub(crate) fn checkpoint(dir: &Path, config: &serde_json::Value, ts: &[(String, Vec<usize>, Vec<f32>)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    // safetensors: u64 header length, JSON header, the data.
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dims, v) in ts {
        let start = data.len();
        data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": dims, "data_offsets": [start, data.len()]}));
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend(h);
    bytes.extend(data);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::convert::util::host;

    /// A tiny random BERT as a Hugging Face directory: `config.json` and
    /// `model.safetensors` under the checkpoint's own names.
    pub(crate) fn tiny_bert(dir: &Path, seed: u64) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let (vocab, width, inter, layers, heads, positions) = (30, 32, 24, 2, 4, 12);
        let mut rng = super::super::util::Rng::new(seed);
        let mut rand = |n: usize, scale: f32| (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect::<Vec<f32>>();
        let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut put = |name: &str, dims: Vec<usize>, scale: f32, ones: bool| {
            let n = dims.iter().product();
            let v = if ones { rand(n, scale).iter().map(|x| 1.0 + x).collect() } else { rand(n, scale) };
            ts.push((name.to_string(), dims, v));
        };
        put("embeddings.word_embeddings.weight", vec![vocab, width], 1.0, false);
        put("embeddings.position_embeddings.weight", vec![positions, width], 0.3, false);
        put("embeddings.token_type_embeddings.weight", vec![2, width], 0.3, false);
        put("embeddings.LayerNorm.weight", vec![width], 0.1, true);
        put("embeddings.LayerNorm.bias", vec![width], 0.1, false);
        for l in 0..layers {
            let p = format!("encoder.layer.{l}");
            for part in ["attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"] {
                put(&format!("{p}.{part}.weight"), vec![width, width], 0.4, false);
                put(&format!("{p}.{part}.bias"), vec![width], 0.1, false);
            }
            put(&format!("{p}.attention.output.LayerNorm.weight"), vec![width], 0.1, true);
            put(&format!("{p}.attention.output.LayerNorm.bias"), vec![width], 0.1, false);
            put(&format!("{p}.intermediate.dense.weight"), vec![inter, width], 0.4, false);
            put(&format!("{p}.intermediate.dense.bias"), vec![inter], 0.1, false);
            put(&format!("{p}.output.dense.weight"), vec![width, inter], 0.3, false);
            put(&format!("{p}.output.dense.bias"), vec![width], 0.1, false);
            put(&format!("{p}.output.LayerNorm.weight"), vec![width], 0.1, true);
            put(&format!("{p}.output.LayerNorm.bias"), vec![width], 0.1, false);
        }
        put("pooler.dense.weight", vec![width, width], 0.3, false);
        put("pooler.dense.bias", vec![width], 0.1, false);
        let config = serde_json::json!({
            "architectures": ["BertModel"], "model_type": "bert", "hidden_size": width,
            "num_hidden_layers": layers, "num_attention_heads": heads, "intermediate_size": inter,
            "max_position_embeddings": positions, "vocab_size": vocab, "type_vocab_size": 2,
            "hidden_act": "gelu", "layer_norm_eps": 1e-12
        });
        checkpoint(dir, &config, &ts);
        tiny_word_pieces(&dir.join("tokenizer.json"));
        ts
    }

    /// A WordPiece tokenizer of the tiny BERT's 30 tokens, as a `tokenizer.json`.
    fn tiny_word_pieces(path: &Path) {
        use tokenizers::models::wordpiece::WordPiece;
        use tokenizers::normalizers::bert::BertNormalizer;
        use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
        use tokenizers::processors::template::TemplateProcessing;
        let words = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "cat", "sat", "on", "mat", "dog", "run", "##s", "##ing", "a", "is", "red", "blue", "big", "small", ".", ",", "what", "which",
            "why", "how", "where", "##ed", "sun", "?",
        ];
        let vocab: tokenizers::models::bpe::Vocab = words.iter().enumerate().map(|(i, w)| ((*w).to_string(), i as u32)).collect();
        let mut tok = tokenizers::Tokenizer::new(WordPiece::builder().vocab(vocab).unk_token("[UNK]".into()).build().unwrap());
        tok.with_normalizer(Some(BertNormalizer::new(true, true, None, true))).unwrap();
        tok.with_pre_tokenizer(Some(BertPreTokenizer));
        tok.with_post_processor(Some(TemplateProcessing::builder().try_single("[CLS] $A [SEP]").unwrap().special_tokens(vec![("[CLS]", 2), ("[SEP]", 3)]).build().unwrap()));
        tok.add_special_tokens(words[..5].iter().map(|w| tokenizers::AddedToken::from((*w).to_string(), true)).collect::<Vec<_>>()).unwrap();
        tok.save(path, false).unwrap();
    }

    /// `f`, a dense model's header and tensors, is refused by the runtime's
    /// own ways in from an open file, each saying it is dense.
    pub(crate) fn refused_by_the_runtime(f: &crate::gguf::GgufFile) {
        let dense = |e: String| assert!(e.contains("is a dense model") && e.contains("must be converted to a mixture of experts first"), "{e}");
        dense(crate::onboard::features::Features::of(f).err().expect("Features::of refused a dense source"));
        dense(crate::onboard::trunk_of(f, "dense-source", &crate::backend::cpu_device()).err().expect("trunk_of refused a dense source"));
    }

    /// The same checkpoint directory is refused by the runtime's ways in from disk.
    pub(crate) fn refused_by_the_runtime_from_disk(dir: &std::path::Path) {
        let dense = |e: String| assert!(e.contains("is a dense model") && e.contains("must be converted to a mixture of experts first"), "{e}");
        dense(crate::onboard::hf::open(dir, false).err().expect("hf::open refused").to_string());
        dense(crate::onboard::open(dir, &crate::backend::cpu_device()).err().expect("onboard::open refused"));
    }

    /// What `open_dense_source` reads of a dense BERT is refused by the runtime.
    #[test]
    fn a_dense_source_does_not_slip_into_the_runtime() {
        let root = std::env::temp_dir().join(format!("mummu-encoder-dense-{}", std::process::id()));
        tiny_bert(&root.join("src"), 7);
        let f = crate::onboard::hf::open_dense_source(&root.join("src")).unwrap();
        refused_by_the_runtime(&f);
        refused_by_the_runtime_from_disk(&root.join("src"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn all_on_file_rebuilds_the_checkpoint_exactly() {
        let root = std::env::temp_dir().join(format!("mummu-encoder-test-{}", std::process::id()));
        let (src, out) = (root.join("src"), root.join("out"));
        tiny_bert(&src, 7);
        let dev = crate::backend::cpu_device();
        let f = crate::onboard::hf::open_dense_source(&src).unwrap();
        let want = read_all(&f).unwrap();
        // Ragged experts and an always-on part.
        let experts = 4;
        let group: Vec<Vec<i32>> = (0..2).map(|l| (0..24).map(|j| match (j * 7 + l * 3) % 10 { 0 | 1 => -1, 2..=5 => 0, 6 => 2, 7 => 1, _ => 3 }).collect()).collect();
        write(&src, &group, experts, &out).unwrap();
        let back = GgufFile::open(&out.join("model.gguf")).unwrap();
        let got = dense_from_file(&back).unwrap();
        assert_eq!(got.len(), want.len(), "the same tensors");
        for (name, (dims, v)) in &want {
            let (gd, gv) = got.get(name).unwrap_or_else(|| panic!("{name} missing"));
            assert_eq!(gd, dims, "{name}");
            assert!(gv.iter().zip(v).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} differs");
        }
        // Layout v3 in the source's type: experts end to end, no padding, a router that can choose.
        for l in 0..2 {
            let t = |n: &str| back.tensor(&format!("blk.{l}.{n}.weight")).unwrap().clone();
            assert_eq!(t("ffn_up_exps").dtype, crate::gguf::GgmlType::F32);
            let core = group[l].iter().filter(|&&e| e < 0).count() as u64;
            assert_eq!(t("ffn_down_exps").dims, vec![24 - core, 32]);
            assert_eq!(t("ffn_down_shexp").dims, vec![core, 32]);
            let r = back.read_tensor_f32(&format!("blk.{l}.ffn_gate_inp.weight")).unwrap();
            assert!(r.chunks_exact(32).skip(1).any(|row| row != &r[..32]), "the router can choose");
        }
        assert!(out.join("config.json").is_file());
        // The tokenizer in the file's own keys cuts texts as the checkpoint's does.
        let theirs = tokenizers::Tokenizer::from_file(src.join("tokenizer.json")).unwrap();
        let ours = crate::tokenizer::tokenizer_from_gguf(&back).unwrap();
        for text in ["The cat sat on the mat.", "Which dogs running, why?", "A big red sun is SMALL", "where zebra"] {
            let ids = |t: &tokenizers::Tokenizer| t.encode(text, true).unwrap().get_ids().to_vec();
            assert_eq!(ids(&ours), ids(&theirs), "{text}");
        }
        assert!(matches!(back.get("bert.pooling_type"), Some(GgufValue::U32(1))), "mean pooling by default");
        assert!(matches!(back.get("bert.expert_selection_only"), Some(GgufValue::Bool(true))), "selection only");
        // The same model runs: whole against every expert of the file, and against fewer.
        let (arch, shape) = Shape::of(&f).unwrap();
        let m = Encoder::from_dict(&want, arch, shape, &dev).unwrap();
        let (c, routed) = open_converted(&out.join("model.gguf"), &dev).unwrap();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 5, 9, 2, 17, 3], [1, 6]), &dev);
        let a = host(m.body(&ids, &mut ()));
        let b = host(c.body(&ids, &mut ()));
        let r = host(m.routed_body(&ids, &routed, experts));
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "rebuilt model differs");
        // Every expert on sums them plainly: whole, up to the order of the sums.
        let worst = a.iter().zip(&r).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "every expert on differs from whole by {worst}");
        let fewer = host(c.routed_body(&ids, &routed, 1));
        assert!(b.iter().zip(&fewer).any(|(x, y)| (x - y).abs() > 1e-4), "one expert of four changes the output");
        let _ = std::fs::remove_dir_all(&root);
    }
}
