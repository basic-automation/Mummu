//! Whisper, whole, for its conversion: an encoder over the spectrogram and a
//! decoder that writes the transcript with cross-attention over it. Every
//! feed-forward part, the encoder's then the decoder's, is a layer of the
//! conversion (`0..enc` and `enc..enc + dec`), so paths run through both.
//!
//! Judged by word error rate on real speech ([`crate::eval::wer`]).

use std::path::Path;

use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation};

use super::teacher::{Ffn, Watch};
use crate::gguf::GgufFile;

fn weight<const D: usize>(f: &GgufFile, name: &str, device: &Device) -> Result<Tensor<D>, String> {
    let info = f.tensor(name).ok_or_else(|| format!("{name} is not in {}", f.path.display()))?;
    let mut dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).rev().collect();
    while dims.len() < D {
        dims.insert(0, 1);
    }
    let shape: [usize; D] = dims.try_into().map_err(|_| format!("{name} has more than {D} dimensions"))?;
    let values = f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

/// A layer norm's weight and bias.
#[derive(Clone)]
pub struct Ln(pub Tensor<1>, pub Tensor<1>);

#[derive(Clone)]
struct Attn {
    q: (Tensor<2>, Tensor<1>),
    k: Tensor<2>,
    v: (Tensor<2>, Tensor<1>),
    o: (Tensor<2>, Tensor<1>),
}

#[derive(Clone)]
struct Layer {
    attn_norm: Ln,
    attn: Attn,
    cross: Option<(Ln, Attn)>,
    ffn_norm: Ln,
    /// `up` and `down` with their biases; `Ffn::gate` is unused (no gate here).
    ffn: Ffn,
    up_b: Tensor<1>,
    down_b: Tensor<1>,
}

/// The decoding settings of the checkpoint's `config.json`.
pub type Config = crate::models::whisper::WhisperConfig;

pub struct Whisper {
    pub width: usize,
    pub inter: usize,
    heads: usize,
    conv: [(Tensor<3>, Tensor<1>); 2],
    enc_pos: Tensor<2>,
    enc: Vec<Layer>,
    enc_norm: Ln,
    embed: Tensor<2>,
    dec_pos: Tensor<2>,
    dec: Vec<Layer>,
    dec_norm: Ln,
    pub config: Config,
    pub tokenizer: tokenizers::Tokenizer,
    filters: Vec<f32>,
    pub device: Device,
}

fn lin(x: &Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    x.clone().matmul(w.clone().transpose().unsqueeze())
}

fn lin_b(x: &Tensor<3>, (w, b): &(Tensor<2>, Tensor<1>)) -> Tensor<3> {
    let n = b.dims()[0];
    lin(x, w) + b.clone().reshape([1, 1, n])
}

impl Whisper {
    /// # Errors
    /// The directory is not a Whisper checkpoint.
    pub fn open(dir: &Path, device: &Device) -> Result<Self, String> {
        let f = crate::onboard::hf::open_dense_source(dir).map_err(|e| e.to_string())?;
        let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let n = |k: &str| match f.get(&format!("whisper.{k}")) {
            Some(crate::gguf::GgufValue::U64(v)) => Ok(*v as usize),
            Some(crate::gguf::GgufValue::U32(v)) => Ok(*v as usize),
            _ => Err(format!("whisper.{k} is not in the header")),
        };
        let w1 = |s: &str| weight::<1>(&f, s, device);
        let w2 = |s: &str| weight::<2>(&f, s, device);
        let ln = |s: &str| Ok::<_, String>(Ln(w1(&format!("{s}.weight"))?, w1(&format!("{s}.bias"))?));
        let wb = |s: &str| Ok::<_, String>((w2(&format!("{s}.weight"))?, w1(&format!("{s}.bias"))?));
        let attn = |p: &str| Ok::<_, String>(Attn { q: wb(&format!("{p}_q"))?, k: w2(&format!("{p}_k.weight"))?, v: wb(&format!("{p}_v"))?, o: wb(&format!("{p}_output"))? });
        let layer = |half: &str, l: usize, cross: bool| -> Result<Layer, String> {
            let p = format!("{half}.blk.{l}");
            let up = w2(&format!("{p}.ffn_up.weight"))?;
            Ok(Layer {
                attn_norm: ln(&format!("{p}.attn_norm"))?,
                attn: attn(&format!("{p}.attn"))?,
                cross: if cross { Some((ln(&format!("{p}.cross_attn_norm"))?, attn(&format!("{p}.cross_attn"))?)) } else { None },
                ffn_norm: ln(&format!("{p}.ffn_norm"))?,
                ffn: Ffn { gate: up.clone(), up, down: w2(&format!("{p}.ffn_down.weight"))? },
                up_b: w1(&format!("{p}.ffn_up.bias"))?,
                down_b: w1(&format!("{p}.ffn_down.bias"))?,
            })
        };
        let enc = (0..n("encoder.block_count")?).map(|l| layer("enc", l, false)).collect::<Result<Vec<_>, _>>()?;
        let dec = (0..n("decoder.block_count")?).map(|l| layer("dec", l, true)).collect::<Result<Vec<_>, _>>()?;
        let conv = |i: usize| Ok::<_, String>((weight::<3>(&f, &format!("enc.conv1d.{i}.weight"), device)?, w1(&format!("enc.conv1d.{i}.bias"))?));
        Ok(Self {
            width: n("embedding_length")?,
            inter: n("encoder.feed_forward_length")?,
            heads: n("encoder.attention.head_count")?,
            conv: [conv(0)?, conv(1)?],
            enc_pos: w2("enc.position_embd.weight")?,
            enc,
            enc_norm: ln("enc.output_norm")?,
            embed: w2("dec.token_embd.weight")?,
            dec_pos: w2("dec.position_embd.weight")?,
            dec,
            dec_norm: ln("dec.output_norm")?,
            filters: crate::audio::mel::mel_filters(config.num_mel_bins),
            config,
            tokenizer,
            device: device.clone(),
        })
    }

    /// Feed-forward layers in all: the encoder's, then the decoder's.
    pub fn layers(&self) -> usize {
        self.enc.len() + self.dec.len()
    }

    pub fn encoder_layers(&self) -> usize {
        self.enc.len()
    }

    pub fn ffn(&self, l: usize) -> &Ffn {
        if l < self.enc.len() { &self.enc[l].ffn } else { &self.dec[l - self.enc.len()].ffn }
    }

    fn norm(w: &Ln, x: Tensor<3>) -> Tensor<3> {
        let d = w.0.dims()[0];
        let mean = x.clone().mean_dim(2);
        let c = x - mean;
        let var = c.clone().powi_scalar(2).mean_dim(2);
        c * (var + 1e-5).sqrt().recip() * w.0.clone().reshape([1, 1, d]) + w.1.clone().reshape([1, 1, d])
    }

    fn attend(&self, w: &Attn, x: &Tensor<3>, mem: &Tensor<3>, causal: bool, seen: Option<(usize, &mut dyn FnMut(usize, &Tensor<4>))>) -> Tensor<3> {
        let ([n, t, d], s) = (x.dims(), mem.dims()[1]);
        let (h, hd) = (self.heads, d / self.heads);
        let split = |y: Tensor<3>, len: usize| y.reshape([n, len, h, hd]).swap_dims(1, 2);
        let q = split(lin_b(x, &w.q), t) / (hd as f64).sqrt();
        let k = split(lin(mem, &w.k), s);
        let v = split(lin_b(mem, &w.v), s);
        let mut sc = q.matmul(k.swap_dims(2, 3));
        if causal {
            let m = Tensor::<2, Bool>::tril_mask([t, s], 0, &self.device).unsqueeze::<4>(); // true above the diagonal
            sc = sc.mask_fill(m, f32::NEG_INFINITY);
        }
        let p = activation::softmax(sc, 3);
        if let Some((l, f)) = seen {
            f(l, &p);
        }
        let y = p.matmul(v).swap_dims(1, 2).reshape([n, t, d]);
        lin_b(&y, &w.o)
    }

    /// The neurons of feed-forward layer `l` for its normed input.
    pub fn fire(&self, l: usize, x: &Tensor<3>) -> Tensor<3> {
        let w = if l < self.enc.len() { &self.enc[l] } else { &self.dec[l - self.enc.len()] };
        activation::gelu(lin_b(x, &(w.ffn.up.clone(), w.up_b.clone())))
    }

    fn block(&self, l: usize, x: Tensor<3>, mem: Option<&Tensor<3>>, watch: &mut impl Watch) -> Tensor<3> {
        let w = if l < self.enc.len() { &self.enc[l] } else { &self.dec[l - self.enc.len()] };
        let h = Self::norm(&w.attn_norm, x.clone());
        let x = x + self.attend(&w.attn, &h, &h, mem.is_some(), None);
        let x = match (&w.cross, mem) {
            (Some((cn, ca)), Some(m)) => {
                let h = Self::norm(cn, x.clone());
                x.clone() + self.attend(ca, &h, m, false, Some((l, &mut |l, p| watch.crossed(l, p))))
            }
            _ => x,
        };
        let h = Self::norm(&w.ffn_norm, x.clone());
        let f = watch.nudge(l, self.fire(l, &h));
        watch.fired(l, &h, &f);
        let d = w.down_b.dims()[0];
        let x = x + f.matmul(w.ffn.down.clone().transpose().unsqueeze()) + w.down_b.clone().reshape([1, 1, d]);
        watch.after(l, &x);
        x
    }

    /// Log-mel features `[1, mels, frames]` of 16 kHz mono `pcm` (≤ 30 s).
    pub fn mel(&self, pcm: &[f32]) -> Tensor<3> {
        let m = self.config.num_mel_bins;
        let v = crate::audio::mel::log_mel(pcm, &self.filters, m);
        let frames = v.len() / m;
        Tensor::from_data(TensorData::new(v, [1, m, frames]), &self.device)
    }

    /// Encoder states `[1, frames / 2, width]`.
    pub fn encode(&self, mel: Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let conv = |x: Tensor<3>, (w, b): &(Tensor<3>, Tensor<1>), stride: usize| {
            let o = burn::tensor::ops::ConvOptions::new([stride], [1], [1], 1);
            activation::gelu(burn::tensor::module::conv1d(x, w.clone(), Some(b.clone()), o))
        };
        let x = conv(conv(mel, &self.conv[0], 1), &self.conv[1], 2).swap_dims(1, 2);
        let t = x.dims()[1];
        let mut x = x + self.enc_pos.clone().slice([0..t, 0..self.width]).unsqueeze();
        for l in 0..self.enc.len() {
            x = self.block(l, x, None, watch);
        }
        Self::norm(&self.enc_norm, x)
    }

    /// Log-probabilities `[n, t, vocab]` of the next token after each of `ids` `[n, t]`.
    pub fn decode(&self, ids: &Tensor<2, Int>, mem: &Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let [n, t] = ids.dims();
        let mut x = self.embed.clone().select(0, ids.clone().reshape([n * t])).reshape([n, t, self.width])
            + self.dec_pos.clone().slice([0..t, 0..self.width]).unsqueeze();
        for l in 0..self.dec.len() {
            x = self.block(self.enc.len() + l, x, Some(mem), watch);
        }
        let x = Self::norm(&self.dec_norm, x);
        activation::log_softmax(x.matmul(self.embed.clone().transpose().unsqueeze()), 2)
    }

    /// The start of every transcript: the start token and the forced ids.
    pub fn prompt(&self) -> Vec<i32> {
        let c = &self.config;
        let mut p = vec![c.decoder_start_token_id as i32];
        let mut f = c.forced_decoder_ids.clone().unwrap_or_default();
        f.sort_unstable();
        for (pos, id) in f {
            if pos == p.len() {
                p.push(id as i32);
            }
        }
        p
    }

    /// Text tokens of a transcript (leading space, no specials).
    pub fn text_ids(&self, text: &str) -> Vec<i32> {
        self.tokenizer.encode(format!(" {}", text.trim()), false).map(|e| e.get_ids().iter().map(|&i| i as i32).collect()).unwrap_or_default()
    }

    /// Greedy transcript of `pcm`, under Whisper's suppress lists via the
    /// shared [`crate::decode::generate_loop`] + [`crate::decode::SuppressAndTimestamp`]
    /// logit processor; the decoder runs with feed-forward parts `ffn` (the
    /// whole model's when it leaves them as they are).
    pub fn transcribe(&self, pcm: &[f32], watch: &mut impl Watch) -> String {
        let c = &self.config;
        let mem = self.encode(self.mel(pcm), watch);
        let prompt_i32 = self.prompt();
        let prompt: Vec<u32> = prompt_i32.iter().map(|&id| id as u32).collect();
        let limit = 128usize.min(c.max_target_positions.saturating_sub(prompt.len()));
        if limit == 0 {
            return String::new();
        }
        let rule = crate::decode::SuppressAndTimestamp::no_timestamps(
            c.suppress_tokens.clone(),
            c.begin_suppress_tokens.clone(),
            c.eos_token_id,
        );
        let opts = crate::decode::SamplerOptions {
            logit_rules: vec![std::sync::Arc::new(rule)],
            ..crate::decode::SamplerOptions::greedy()
        };
        let mut seq: Vec<i32> = Vec::with_capacity(prompt.len() + limit);
        let out = pollster::block_on(crate::decode::generate_loop(
            |new_ids, _past, need_logits| {
                seq.extend(new_ids.iter().map(|&id| id as i32));
                if !need_logits {
                    return None;
                }
                let t = Tensor::<2, Int>::from_data(TensorData::new(seq.clone(), [1, seq.len()]), &self.device);
                let lp = self.decode(&t, &mem, watch);
                let v = lp.dims()[2];
                Some(lp.slice([0..1, seq.len() - 1..seq.len(), 0..v]).reshape([1, v]))
            },
            &prompt,
            limit,
            &opts,
            |id| id == c.eos_token_id,
            |_| std::ops::ControlFlow::Continue(()),
            None,
        ))
        .expect("whisper transcribe: decode loop");
        self.tokenizer.decode(&out.ids, true).map(|s| s.trim().to_string()).unwrap_or_default()
    }
}

/// One clip of the judge: 16 kHz samples and what was said.
pub struct Clip {
    pub pcm: Vec<f32>,
    pub text: String,
}

/// The clips of `transcripts.json` (`[{id, text}]`) with `<id>.f32` beside them in `pcm_dir`, each once.
///
/// # Errors
/// A file is missing or malformed.
pub fn clips(transcripts: &Path, pcm_dir: &Path) -> Result<Vec<Clip>, String> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(transcripts).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for r in v.as_array().ok_or("not a list")? {
        let id = r["id"].as_str().ok_or("no id")?;
        if !seen.insert(id.to_string()) {
            continue;
        }
        let b = std::fs::read(pcm_dir.join(format!("{id}.f32"))).map_err(|e| format!("{id}: {e}"))?;
        let pcm = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.push(Clip { pcm, text: r["text"].as_str().unwrap_or_default().to_string() });
    }
    Ok(out)
}

/// Word error rate over `clips` of the transcripts `hear` writes: edits over reference words, all clips together.
pub fn judge(clips: &[Clip], mut hear: impl FnMut(&[f32]) -> String) -> (f64, Vec<String>) {
    let (mut edits, mut words, mut said) = (0f64, 0usize, Vec::new());
    for c in clips {
        let h = hear(&c.pcm);
        let n = crate::eval::normalize_words(&c.text).len();
        edits += crate::eval::wer(&c.text, &h) * n as f64;
        words += n;
        said.push(h);
    }
    (edits / words.max(1) as f64, said)
}

impl Whisper {
    /// The same model on the autodiff backend, for gradients.
    #[must_use]
    pub fn on_autodiff(&self) -> Self {
        fn a<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
            Tensor::from_inner(t.clone())
        }
        let ln = |l: &Ln| Ln(a(&l.0), a(&l.1));
        let wb = |(w, b): &(Tensor<2>, Tensor<1>)| (a(w), a(b));
        let at = |x: &Attn| Attn { q: wb(&x.q), k: a(&x.k), v: wb(&x.v), o: wb(&x.o) };
        let layer = |w: &Layer| Layer {
            attn_norm: ln(&w.attn_norm),
            attn: at(&w.attn),
            cross: w.cross.as_ref().map(|(n, c)| (ln(n), at(c))),
            ffn_norm: ln(&w.ffn_norm),
            ffn: Ffn { gate: a(&w.ffn.gate), up: a(&w.ffn.up), down: a(&w.ffn.down) },
            up_b: a(&w.up_b),
            down_b: a(&w.down_b),
        };
        Self {
            width: self.width,
            inter: self.inter,
            heads: self.heads,
            conv: [(a(&self.conv[0].0), a(&self.conv[0].1)), (a(&self.conv[1].0), a(&self.conv[1].1))],
            enc_pos: a(&self.enc_pos),
            enc: self.enc.iter().map(layer).collect(),
            enc_norm: ln(&self.enc_norm),
            embed: a(&self.embed),
            dec_pos: a(&self.dec_pos),
            dec: self.dec.iter().map(layer).collect(),
            dec_norm: ln(&self.dec_norm),
            config: self.config.clone(),
            tokenizer: self.tokenizer.clone(),
            filters: self.filters.clone(),
            device: self.device.clone().autodiff(),
        }
    }

    /// The prompt and transcript tokens of `clip`, ending with the end token.
    pub fn forced(&self, clip: &Clip) -> Vec<i32> {
        let mut ids = self.prompt();
        ids.extend(self.text_ids(&clip.text.to_lowercase()));
        ids.push(self.config.eos_token_id as i32);
        ids
    }

    /// Teacher-forced log-probability of every transcript token of `clip`, summed.
    pub fn forced_logprob(&self, clip: &Clip, watch: &mut impl Watch) -> Tensor<1> {
        let ids = self.forced(clip);
        let t = ids.len();
        let mem = self.encode(self.mel(&clip.pcm), watch);
        let x = Tensor::<2, Int>::from_data(TensorData::new(ids.clone(), [1, t]), &self.device);
        let lp = self.decode(&x, &mem, watch);
        let p = self.prompt().len();
        let next = Tensor::<3, Int>::from_data(TensorData::new(ids[p..].to_vec(), [1, t - p, 1]), &self.device);
        let v = lp.dims()[2];
        lp.slice([0..1, p - 1..t - 1, 0..v]).gather(2, next).sum()
    }
}

/// What one run of a clip leaves for the tracing: each layer's normed input
/// and firing, and the decoder's cross-attention.
#[derive(Default)]
struct Seen {
    xs: Vec<Option<Tensor<2>>>,
    fires: Vec<Option<Tensor<2>>>,
    cross: Vec<Tensor<2>>,
    probes: Vec<Tensor<3>>,
    probe: bool,
}

impl Watch for Seen {
    fn nudge(&mut self, _l: usize, fire: Tensor<3>) -> Tensor<3> {
        if !self.probe {
            return fire;
        }
        let z = Tensor::<3>::zeros(fire.dims(), &fire.device()).require_grad();
        self.probes.push(z.clone());
        fire + z
    }
    fn fired(&mut self, l: usize, x: &Tensor<3>, fire: &Tensor<3>) {
        if self.probe {
            return;
        }
        if self.xs.len() <= l {
            self.xs.resize(l + 1, None);
            self.fires.resize(l + 1, None);
        }
        self.xs[l] = Some(x.clone().squeeze_dim(0));
        self.fires[l] = Some(fire.clone().squeeze_dim(0));
    }
    fn crossed(&mut self, _l: usize, p: &Tensor<4>) {
        if !self.probe {
            let [_, h, t, s] = p.dims();
            self.cross.push(p.clone().sum_dim(1).reshape([t, s]) / h as f64);
        }
    }
}

/// The tracing of Whisper for [`super::split_traced`]: a column is a
/// transcript token. The decoder's layers are read at that token; the
/// encoder's at the frames the token attends to (its cross-attention,
/// averaged over heads and layers), so one column follows a path through
/// the encoder and the decoder both. With `ad`, the curves are weighted by
/// how each neuron moves the transcript's log-probability, back-propagated
/// through the whole model; an encoder neuron's at a token is its frames'
/// gradients under the same attention.
#[must_use]
pub fn trace(m: &Whisper, ad: Option<&Whisper>, clips: &[Clip], at: usize) -> super::trace::Traced {
    use super::util::host;
    let (layers, inter, enc) = (m.layers(), m.inter, m.encoder_layers());
    let p0 = m.prompt().len();
    let mut cols: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4]; // fire, grad, pre-activation, |x| ; each [layer][..]
    let mut per = vec![vec![Vec::<Vec<f32>>::new(); layers]; 4];
    let mut first = vec![vec![0.0f32; inter]; layers];
    let mut counts = Vec::new();
    for clip in clips {
        let ids = m.forced(clip);
        let t = ids.len();
        let mut seen = Seen::default();
        let mem = m.encode(m.mel(&clip.pcm), &mut seen);
        let x = Tensor::<2, Int>::from_data(TensorData::new(ids.clone(), [1, t]), &m.device);
        let _ = m.decode(&x, &mem, &mut seen);
        // Columns: the positions that predict a transcript token, at most `at`.
        let cols_at: Vec<usize> = (p0 - 1..t - 1).take(at).collect();
        let k = cols_at.len();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(cols_at.iter().map(|&c| c as i64).collect::<Vec<_>>(), [k]), &m.device);
        let attn = seen.cross.iter().cloned().reduce(|a, b| a + b).expect("cross-attention") / seen.cross.len() as f64; // [t, frames]
        let attn = attn.select(0, idx.clone()); // [k, frames]
        let grads: Option<Vec<Tensor<2>>> = ad.map(|ad| {
            let mut probe = Seen { probe: true, ..Seen::default() };
            let g = ad.forced_logprob(clip, &mut probe).backward();
            probe.probes.iter().map(|z| z.grad(&g).expect("probe gradient").squeeze_dim::<2>(0)).collect()
        });
        for l in 0..layers {
            let (xs, fire) = (seen.xs[l].clone().unwrap(), seen.fires[l].clone().unwrap());
            let pick = |v: Tensor<2>| if l < enc { attn.clone().matmul(v) } else { v.select(0, idx.clone()) };
            let xk = pick(xs);
            per[0][l].push(host(pick(fire.clone())));
            per[2][l].push(host(xk.clone().matmul(m.ffn(l).up.clone().transpose())));
            per[3][l].push(host(xk.powi_scalar(2).sum_dim(1).sqrt()));
            if let Some(g) = &grads {
                per[1][l].push(host(pick(g[l].clone().abs())));
            }
            let f0 = host(fire.slice([0..1, 0..inter]).abs());
            first[l].iter_mut().zip(f0).for_each(|(s, v)| *s += v);
        }
        counts.push(k);
    }
    drop(cols);
    // Lay the columns out as the text tracing does: [neuron][column], one clip in four held out.
    let held_of = |i: usize| i % 4 == 3;
    let fit_tokens: usize = counts.iter().enumerate().filter(|(i, _)| !held_of(*i)).map(|(_, c)| c).sum();
    let held_tokens: usize = counts.iter().enumerate().filter(|(i, _)| held_of(*i)).map(|(_, c)| c).sum();
    let lay = |src: &Vec<Vec<Vec<f32>>>, width: usize| {
        let mut fit = vec![0.0f32; layers * width * fit_tokens];
        let mut held = vec![0.0f32; layers * width * held_tokens];
        for l in 0..layers {
            let (mut cf, mut ch) = (0, 0);
            for (i, v) in src[l].iter().enumerate() {
                let k = counts[i];
                let (dst, tokens, col) = if held_of(i) { (&mut held, held_tokens, &mut ch) } else { (&mut fit, fit_tokens, &mut cf) };
                for a in 0..k {
                    for n in 0..width {
                        dst[(l * width + n) * tokens + *col + a] = v[a * width + n];
                    }
                }
                *col += k;
            }
        }
        (fit, held)
    };
    let (fit, held) = lay(&per[0], inter);
    let (gfit, gheld) = if ad.is_some() { lay(&per[1], inter) } else { (Vec::new(), Vec::new()) };
    let (up_fit, up_held) = lay(&per[2], inter);
    let (xlen_fit, xlen_held) = lay(&per[3], 1);
    let mut up_len = Vec::new();
    let mut down = Vec::new();
    for l in 0..layers {
        up_len.extend(host(m.ffn(l).up.clone().powi_scalar(2).sum_dim(1).sqrt()));
        down.extend(host(m.ffn(l).down.clone().powi_scalar(2).sum_dim(0).sqrt()));
    }
    super::trace::Traced {
        layers,
        inter,
        units: vec![inter; layers],
        fit,
        fit_tokens,
        held,
        held_tokens,
        first: first.into_iter().flatten().map(|v| v / clips.len() as f32).collect(),
        down,
        gfit,
        gheld,
        gate_fit: up_fit.clone(),
        gate_held: up_held.clone(),
        up_fit,
        up_held,
        xlen_fit,
        xlen_held,
        gate_len: up_len.clone(),
        up_len,
    }
}

/// Write Whisper as a mixture of experts, every expert on, in the layout of
/// "File layout for voice-model experts (v1)": per block of each half, the
/// neurons of `group` (-1: always on) as a shared expert
/// (`ffn_up_shexp` with its bias, `ffn_down_shexp`) and the experts packed
/// one after another at their true widths (`ffn_up_exps` [N, in] with its
/// bias, `ffn_down_exps` [out, N]), the output bias once (`ffn_down.bias`),
/// and a router (`ffn_gate_inp`). Writes `model.gguf` with the checkpoint's
/// `config.json`, `tokenizer.json` and `generation_config.json` beside it in `out`.
///
/// # Errors
/// The checkpoint cannot be read or `out` written.
pub fn write(src_dir: &Path, group: &[Vec<i32>], experts: usize, out: &Path) -> Result<(), String> {
    use super::write::{emit, f32_out};
    use crate::gguf::GgufValue;
    let f = crate::onboard::hf::open_dense_source(src_dir).map_err(|e| e.to_string())?;
    let n = |k: &str| match f.get(&format!("whisper.{k}")) {
        Some(GgufValue::U64(v)) => *v as usize,
        _ => 0,
    };
    let enc = n("encoder.block_count");
    let read = |name: &str| f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"));
    let ffn = |name: &str| [".ffn_up.weight", ".ffn_up.bias", ".ffn_down.weight", ".ffn_down.bias"].iter().any(|s| name.ends_with(s));
    let mut tensors = Vec::new();
    for t in f.tensors.iter().filter(|t| !ffn(&t.name)) {
        let dims: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        tensors.push(f32_out(t.name.clone(), &dims, &read(&t.name)?));
    }
    let mut lengths: [Vec<GgufValue>; 2] = [Vec::new(), Vec::new()];
    let mut shared: [Vec<GgufValue>; 2] = [Vec::new(), Vec::new()];
    for (l, g) in group.iter().enumerate() {
        let (half, i, hi) = if l < enc { ("enc", l, 0) } else { ("dec", l - enc, 1) };
        let p = format!("{half}.blk.{i}");
        let (up, upb, down, downb) = (read(&format!("{p}.ffn_up.weight"))?, read(&format!("{p}.ffn_up.bias"))?, read(&format!("{p}.ffn_down.weight"))?, read(&format!("{p}.ffn_down.bias"))?);
        let inter = g.len();
        let width = up.len() / inter;
        let out_w = down.len() / inter;
        let rows = |idx: &[usize]| idx.iter().flat_map(|&j| up[j * width..(j + 1) * width].iter().copied()).collect::<Vec<f32>>();
        let biases = |idx: &[usize]| idx.iter().map(|&j| upb[j]).collect::<Vec<f32>>();
        let cols = |idx: &[usize]| (0..out_w).flat_map(|o| idx.iter().map(move |&j| (o, j))).map(|(o, j)| down[o * inter + j]).collect::<Vec<f32>>();
        let core: Vec<usize> = (0..inter).filter(|&j| g[j] < 0).collect();
        let mut order = Vec::new();
        for e in 0..experts {
            let mine: Vec<usize> = (0..inter).filter(|&j| g[j] == e as i32).collect();
            lengths[hi].push(GgufValue::U32(mine.len() as u32));
            order.extend(mine);
        }
        shared[hi].push(GgufValue::U32(core.len() as u32));
        let nn = order.len();
        tensors.push(f32_out(format!("{p}.ffn_up_shexp.weight"), &[core.len(), width], &rows(&core)));
        tensors.push(f32_out(format!("{p}.ffn_up_shexp.bias"), &[core.len()], &biases(&core)));
        tensors.push(f32_out(format!("{p}.ffn_down_shexp.weight"), &[out_w, core.len()], &cols(&core)));
        tensors.push(f32_out(format!("{p}.ffn_up_exps.weight"), &[nn, width], &rows(&order)));
        tensors.push(f32_out(format!("{p}.ffn_up_exps.bias"), &[nn], &biases(&order)));
        // Experts without a gate are summed as they are (the router only chooses which run).
        tensors.push(f32_out(format!("{p}.ffn_down_exps.weight"), &[out_w, nn], &cols(&order)));
        tensors.push(f32_out(format!("{p}.ffn_down.bias"), &[out_w], &downb));
        // The router: each expert's mean up row, small, so every expert starts alike (all of them run).
        let mut r = vec![0.0f32; experts * width];
        for e in 0..experts {
            let mine: Vec<usize> = (0..inter).filter(|&j| g[j] == e as i32).collect();
            for &j in &mine {
                for c in 0..width {
                    r[e * width + c] += 0.01 * up[j * width + c] / mine.len() as f32;
                }
            }
        }
        tensors.push(f32_out(format!("{p}.ffn_gate_inp.weight"), &[experts, width], &r));
    }
    let mut meta: Vec<(String, GgufValue)> = f.metadata.clone();
    for (hi, h) in ["encoder", "decoder"].iter().enumerate() {
        let k = |s: &str| format!("whisper.{h}.{s}");
        meta.extend([
            (k("expert_count"), GgufValue::U32(experts as u32)),
            (k("expert_used_count"), GgufValue::U32(experts as u32)),
            (k("expert_weights_norm"), GgufValue::Bool(false)),
            (k("expert_gating_func"), GgufValue::U32(1)),
            (k("expert_route_block"), GgufValue::U32(1)),
            (k("expert_shared_count"), GgufValue::U32(1)),
            (k("expert_feed_forward_lengths"), GgufValue::Array(lengths[hi].clone())),
            (k("expert_shared_feed_forward_length"), GgufValue::Array(shared[hi].clone())),
        ]);
    }
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    emit(&meta, &tensors, 32, &out.join("model.gguf"))?;
    for name in ["config.json", "tokenizer.json", "generation_config.json"] {
        if src_dir.join(name).is_file() {
            std::fs::copy(src_dir.join(name), out.join(name)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
