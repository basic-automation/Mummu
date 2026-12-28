//! Kokoro-82M (`StyleTTS2` + iSTFTNet), whole, as the teacher of its
//! conversion: plain f32 tensor arithmetic from `kokoro-v1_0.pth` (weight
//! norms folded), differentiable end to end, run only here. Nothing outside
//! the conversion reaches it, and the loader still refuses the file.
//!
//! The stages follow `hexgrad/kokoro`'s `KModel.forward_with_tokens`:
//! [`Kokoro::bert`] (PL-BERT: ALBERT, one layer's weights at all 12 depths),
//! [`Kokoro::bert_encoder`], [`Kokoro::dur_enc`] and [`Kokoro::durations`]
//! (the prosody predictor's duration path), [`Kokoro::align`] by given
//! durations (they are rounded, so no gradient passes them: an input here),
//! [`Kokoro::f0n`] (pitch and energy), [`Kokoro::t_en`] (the text encoder),
//! and the decoder: [`Kokoro::dec_inputs`], [`Kokoro::dec_encode`],
//! [`Kokoro::dec_blocks`], [`Kokoro::generator`] (harmonic-plus-noise source
//! with the noise of a fixed seed, upsampling with residual stacks, inverse
//! STFT) to samples.
//!
//! Every neuron site of the conversion is a "layer" `l` of one sequence
//! ([`Kokoro::sites`]), numbered in the order the forward meets them: the
//! ALBERT feed-forward neurons at each of the 12 depths (the same weights,
//! traced at every depth), every conv's (and transposed conv's) output
//! channels, every LSTM's units, one site a direction. Each calls
//! [`Watch::nudge`] then [`Watch::fired`] with the site's activation laid
//! out `[1, positions, units]` and its input `[1, positions, in]`; ALBERT
//! depths also call [`Watch::after`] with the state after the depth. An
//! LSTM's nudge applies to its output sequence (the recurrence carries the
//! unnudged state).

use std::collections::HashMap;
use std::path::Path;

use burn::tensor::module::{conv_transpose1d, conv1d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData, activation};

use super::teacher::Watch;

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Floats per voice style row.
pub const STYLE_DIM: usize = 256;
/// Samples per pitch frame (two per duration frame).
const UPSAMPLE: usize = 300;
const N_FFT: usize = 20;
const HOP: usize = 5;
const HARMONICS: usize = 9;
const ALBERT_DEPTH: usize = 12;
const ALBERT_HEADS: usize = 12;

/// What a site is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiteKind {
    /// ALBERT feed-forward neurons (`gelu_new(ffn x)`).
    Ffn,
    /// A conv's (or transposed conv's) output channels.
    Conv,
    /// One direction of a bidirectional LSTM's hidden units.
    Lstm,
}

/// Indices `offset + unit + k * stride` (`k < count`) along `axis` of the
/// checkpoint tensor `tensor` belong to a unit. Weight-normed weights are
/// named `<of>.weight` (folded: `weight_g` and `weight_v` share the slice).
#[derive(Debug, Clone)]
pub struct Slice {
    pub tensor: String,
    pub axis: usize,
    pub offset: usize,
    pub stride: usize,
    pub count: usize,
}

impl Slice {
    fn one(tensor: impl Into<String>, axis: usize) -> Self {
        Self { tensor: tensor.into(), axis, offset: 0, stride: 0, count: 1 }
    }
    fn at(tensor: impl Into<String>, axis: usize, offset: usize) -> Self {
        Self { tensor: tensor.into(), axis, offset, stride: 0, count: 1 }
    }
}

/// One neuron site.
#[derive(Debug, Clone)]
pub struct SiteInfo {
    pub name: String,
    pub kind: SiteKind,
    pub units: usize,
    /// The weights that make a unit's value.
    pub owns: Vec<Slice>,
    /// The weights that read a unit's value and nothing else's (where there
    /// is such a reader: not on a residual stream or a concatenation).
    pub feeds: Vec<Slice>,
}

#[derive(Clone)]
struct Lin {
    /// `[out, in]`.
    w: Tensor<2>,
    b: Option<Tensor<1>>,
}

#[derive(Clone)]
struct Conv {
    w: Tensor<3>,
    b: Option<Tensor<1>>,
    stride: usize,
    pad: usize,
    pad_out: usize,
    dil: usize,
    groups: usize,
    transposed: bool,
    site: usize,
}

#[derive(Clone)]
struct Lstm {
    /// Per direction: `[4h, in]`, `[4h, h]`, both biases summed `[4h]`.
    wih: [Tensor<2>; 2],
    whh: [Tensor<2>; 2],
    b: [Tensor<1>; 2],
    h: usize,
    /// The forward direction's site; the reverse is the next.
    site: usize,
}

/// `AdainResBlk1d`.
#[derive(Clone)]
struct AdaBlock {
    norm1: Lin,
    norm2: Lin,
    pool: Option<Conv>,
    conv1: Conv,
    conv2: Conv,
    sc: Option<Conv>,
}

/// `AdaINResBlock1`.
#[derive(Clone)]
struct ResStack {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    adain1: Vec<Lin>,
    adain2: Vec<Lin>,
    alpha1: Vec<Tensor<3>>,
    alpha2: Vec<Tensor<3>>,
}

#[derive(Clone)]
struct Ln(Tensor<1>, Tensor<1>);

#[derive(Clone)]
struct Bert {
    word: Tensor<2>,
    pos: Tensor<2>,
    typ: Tensor<2>,
    emb_ln: Ln,
    map: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    attn_ln: Ln,
    ffn: Lin,
    ffn_out: Lin,
    full_ln: Ln,
}

/// The whole Kokoro-82M in f32.
pub struct Kokoro {
    bert: Bert,
    bert_encoder: Lin,
    dur_lstms: Vec<(Lstm, Lin)>,
    pred_lstm: Lstm,
    dur_proj: Lin,
    shared: Lstm,
    f0: Vec<AdaBlock>,
    f0_proj: Conv,
    n: Vec<AdaBlock>,
    n_proj: Conv,
    embed: Tensor<2>,
    cnn: Vec<(Conv, Ln)>,
    te_lstm: Lstm,
    f0_conv: Conv,
    n_conv: Conv,
    encode: AdaBlock,
    asr_res: Conv,
    decode: Vec<AdaBlock>,
    noise_convs: Vec<Conv>,
    noise_res: Vec<ResStack>,
    ups: Vec<Conv>,
    resblocks: Vec<ResStack>,
    conv_post: Conv,
    /// The source's harmonic mix: `[1, 9]`, `[1]`.
    mix: Lin,
    /// STFT bases `[22, 1, 20]`: windowed cos | -sin, windowed inverse rfft.
    stft_fwd: Tensor<3>,
    stft_inv: Tensor<3>,
    window: Vec<f32>,
    sites: Vec<SiteInfo>,
    pub device: Device,
}

/// Every stage's output of one sentence ([`Kokoro::run`]).
pub struct Stages {
    /// `[1, T, 768]`.
    pub bert: Tensor<3>,
    /// `[1, T, 640]`.
    pub dur_enc: Tensor<3>,
    /// Unrounded frames a token `[T]`.
    pub durations: Tensor<1>,
    /// The durations the alignment used.
    pub used: Vec<i32>,
    /// `[1, 2F]` each.
    pub f0: Tensor<2>,
    pub n: Tensor<2>,
    /// `[1, 512, T]`.
    pub t_en: Tensor<3>,
    /// `[1, 1024, F]`.
    pub dec_encode: Tensor<3>,
    /// `[1, 1, 600 F]`.
    pub pcm: Tensor<3>,
}

/// The style row Kokoro uses for `n_tokens` phonemes (pads excluded) from a
/// voice pack of `rows × 256` floats.
#[must_use]
pub fn style_row(voice: &[f32], n_tokens: usize) -> &[f32] {
    let rows = voice.len() / STYLE_DIM;
    let r = n_tokens.min(rows).saturating_sub(1);
    &voice[r * STYLE_DIM..(r + 1) * STYLE_DIM]
}

/// Rounded durations as `forward_with_tokens` makes them (half to even, at least 1).
#[must_use]
pub fn round_durations(d: &Tensor<1>) -> Vec<i32> {
    d.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default().iter().map(|v| v.round_ties_even().max(1.0) as i32).collect()
}

/// Values by the names in the file, each taken once.
struct Reader {
    at: HashMap<String, crate::pytorch::Entry>,
    device: Device,
    sites: Vec<SiteInfo>,
}

impl Reader {
    fn has(&self, n: &str) -> bool {
        self.at.contains_key(n)
    }

    fn take(&mut self, n: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let e = self.at.remove(n).ok_or_else(|| format!("missing tensor `{n}`"))?;
        Ok((e.shape.clone(), e.values()?))
    }

    fn up<const D: usize>(&self, shape: Vec<usize>, v: Vec<f32>, n: &str) -> Result<Tensor<D>, String> {
        let s: [usize; D] = shape.clone().try_into().map_err(|_| format!("`{n}`: rank {} not {D}", shape.len()))?;
        Ok(Tensor::from_data(TensorData::new(v, s), &self.device))
    }

    fn t<const D: usize>(&mut self, n: &str) -> Result<Tensor<D>, String> {
        let (s, v) = self.take(n)?;
        self.up(s, v, n)
    }

    fn ln(&mut self, w: &str, b: &str) -> Result<Ln, String> {
        Ok(Ln(self.t(w)?, self.t(b)?))
    }

    fn lin(&mut self, of: &str) -> Result<Lin, String> {
        let b = format!("{of}.bias");
        Ok(Lin { w: self.t(&format!("{of}.weight"))?, b: if self.has(&b) { Some(self.t(&b)?) } else { None } })
    }

    fn site(&mut self, name: &str, kind: SiteKind, units: usize, owns: Vec<Slice>) -> usize {
        self.sites.push(SiteInfo { name: name.to_string(), kind, units, owns, feeds: Vec::new() });
        self.sites.len() - 1
    }

    fn feed(&mut self, site: usize, s: Slice) {
        self.sites[site].feeds.push(s);
    }

    /// A conv's weight, a weight norm (`g v / |v|`, over all but the first axis) folded in.
    fn conv_weight(&mut self, of: &str) -> Result<Tensor<3>, String> {
        let plain = format!("{of}.weight");
        if self.has(&plain) {
            return self.t(&plain);
        }
        let (_, g) = self.take(&format!("{of}.weight_g"))?;
        let (s, mut v) = self.take(&format!("{of}.weight_v"))?;
        crate::nn::conv::fold_weight_norm(&g, &mut v);
        self.up(s, v, of)
    }

    fn conv_any(&mut self, of: &str, stride: usize, pad: usize, dil: usize, groups: usize, transposed: bool, pad_out: usize) -> Result<Conv, String> {
        let w = self.conv_weight(of)?;
        let bn = format!("{of}.bias");
        let b = if self.has(&bn) { Some(self.t::<1>(&bn)?) } else { None };
        let [a, c, _] = w.dims();
        // Output channels: a conv's first axis; a transposed conv's second, times its groups.
        let (units, axis) = if transposed { if groups == 1 { (c, 1) } else { (c * groups, 0) } } else { (a, 0) };
        let mut owns = vec![Slice::one(format!("{of}.weight"), axis)];
        if b.is_some() {
            owns.push(Slice::one(bn, 0));
        }
        let site = self.site(of, SiteKind::Conv, units, owns);
        Ok(Conv { w, b, stride, pad, pad_out, dil, groups, transposed, site })
    }

    fn conv(&mut self, of: &str, stride: usize, pad: usize) -> Result<Conv, String> {
        self.conv_any(of, stride, pad, 1, 1, false, 0)
    }

    /// A conv that keeps the length.
    fn same(&mut self, of: &str, dil: usize) -> Result<Conv, String> {
        let k = [".weight_v", ".weight"].iter().find_map(|s| self.at.get(&format!("{of}{s}")).map(|e| e.shape[2])).ok_or_else(|| format!("missing tensor `{of}`"))?;
        self.conv_any(of, 1, (k * dil - dil) / 2, dil, 1, false, 0)
    }

    fn lstm(&mut self, of: &str) -> Result<Lstm, String> {
        let mut parts = Vec::new();
        let mut site = 0;
        for (d, sfx) in ["", "_reverse"].into_iter().enumerate() {
            let wih: Tensor<2> = self.t(&format!("{of}.weight_ih_l0{sfx}"))?;
            let whh: Tensor<2> = self.t(&format!("{of}.weight_hh_l0{sfx}"))?;
            let b = self.t::<1>(&format!("{of}.bias_ih_l0{sfx}"))? + self.t::<1>(&format!("{of}.bias_hh_l0{sfx}"))?;
            let h = whh.dims()[1];
            let gates = |n: &str| Slice { tensor: format!("{of}.{n}_l0{sfx}"), axis: 0, offset: 0, stride: h, count: 4 };
            let owns = vec![gates("weight_ih"), gates("weight_hh"), gates("bias_ih"), gates("bias_hh"), Slice::one(format!("{of}.weight_hh_l0{sfx}"), 1)];
            let s = self.site(&format!("{of}.{}", ["forward", "reverse"][d]), SiteKind::Lstm, h, owns);
            if d == 0 {
                site = s;
            }
            parts.push((wih, whh, b));
        }
        let (r, f) = (parts.pop().expect("two"), parts.pop().expect("two"));
        let h = f.1.dims()[1];
        Ok(Lstm { wih: [f.0, r.0], whh: [f.1, r.1], b: [f.2, r.2], h, site })
    }

    /// A unit of `site` (of `c` channels) feeds input channel `unit` of
    /// conv `of`, row `unit` and `c + unit` of the norm `fc`, and (with a
    /// `Snake`) its slope.
    fn feeds_norm_conv(&mut self, site: usize, c: usize, fc: &str, of: &str, alpha: Option<&str>) {
        self.feed(site, Slice::one(format!("{fc}.weight"), 0));
        self.feed(site, Slice::at(format!("{fc}.weight"), 0, c));
        self.feed(site, Slice::one(format!("{fc}.bias"), 0));
        self.feed(site, Slice::at(format!("{fc}.bias"), 0, c));
        if let Some(a) = alpha {
            self.feed(site, Slice::one(a, 1));
        }
        self.feed(site, Slice::one(format!("{of}.weight"), 1));
    }

    fn ada_block(&mut self, of: &str) -> Result<AdaBlock, String> {
        let part = |n: &str| format!("{of}.{n}");
        let norm1 = self.lin(&part("norm1.fc"))?;
        let pool = if self.has(&part("pool.weight_v")) || self.has(&part("pool.weight")) {
            let groups = self.at.get(&part("pool.weight_v")).or_else(|| self.at.get(&part("pool.weight"))).map_or(1, |e| e.shape[0]);
            let p = self.conv_any(&part("pool"), 2, 1, 1, groups, true, 1)?;
            self.feed(p.site, Slice::one(format!("{of}.conv1.weight"), 1));
            Some(p)
        } else {
            None
        };
        let conv1 = self.same(&part("conv1"), 1)?;
        let c = conv1.w.dims()[0];
        self.feeds_norm_conv(conv1.site, c, &part("norm2.fc"), &part("conv2"), None);
        let norm2 = self.lin(&part("norm2.fc"))?;
        let conv2 = self.same(&part("conv2"), 1)?;
        let sc = if self.has(&part("conv1x1.weight_v")) || self.has(&part("conv1x1.weight")) { Some(self.conv(&part("conv1x1"), 1, 0)?) } else { None };
        self.drop_affine(&part("norm1"));
        self.drop_affine(&part("norm2"));
        Ok(AdaBlock { norm1, norm2, pool, conv1, conv2, sc })
    }

    fn res_stack(&mut self, of: &str) -> Result<ResStack, String> {
        let mut r = ResStack { convs1: vec![], convs2: vec![], adain1: vec![], adain2: vec![], alpha1: vec![], alpha2: vec![] };
        for (j, d) in [1, 3, 5].into_iter().enumerate() {
            r.adain1.push(self.lin(&format!("{of}.adain1.{j}.fc"))?);
            let c1 = self.same(&format!("{of}.convs1.{j}"), d)?;
            let c = c1.w.dims()[0];
            self.feeds_norm_conv(c1.site, c, &format!("{of}.adain2.{j}.fc"), &format!("{of}.convs2.{j}"), Some(&format!("{of}.alpha2.{j}")));
            r.convs1.push(c1);
            r.adain2.push(self.lin(&format!("{of}.adain2.{j}.fc"))?);
            r.convs2.push(self.same(&format!("{of}.convs2.{j}"), 1)?);
            r.alpha1.push(self.t(&format!("{of}.alpha1.{j}"))?);
            r.alpha2.push(self.t(&format!("{of}.alpha2.{j}"))?);
            self.drop_affine(&format!("{of}.adain1.{j}"));
            self.drop_affine(&format!("{of}.adain2.{j}"));
        }
        Ok(r)
    }

    /// `AdaIN1d`'s instance norm affine is identity in the checkpoint
    /// (`affine=True` only for an old ONNX export); refuse one that is not.
    fn drop_affine(&mut self, of: &str) {
        for n in ["weight", "bias"] {
            let name = format!("{of}.norm.{n}");
            if let Some(e) = self.at.remove(&name) {
                let v = e.values().unwrap_or_default();
                let want = if n == "weight" { 1.0 } else { 0.0 };
                assert!(v.iter().all(|x| *x == want), "`{name}` is not identity");
            }
        }
    }
}

fn ad<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    Tensor::from_inner(t.clone())
}

impl Lin {
    fn ad(&self) -> Self {
        Self { w: ad(&self.w), b: self.b.as_ref().map(ad) }
    }
    /// `[.., in]` → `[.., out]` over the last axis of a rank-3 tensor.
    fn fwd(&self, x: Tensor<3>) -> Tensor<3> {
        let y = x.matmul(self.w.clone().transpose().unsqueeze());
        match &self.b {
            Some(b) => {
                let n = b.dims()[0];
                y + b.clone().reshape([1, 1, n])
            }
            None => y,
        }
    }
    fn fwd2(&self, x: Tensor<2>) -> Tensor<2> {
        self.fwd(x.unsqueeze()).squeeze_dim(0)
    }
}

impl Ln {
    fn ad(&self) -> Self {
        Self(ad(&self.0), ad(&self.1))
    }
    /// Layer norm over the last axis of `[1, t, c]`.
    fn fwd(&self, x: Tensor<3>, eps: f64) -> Tensor<3> {
        let c = self.0.dims()[0];
        norm_last(x, eps) * self.0.clone().reshape([1, 1, c]) + self.1.clone().reshape([1, 1, c])
    }
}

impl Conv {
    fn ad(&self) -> Self {
        Self { w: ad(&self.w), b: self.b.as_ref().map(ad), ..*self }
    }
}

impl Lstm {
    fn ad(&self) -> Self {
        Self { wih: self.wih.each_ref().map(ad), whh: self.whh.each_ref().map(ad), b: self.b.each_ref().map(ad), h: self.h, site: self.site }
    }
}

impl AdaBlock {
    fn ad(&self) -> Self {
        Self { norm1: self.norm1.ad(), norm2: self.norm2.ad(), pool: self.pool.as_ref().map(Conv::ad), conv1: self.conv1.ad(), conv2: self.conv2.ad(), sc: self.sc.as_ref().map(Conv::ad) }
    }
}

impl ResStack {
    fn ad(&self) -> Self {
        Self {
            convs1: self.convs1.iter().map(Conv::ad).collect(),
            convs2: self.convs2.iter().map(Conv::ad).collect(),
            adain1: self.adain1.iter().map(Lin::ad).collect(),
            adain2: self.adain2.iter().map(Lin::ad).collect(),
            alpha1: self.alpha1.iter().map(ad).collect(),
            alpha2: self.alpha2.iter().map(ad).collect(),
        }
    }
}

impl Bert {
    fn ad(&self) -> Self {
        Self {
            word: ad(&self.word),
            pos: ad(&self.pos),
            typ: ad(&self.typ),
            emb_ln: self.emb_ln.ad(),
            map: self.map.ad(),
            q: self.q.ad(),
            k: self.k.ad(),
            v: self.v.ad(),
            o: self.o.ad(),
            attn_ln: self.attn_ln.ad(),
            ffn: self.ffn.ad(),
            ffn_out: self.ffn_out.ad(),
            full_ln: self.full_ln.ad(),
        }
    }
}

/// Normalised over the last axis (no affine).
fn norm_last(x: Tensor<3>, eps: f64) -> Tensor<3> {
    let mean = x.clone().mean_dim(2);
    let c = x - mean;
    let var = c.clone().powi_scalar(2).mean_dim(2);
    c * (var + eps).sqrt().recip()
}

/// `gelu_new`: the tanh approximation (ALBERT's default `hidden_act`).
fn gelu_new(x: Tensor<3>) -> Tensor<3> {
    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    let inner = (x.clone() + x.clone().powi_scalar(3) * 0.044_715) * k;
    x.clone() * 0.5 * (activation::tanh(inner) + 1.0)
}

/// A conv site: the conv, nudged and watched in `[1, t, channels]`.
fn conv(c: &Conv, x: Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
    let y = if c.transposed {
        conv_transpose1d(x.clone(), c.w.clone(), c.b.clone(), ConvTransposeOptions::new([c.stride], [c.pad], [c.pad_out], [c.dil], c.groups))
    } else {
        conv1d(x.clone(), c.w.clone(), c.b.clone(), ConvOptions::new([c.stride], [c.pad], [c.dil], c.groups))
    };
    let act = watch.nudge(c.site, y.swap_dims(1, 2));
    watch.fired(c.site, &x.swap_dims(1, 2), &act);
    act.swap_dims(1, 2)
}

/// `AdaIN1d`: instance norm over time (eps 1e-5), then `(1 + gamma) x + beta` from the style `s` `[1, S]`. `x`: `[1, C, T]`.
fn adain(fc: &Lin, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
    let h = fc.fwd2(s.clone());
    let c = h.dims()[1] / 2;
    let g = h.clone().slice([0..1, 0..c]).reshape([1, c, 1]);
    let b = h.slice([0..1, c..2 * c]).reshape([1, c, 1]);
    let mean = x.clone().mean_dim(2);
    let xc = x - mean;
    let var = xc.clone().powi_scalar(2).mean_dim(2);
    (g + 1.0) * (xc * (var + 1e-5).sqrt().recip()) + b
}

/// `AdaLayerNorm` over channels of `[1, T, C]`.
fn ada_layer_norm(fc: &Lin, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
    let h = fc.fwd2(s.clone());
    let c = h.dims()[1] / 2;
    let g = h.clone().slice([0..1, 0..c]).reshape([1, 1, c]);
    let b = h.slice([0..1, c..2 * c]).reshape([1, 1, c]);
    norm_last(x, 1e-5) * (g + 1.0) + b
}

/// Snake: `x + sin(a x)^2 / a`.
fn snake(x: Tensor<3>, a: &Tensor<3>) -> Tensor<3> {
    let s = (x.clone() * a.clone()).sin();
    x + a.clone().recip() * s.powi_scalar(2)
}

/// Nearest ×2 along time of `[1, C, T]`.
fn twice(x: Tensor<3>) -> Tensor<3> {
    let [n, c, t] = x.dims();
    x.unsqueeze_dim::<4>(3).repeat_dim(3, 2).reshape([n, c, 2 * t])
}

fn block(b: &AdaBlock, x: Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> Tensor<3> {
    let mut y = activation::leaky_relu(adain(&b.norm1, x.clone(), s), 0.2);
    if let Some(p) = &b.pool {
        y = conv(p, y, watch);
    }
    y = conv(&b.conv1, y, watch);
    y = activation::leaky_relu(adain(&b.norm2, y, s), 0.2);
    y = conv(&b.conv2, y, watch);
    let mut short = if b.pool.is_some() { twice(x) } else { x };
    if let Some(c) = &b.sc {
        short = conv(c, short, watch);
    }
    (y + short) * std::f32::consts::FRAC_1_SQRT_2
}

fn res_stack(r: &ResStack, mut x: Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> Tensor<3> {
    for j in 0..r.convs1.len() {
        let t = snake(adain(&r.adain1[j], x.clone(), s), &r.alpha1[j]);
        let t = conv(&r.convs1[j], t, watch);
        let t = snake(adain(&r.adain2[j], t, s), &r.alpha2[j]);
        x = conv(&r.convs2[j], t, watch) + x;
    }
    x
}

/// A bidirectional LSTM over `[1, T, in]` → `[1, T, 2h]`, each direction a site.
fn lstm(m: &Lstm, x: Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
    let [_, t, i] = x.dims();
    let h = m.h;
    let dev = x.device();
    let x2 = x.clone().reshape([t, i]);
    let mut dirs = Vec::with_capacity(2);
    for d in 0..2 {
        let xw = x2.clone().matmul(m.wih[d].clone().transpose()) + m.b[d].clone().reshape([1, 4 * h]);
        let whh = m.whh[d].clone().transpose();
        let mut hs = Tensor::<2>::zeros([1, h], &dev);
        let mut cs = Tensor::<2>::zeros([1, h], &dev);
        let mut outs = vec![None; t];
        for k in 0..t {
            let step = if d == 0 { k } else { t - 1 - k };
            let g = xw.clone().slice([step..step + 1, 0..4 * h]) + hs.clone().matmul(whh.clone());
            let gi = activation::sigmoid(g.clone().slice([0..1, 0..h]));
            let gf = activation::sigmoid(g.clone().slice([0..1, h..2 * h]));
            let gg = activation::tanh(g.clone().slice([0..1, 2 * h..3 * h]));
            let go = activation::sigmoid(g.slice([0..1, 3 * h..4 * h]));
            cs = gf * cs + gi * gg;
            hs = go * activation::tanh(cs.clone());
            outs[step] = Some(hs.clone());
        }
        let seq = Tensor::cat(outs.into_iter().map(|o| o.expect("every step")).collect(), 0).unsqueeze::<3>();
        let act = watch.nudge(m.site + d, seq);
        watch.fired(m.site + d, &x, &act);
        dirs.push(act);
    }
    Tensor::cat(dirs, 2)
}

/// splitmix64, as `mummu::audio::source::Rng` and the reference's replay draw it.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

impl Kokoro {
    /// Read `kokoro-v1_0.pth`.
    ///
    /// # Errors
    /// The file cannot be read, or a tensor is missing or of another shape.
    pub fn open(pth: &Path, device: &Device) -> Result<Self, String> {
        let dict = crate::pytorch::StateDict::open(pth)?;
        let at = dict.tensors.into_iter().map(|mut e| {
            e.name = e.name.replacen(".module.", ".", 1);
            (e.name.clone(), e)
        });
        let mut r = Reader { at: at.collect(), device: device.clone(), sites: Vec::new() };
        let r = &mut r;

        // PL-BERT: one ALBERT layer, its feed-forward part traced at each depth.
        let a = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let ffn = format!("{a}.ffn");
        for l in 0..ALBERT_DEPTH {
            let s = r.site(&format!("bert.depth{l}.ffn"), SiteKind::Ffn, 0, vec![Slice::one(format!("{ffn}.weight"), 0), Slice::one(format!("{ffn}.bias"), 0)]);
            r.feed(s, Slice::one(format!("{a}.ffn_output.weight"), 1));
        }
        let bert = Bert {
            word: r.t("bert.embeddings.word_embeddings.weight")?,
            pos: r.t("bert.embeddings.position_embeddings.weight")?,
            typ: r.t("bert.embeddings.token_type_embeddings.weight")?,
            emb_ln: r.ln("bert.embeddings.LayerNorm.weight", "bert.embeddings.LayerNorm.bias")?,
            map: r.lin("bert.encoder.embedding_hidden_mapping_in")?,
            q: r.lin(&format!("{a}.attention.query"))?,
            k: r.lin(&format!("{a}.attention.key"))?,
            v: r.lin(&format!("{a}.attention.value"))?,
            o: r.lin(&format!("{a}.attention.dense"))?,
            attn_ln: r.ln(&format!("{a}.attention.LayerNorm.weight"), &format!("{a}.attention.LayerNorm.bias"))?,
            ffn: r.lin(&ffn)?,
            ffn_out: r.lin(&format!("{a}.ffn_output"))?,
            full_ln: r.ln(&format!("{a}.full_layer_layer_norm.weight"), &format!("{a}.full_layer_layer_norm.bias"))?,
        };
        let inter = bert.ffn.w.dims()[0];
        r.sites.iter_mut().take(ALBERT_DEPTH).for_each(|s| s.units = inter);
        let bert_encoder = r.lin("bert_encoder")?;

        let mut dur_lstms = Vec::new();
        for k in 0..3 {
            let l = r.lstm(&format!("predictor.text_encoder.lstms.{}", 2 * k))?;
            dur_lstms.push((l, r.lin(&format!("predictor.text_encoder.lstms.{}.fc", 2 * k + 1))?));
        }
        let pred_lstm = r.lstm("predictor.lstm")?;
        let dur_proj = r.lin("predictor.duration_proj.linear_layer")?;
        let shared = r.lstm("predictor.shared")?;
        let f0 = (0..3).map(|i| r.ada_block(&format!("predictor.F0.{i}"))).collect::<Result<Vec<_>, _>>()?;
        let f0_proj = r.conv("predictor.F0_proj", 1, 0)?;
        let n = (0..3).map(|i| r.ada_block(&format!("predictor.N.{i}"))).collect::<Result<Vec<_>, _>>()?;
        let n_proj = r.conv("predictor.N_proj", 1, 0)?;

        let embed = r.t("text_encoder.embedding.weight")?;
        let mut cnn = Vec::new();
        for i in 0..3 {
            let c = r.same(&format!("text_encoder.cnn.{i}.0"), 1)?;
            let ln = r.ln(&format!("text_encoder.cnn.{i}.1.gamma"), &format!("text_encoder.cnn.{i}.1.beta"))?;
            cnn.push((c, ln));
        }
        let te_lstm = r.lstm("text_encoder.lstm")?;

        let f0_conv = r.conv("decoder.F0_conv", 2, 1)?;
        let n_conv = r.conv("decoder.N_conv", 2, 1)?;
        let encode = r.ada_block("decoder.encode")?;
        let asr_res = r.conv("decoder.asr_res.0", 1, 0)?;
        let decode = (0..4).map(|i| r.ada_block(&format!("decoder.decode.{i}"))).collect::<Result<Vec<_>, _>>()?;

        const G: &str = "decoder.generator";
        let (mut noise_convs, mut noise_res, mut ups, mut resblocks) = (vec![], vec![], vec![], vec![]);
        // Per stage: the transposed conv's stride and padding, the excitation conv's.
        for (i, [stride, pad, ns, np]) in [[10, 5, 6, 3], [6, 3, 1, 0]].into_iter().enumerate() {
            noise_convs.push(r.conv(&format!("{G}.noise_convs.{i}"), ns, np)?);
            noise_res.push(r.res_stack(&format!("{G}.noise_res.{i}"))?);
            ups.push(r.conv_any(&format!("{G}.ups.{i}"), stride, pad, 1, 1, true, 0)?);
            for j in 0..3 {
                resblocks.push(r.res_stack(&format!("{G}.resblocks.{}", i * 3 + j))?);
            }
        }
        let conv_post = r.same(&format!("{G}.conv_post"), 1)?;
        let mix = r.lin(&format!("{G}.m_source.l_linear"))?;

        let mut left: Vec<&String> = r.at.keys().filter(|k| !k.starts_with("bert.pooler") && !k.ends_with("position_ids")).collect();
        if !left.is_empty() {
            left.sort();
            return Err(format!("{} unused tensors, e.g. {:?}", left.len(), &left[..left.len().min(5)]));
        }

        // The STFT, as `crate::nn::stft::Stft` builds it (periodic Hann; exact +0 imaginary basis at DC and Nyquist).
        let window: Vec<f32> = (0..N_FFT).map(|n| (std::f32::consts::PI * n as f32 / N_FFT as f32).sin().powi(2)).collect();
        let bins = N_FFT / 2 + 1;
        let (mut fwd, mut inv) = (vec![0.0f32; 2 * bins * N_FFT], vec![0.0f32; 2 * bins * N_FFT]);
        for k in 0..bins {
            let edge = k == 0 || 2 * k == N_FFT;
            let c = if edge { 1.0 } else { 2.0 };
            for n in 0..N_FFT {
                let a = 2.0 * std::f32::consts::PI * ((k * n) % N_FFT) as f32 / N_FFT as f32;
                fwd[k * N_FFT + n] = window[n] * a.cos();
                fwd[(bins + k) * N_FFT + n] = if edge { 0.0 } else { -window[n] * a.sin() };
                inv[k * N_FFT + n] = window[n] * c * a.cos() / N_FFT as f32;
                inv[(bins + k) * N_FFT + n] = -window[n] * c * a.sin() / N_FFT as f32;
            }
        }
        let basis = |v: Vec<f32>| Tensor::<3>::from_data(TensorData::new(v, [2 * bins, 1, N_FFT]), device);
        let sites = std::mem::take(&mut r.sites);
        Ok(Self {
            bert,
            bert_encoder,
            dur_lstms,
            pred_lstm,
            dur_proj,
            shared,
            f0,
            f0_proj,
            n,
            n_proj,
            embed,
            cnn,
            te_lstm,
            f0_conv,
            n_conv,
            encode,
            asr_res,
            decode,
            noise_convs,
            noise_res,
            ups,
            resblocks,
            conv_post,
            mix,
            stft_fwd: basis(fwd),
            stft_inv: basis(inv),
            window,
            sites,
            device: device.clone(),
        })
    }

    /// The same model on the autodiff device over the same buffers.
    #[must_use]
    pub fn on_autodiff(&self) -> Self {
        let blocks = |v: &Vec<AdaBlock>| v.iter().map(AdaBlock::ad).collect();
        let stacks = |v: &Vec<ResStack>| v.iter().map(ResStack::ad).collect();
        let convs = |v: &Vec<Conv>| v.iter().map(Conv::ad).collect();
        Self {
            bert: self.bert.ad(),
            bert_encoder: self.bert_encoder.ad(),
            dur_lstms: self.dur_lstms.iter().map(|(l, f)| (l.ad(), f.ad())).collect(),
            pred_lstm: self.pred_lstm.ad(),
            dur_proj: self.dur_proj.ad(),
            shared: self.shared.ad(),
            f0: blocks(&self.f0),
            f0_proj: self.f0_proj.ad(),
            n: blocks(&self.n),
            n_proj: self.n_proj.ad(),
            embed: ad(&self.embed),
            cnn: self.cnn.iter().map(|(c, l)| (c.ad(), l.ad())).collect(),
            te_lstm: self.te_lstm.ad(),
            f0_conv: self.f0_conv.ad(),
            n_conv: self.n_conv.ad(),
            encode: self.encode.ad(),
            asr_res: self.asr_res.ad(),
            decode: blocks(&self.decode),
            noise_convs: convs(&self.noise_convs),
            noise_res: stacks(&self.noise_res),
            ups: convs(&self.ups),
            resblocks: stacks(&self.resblocks),
            conv_post: self.conv_post.ad(),
            mix: self.mix.ad(),
            stft_fwd: ad(&self.stft_fwd),
            stft_inv: ad(&self.stft_inv),
            window: self.window.clone(),
            sites: self.sites.clone(),
            device: self.device.clone().autodiff(),
        }
    }

    /// Every neuron site, in the numbering the [`Watch`] sees.
    #[must_use]
    pub fn sites(&self) -> Vec<SiteInfo> {
        self.sites.clone()
    }

    fn ids(&self, ids: &[i32]) -> Tensor<1, Int> {
        Tensor::from_data(TensorData::new(ids.to_vec(), [ids.len()]), &self.device)
    }

    /// A style half `[1, 128]` of a 256-float row: `voice` the decoder's (first), else the prosody's.
    #[must_use]
    pub fn style(&self, row: &[f32], voice: bool) -> Tensor<2> {
        let half = if voice { &row[..STYLE_DIM / 2] } else { &row[STYLE_DIM / 2..] };
        Tensor::from_data(TensorData::new(half.to_vec(), [1, half.len()]), &self.device)
    }

    /// PL-BERT's last state `[1, T, 768]` of token ids (pads included).
    pub fn bert(&self, ids: &[i32], watch: &mut impl Watch) -> Tensor<3> {
        let b = &self.bert;
        let t = ids.len();
        let e = b.word.dims()[1];
        let pos = b.pos.clone().slice([0..t, 0..e]);
        let typ = b.typ.clone().slice([0..1, 0..e]);
        let x = (b.word.clone().select(0, self.ids(ids)) + pos + typ).unsqueeze::<3>();
        let mut x = b.map.fwd(b.emb_ln.fwd(x, 1e-12));
        let w = x.dims()[2];
        let (h, hd) = (ALBERT_HEADS, w / ALBERT_HEADS);
        for l in 0..ALBERT_DEPTH {
            let split = |y: Tensor<3>| y.reshape([1, t, h, hd]).swap_dims(1, 2);
            let q = split(b.q.fwd(x.clone()));
            let k = split(b.k.fwd(x.clone()));
            let v = split(b.v.fwd(x.clone()));
            let p = activation::softmax(q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt(), 3);
            let ctx = p.matmul(v).swap_dims(1, 2).reshape([1, t, w]);
            let a = b.attn_ln.fwd(x + b.o.fwd(ctx), 1e-12);
            let f = watch.nudge(l, gelu_new(b.ffn.fwd(a.clone())));
            watch.fired(l, &a, &f);
            x = b.full_ln.fwd(b.ffn_out.fwd(f) + a, 1e-12);
            watch.after(l, &x);
        }
        x
    }

    /// `bert_encoder`: `[1, T, 768]` → `d_en` `[1, T, 512]` (time-major).
    pub fn bert_encoder(&self, bert: Tensor<3>) -> Tensor<3> {
        self.bert_encoder.fwd(bert)
    }

    /// The prosody predictor's text encoder (`DurationEncoder`): `d_en` `[1, T, 512]` and the prosody style → `d` `[1, T, 640]`.
    pub fn dur_enc(&self, d_en: Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> Tensor<3> {
        let t = d_en.dims()[1];
        let st = s.clone().unsqueeze_dim::<3>(1).repeat_dim(1, t);
        let mut x = Tensor::cat(vec![d_en, st.clone()], 2);
        for (l, fc) in &self.dur_lstms {
            let y = lstm(l, x, watch);
            x = Tensor::cat(vec![ada_layer_norm(fc, y, s), st.clone()], 2);
        }
        x
    }

    /// Frames a token, unrounded, `[T]`, from `d` `[1, T, 640]`.
    pub fn durations(&self, d: Tensor<3>, speed: f32, watch: &mut impl Watch) -> Tensor<1> {
        let t = d.dims()[1];
        let x = lstm(&self.pred_lstm, d, watch);
        (activation::sigmoid(self.dur_proj.fwd(x)).sum_dim(2) / f64::from(speed)).reshape([t])
    }

    /// Tokens `[1, T, C]` repeated by `durations` → frames `[1, F, C]`
    /// (`x^T @ pred_aln_trg`, a one-hot alignment, as a gather).
    pub fn align(&self, x: Tensor<3>, durations: &[i32]) -> Tensor<3> {
        let idx: Vec<i32> = durations.iter().enumerate().flat_map(|(i, &d)| std::iter::repeat_n(i as i32, d.max(0) as usize)).collect();
        x.select(1, self.ids(&idx))
    }

    /// Pitch and energy `[1, 2F]` each from the aligned `d` (`en`, `[1, F, 640]`).
    pub fn f0n(&self, en: Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> (Tensor<2>, Tensor<2>) {
        let x = lstm(&self.shared, en, watch).swap_dims(1, 2);
        let mut f = x.clone();
        for b in &self.f0 {
            f = block(b, f, s, watch);
        }
        let f = conv(&self.f0_proj, f, watch);
        let mut n = x;
        for b in &self.n {
            n = block(b, n, s, watch);
        }
        let n = conv(&self.n_proj, n, watch);
        let [_, _, l] = f.dims();
        (f.reshape([1, l]), n.reshape([1, l]))
    }

    /// The text encoder: token ids (pads included) → `[1, 512, T]`.
    pub fn t_en(&self, ids: &[i32], watch: &mut impl Watch) -> Tensor<3> {
        let mut x = self.embed.clone().select(0, self.ids(ids)).unsqueeze::<3>().swap_dims(1, 2);
        for (c, ln) in &self.cnn {
            let y = conv(c, x, watch).swap_dims(1, 2);
            x = activation::leaky_relu(ln.fwd(y, 1e-5), 0.2).swap_dims(1, 2);
        }
        lstm(&self.te_lstm, x.swap_dims(1, 2), watch).swap_dims(1, 2)
    }

    /// The decoder's pitch and energy, halved: `[1, 1, F]` each.
    pub fn dec_inputs(&self, f0: &Tensor<2>, n: &Tensor<2>, watch: &mut impl Watch) -> (Tensor<3>, Tensor<3>) {
        (conv(&self.f0_conv, f0.clone().unsqueeze_dim(1), watch), conv(&self.n_conv, n.clone().unsqueeze_dim(1), watch))
    }

    /// `decoder.encode` over `asr` `[1, 512, F]` (the aligned `t_en`) and the halved curves → `[1, 1024, F]`.
    pub fn dec_encode(&self, asr: &Tensor<3>, f0: &Tensor<3>, n: &Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> Tensor<3> {
        block(&self.encode, Tensor::cat(vec![asr.clone(), f0.clone(), n.clone()], 1), s, watch)
    }

    /// The decoder's blocks after `encode` → features `[1, 512, 2F]`.
    pub fn dec_blocks(&self, mut x: Tensor<3>, asr: &Tensor<3>, f0: &Tensor<3>, n: &Tensor<3>, s: &Tensor<2>, watch: &mut impl Watch) -> Tensor<3> {
        let again = conv(&self.asr_res, asr.clone(), watch);
        let mut beside = true;
        for b in &self.decode {
            if beside {
                x = Tensor::cat(vec![x, again.clone(), f0.clone(), n.clone()], 1);
            }
            x = block(b, x, s, watch);
            beside &= b.pool.is_none();
        }
        x
    }

    /// The harmonic-plus-noise excitation `[600 F]` of the pitch `[1, 2F]`
    /// (`SourceModuleHnNSF`), with the noise of `seed`. No gradient: the
    /// reference makes it under `torch.no_grad`.
    pub fn excitation(&self, f0: &Tensor<2>, seed: u64) -> Tensor<1> {
        let dev = &self.device;
        let f0 = f0.clone().detach();
        let m = f0.dims()[1];
        let len = m * UPSAMPLE;
        let frames = f0.reshape([m, 1]);
        let mul = Tensor::<2>::from_data(TensorData::new((1..=HARMONICS).map(|k| k as f32).collect::<Vec<_>>(), [1, HARMONICS]), dev);
        let rad = (frames.clone() * mul) / SAMPLE_RATE as f64;
        let rad = rad.clone() - rad.floor();
        // torch's CPU cumsum accumulates f32 in f64. The ×1/300 linear
        // downsample of the nearest-upsampled radians reads each frame's
        // own value (taps 149 and 150), dropping upstream's random initial
        // phase at sample 0; its draws are still consumed below.
        let acc = rad.cast(FloatDType::F64).cumsum(0).cast(FloatDType::F32);
        let phase = acc * 2.0 * std::f32::consts::PI * UPSAMPLE as f32; // [m, 9]
        let scale = (1.0f64 / UPSAMPLE as f64) as f32;
        let (mut i0s, mut i1s, mut l0s, mut l1s, mut fr) = (Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len));
        for j in 0..len {
            let src = ((j as f32 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (src as usize).min(m - 1);
            let l1 = src - i0 as f32;
            i0s.push(i0 as i32);
            i1s.push((i0 + 1).min(m - 1) as i32);
            l0s.push(1.0 - l1);
            l1s.push(l1);
            fr.push((j / UPSAMPLE) as i32);
        }
        let col = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v, [len, 1]), dev);
        // torch's CPU kernel: fma(l0, p0, l1 p1), one rounding; in f64 the
        // product of two f32 is exact (one in 1e7 sums may round twice).
        let b = phase.clone().select(0, self.ids(&i1s)) * col(l1s);
        let p = (phase.select(0, self.ids(&i0s)).cast(FloatDType::F64) * col(l0s).cast(FloatDType::F64) + b.cast(FloatDType::F64)).cast(FloatDType::F32);
        let uv = frames.greater_elem(10.0).float().select(0, self.ids(&fr)); // [len, 1]
        let mut rng = Rng::new(seed);
        for _ in 0..HARMONICS {
            let _ = rng.uniform();
        }
        let noise: Vec<f32> = (0..len * HARMONICS).map(|_| rng.normal()).collect();
        let noise = Tensor::<2>::from_data(TensorData::new(noise, [len, HARMONICS]), dev);
        let amp = uv.clone() * 0.003 + (uv.clone().neg() + 1.0) * (0.1f32 / 3.0);
        let v = p.sin() * 0.1 * uv + amp * noise;
        activation::tanh(self.mix.fwd2(v)).reshape([len])
    }

    /// The excitation's STFT `[1, 22, 120 F + 1]` (magnitude | phase).
    pub fn source(&self, f0: &Tensor<2>, seed: u64) -> Tensor<3> {
        let har = self.excitation(f0, seed);
        let len = har.dims()[0];
        // STFT, center, reflect padding.
        let pad = N_FFT / 2;
        let idx: Vec<i32> = (1..=pad).rev().chain(0..len).chain((0..pad).map(|i| len - 2 - i)).map(|i| i as i32).collect();
        let src = har.select(0, self.ids(&idx)).reshape([1, 1, len + 2 * pad]);
        let spec = conv1d(src, self.stft_fwd.clone(), None, ConvOptions::new([HOP], [0], [1], 1));
        let bins = N_FFT / 2 + 1;
        let f = spec.dims()[2];
        let re = spec.clone().slice([0..1, 0..bins, 0..f]);
        let im = spec.slice([0..1, bins..2 * bins, 0..f]);
        let mag = (re.clone() * re.clone() + im.clone() * im.clone()).sqrt();
        // The branch cut pinned to +π where the imaginary part is rounding noise on a negative real (torch's +0).
        let edge = im.clone().abs().lower_equal(mag.clone() * 1e-4).bool_and(re.clone().lower_elem(0.0));
        let ph = im.atan2(re).mask_fill(edge, std::f32::consts::PI);
        Tensor::cat(vec![mag, ph], 1)
    }

    /// The vocoder: features `[1, 512, 2F]`, the voice style, the pitch
    /// `[1, 2F]` → samples `[1, 1, 600 F]`.
    pub fn generator(&self, x: Tensor<3>, s: &Tensor<2>, f0: &Tensor<2>, seed: u64, watch: &mut impl Watch) -> Tensor<3> {
        let (mag, phase) = self.spectrum(x, s, f0, seed, watch);
        self.istft(mag, phase)
    }

    /// The vocoder up to its inverse STFT: magnitude and phase `[1, 11, 120 F + 1]`.
    pub fn spectrum(&self, mut x: Tensor<3>, s: &Tensor<2>, f0: &Tensor<2>, seed: u64, watch: &mut impl Watch) -> (Tensor<3>, Tensor<3>) {
        let har = self.source(f0, seed);
        let stages = self.ups.len();
        let each = self.resblocks.len() / stages;
        for i in 0..stages {
            x = activation::leaky_relu(x, 0.1);
            let xs = conv(&self.noise_convs[i], har.clone(), watch);
            let xs = res_stack(&self.noise_res[i], xs, s, watch);
            x = conv(&self.ups[i], x, watch);
            if i + 1 == stages {
                let [_, c, t] = x.dims();
                x = Tensor::cat(vec![x.clone().slice([0..1, 0..c, 1..2]), x], 2);
                debug_assert_eq!(x.dims()[2], t + 1);
            }
            x = x + xs;
            let mut acc: Option<Tensor<3>> = None;
            for j in 0..each {
                let y = res_stack(&self.resblocks[i * each + j], x.clone(), s, watch);
                acc = Some(match acc {
                    Some(a) => a + y,
                    None => y,
                });
            }
            x = acc.expect("stacks") / each as f64;
        }
        x = activation::leaky_relu(x, 0.01);
        let x = conv(&self.conv_post, x, watch);
        let [_, c, fr] = x.dims();
        let bins = c / 2;
        let mag = x.clone().slice([0..1, 0..bins, 0..fr]).exp();
        let phase = x.slice([0..1, bins..c, 0..fr]).sin();
        (mag, phase)
    }

    /// `torch.istft` (center): `[1, 1, 5 (frames - 1)]`.
    pub fn istft(&self, mag: Tensor<3>, phase: Tensor<3>) -> Tensor<3> {
        let fr = mag.dims()[2];
        let pad = N_FFT / 2;
        let ri = Tensor::cat(vec![mag.clone() * phase.clone().cos(), mag * phase.sin()], 1);
        let ola = conv_transpose1d(ri, self.stft_inv.clone(), None, ConvTransposeOptions::new([HOP], [0], [0], [1], 1));
        let full = (fr - 1) * HOP + N_FFT;
        let mut env = vec![0.0f32; full];
        for f in 0..fr {
            for n in 0..N_FFT {
                env[f * HOP + n] += self.window[n] * self.window[n];
            }
        }
        let out = HOP * (fr - 1);
        let inv: Vec<f32> = env[pad..pad + out].iter().map(|e| if *e > 1e-11 { 1.0 / e } else { 0.0 }).collect();
        let inv = Tensor::<3>::from_data(TensorData::new(inv, [1, 1, out]), &self.device);
        ola.slice([0..1, 0..1, pad..pad + out]) * inv
    }

    /// The whole sentence: `ids` without pads, a 256-float style row, the
    /// durations the alignment uses (pads included; `None`: the predicted ones, rounded).
    pub fn run(&self, ids: &[i32], row: &[f32], speed: f32, durations: Option<&[i32]>, seed: u64, watch: &mut impl Watch) -> Stages {
        let ids: Vec<i32> = std::iter::once(0).chain(ids.iter().copied()).chain([0]).collect();
        let (voice, manner) = (self.style(row, true), self.style(row, false));
        let bert = self.bert(&ids, watch);
        let d = self.dur_enc(self.bert_encoder(bert.clone()), &manner, watch);
        let dur = self.durations(d.clone(), speed, watch);
        let used = durations.map_or_else(|| round_durations(&dur), <[i32]>::to_vec);
        let (f0, n) = self.f0n(self.align(d.clone(), &used), &manner, watch);
        let t_en = self.t_en(&ids, watch);
        let asr = self.align(t_en.clone().swap_dims(1, 2), &used).swap_dims(1, 2);
        let (f0h, nh) = self.dec_inputs(&f0, &n, watch);
        let enc = self.dec_encode(&asr, &f0h, &nh, &voice, watch);
        let x = self.dec_blocks(enc.clone(), &asr, &f0h, &nh, &voice, watch);
        let pcm = self.generator(x, &voice, &f0, seed, watch);
        Stages { bert, dur_enc: d, durations: dur, used, f0, n, t_en, dec_encode: enc, pcm }
    }
}
