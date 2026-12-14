//! Offline structured pruning of Kokoro's vocoder with light fine-tuning by
//! self-distillation (no dataset):
//!
//! `vocoder-distill PTH VOICE.f32 OUT.safetensors [SENTENCES] [STEPS] [STAGES] [CROP]`
//! (`--features distill`).
//!
//! The pruning: each upsampling stage averages three `AdaINResBlock1`
//! branches (kernels 3, 7, 11); the kernel-11 branch is the most expensive
//! and is dropped (`STAGES` = `both` (default) or `last`). The kept
//! branches' convs are then fine-tuned with burn autodiff so that the
//! vocoder's **output** (`conv_post`'s log-magnitude and the complex
//! spectrum `mag·e^{i·sin(phase)}` the iSTFT overlap-adds,
//! through both stages, the second upsample and the noise branch) matches
//! the **unpruned model** (the teacher), on the stage inputs (whole
//! sentences by default: the AdaIN instance norms then see the same
//! statistics as at inference; `CROP` > 0 trains on random crops of that
//! many stage-1 steps instead, which is faster but generalises badly)
//! captured from the full model synthesising synthetic phoneme sentences (a
//! bigram walk over the built-in sample's ids). The result is a safetensors
//! file of the fine-tuned convs (`decoder.generator.resblocks.{i}.convs{1,2}.
//! {j}.{weight,bias}`, `[co, ci, k]`); the `STAGES = both` run with the
//! complex-spectrum loss is what ships as Kokoro's vocoder variant
//! (`mummu-models` release `kokoro-v1`, [`Kokoro::set_vocoder_variant`]).
//!
//! Reports the held-out RMS error of the output log-magnitude (dB) before
//! and after fine-tuning.

use std::path::Path;

use burn::tensor::module::{conv_transpose1d, conv1d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions};
use burn::tensor::{Device, Tensor, TensorData, activation};
use mummu::models::kokoro::{Kokoro, ResBlockParams, read_voice};


struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Plausible phoneme-id sentences: a bigram walk over the sample sentences.
fn sentences(n: usize, rng: &mut Rng, lens: (usize, usize)) -> Vec<Vec<u32>> {
    let lines: Vec<Vec<u32>> = include_str!("../src/models/kokoro-sample-ids.txt")
        .lines()
        .map(|l| l.split_whitespace().filter_map(|t| t.parse().ok()).collect())
        .collect();
    let mut next: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    for l in &lines {
        for w in l.windows(2) {
            next.entry(w[0]).or_default().push(w[1]);
        }
    }
    let starts: Vec<u32> = lines.iter().map(|l| l[0]).collect();
    (0..n)
        .map(|_| {
            let len = lens.0 + rng.below(lens.1 - lens.0);
            let mut s = vec![starts[rng.below(starts.len())]];
            while s.len() < len {
                let last = *s.last().expect("nonempty");
                match next.get(&last) {
                    Some(v) if last != 4 => s.push(v[rng.below(v.len())]),
                    _ => s.push(starts[rng.below(starts.len())]),
                }
            }
            if *s.last().expect("nonempty") != 4 {
                s.push(4);
            }
            s
        })
        .collect()
}

fn up<const D: usize>(v: &[f32], shape: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::<1>::from_data(TensorData::new(v.to_vec(), [v.len()]), (dev, mummu::backend::float_dtype(dev))).reshape(shape)
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("readback")
}

/// One branch's trainable convs on a device.
struct Branch {
    w1: Vec<Tensor<3>>,
    b1: Vec<Tensor<1>>,
    w2: Vec<Tensor<3>>,
    b2: Vec<Tensor<1>>,
}

impl Branch {
    fn new(p: &ResBlockParams, dev: &Device, grad: bool) -> Self {
        let g = |t: Tensor<3>| if grad { t.require_grad() } else { t };
        let g1 = |t: Tensor<1>| if grad { t.require_grad() } else { t };
        Self {
            w1: p.convs1.iter().map(|(w, _, s)| g(up(w, *s, dev))).collect(),
            b1: p.convs1.iter().map(|(_, b, s)| g1(up(b, [s[0]], dev))).collect(),
            w2: p.convs2.iter().map(|(w, _, s)| g(up(w, *s, dev))).collect(),
            b2: p.convs2.iter().map(|(_, b, s)| g1(up(b, [s[0]], dev))).collect(),
        }
    }

    fn params(&self) -> Vec<ParamRef> {
        let mut v = Vec::new();
        for j in 0..3 {
            v.push(ParamRef::W3(self.w1[j].clone()));
            v.push(ParamRef::W1(self.b1[j].clone()));
            v.push(ParamRef::W3(self.w2[j].clone()));
            v.push(ParamRef::W1(self.b2[j].clone()));
        }
        v
    }

    fn set_params(&mut self, v: Vec<ParamRef>) {
        let mut it = v.into_iter();
        for j in 0..3 {
            self.w1[j] = it.next().expect("p").w3();
            self.b1[j] = it.next().expect("p").w1();
            self.w2[j] = it.next().expect("p").w3();
            self.b2[j] = it.next().expect("p").w1();
        }
    }
}

#[derive(Clone)]
enum ParamRef {
    W3(Tensor<3>),
    W1(Tensor<1>),
}
impl ParamRef {
    fn w3(self) -> Tensor<3> {
        match self {
            Self::W3(t) => t,
            Self::W1(_) => unreachable!(),
        }
    }
    fn w1(self) -> Tensor<1> {
        match self {
            Self::W1(t) => t,
            Self::W3(_) => unreachable!(),
        }
    }
}

/// Style-dependent constants of a branch.
struct Consts {
    k: usize,
    dil: [usize; 3],
    g1: Vec<Tensor<3>>,
    be1: Vec<Tensor<3>>,
    g2: Vec<Tensor<3>>,
    be2: Vec<Tensor<3>>,
    a1: Vec<Tensor<3>>,
    a2: Vec<Tensor<3>>,
}

impl Consts {
    fn new(p: &ResBlockParams, dev: &Device) -> Self {
        let c = |v: &[f32]| up(v, [1, v.len(), 1], dev);
        let g = |v: &[(Vec<f32>, Vec<f32>)], first: bool| -> Vec<Tensor<3>> {
            v.iter().map(|(gm, bt)| if first { c(&gm.iter().map(|x| 1.0 + x).collect::<Vec<_>>()) } else { c(bt) }).collect()
        };
        Self {
            k: p.k,
            dil: p.dil,
            g1: g(&p.adain1, true),
            be1: g(&p.adain1, false),
            g2: g(&p.adain2, true),
            be2: g(&p.adain2, false),
            a1: p.alpha1.iter().map(|a| c(a)).collect(),
            a2: p.alpha2.iter().map(|a| c(a)).collect(),
        }
    }
}

fn adain_snake(x: Tensor<3>, g: &Tensor<3>, b: &Tensor<3>, a: &Tensor<3>) -> Tensor<3> {
    let (var, mean) = x.clone().var_mean_bias(2);
    let y = (x - mean) / (var + 1e-5).sqrt() * g.clone() + b.clone();
    let s = (y.clone() * a.clone()).sin();
    y + s.clone() * s / a.clone()
}

fn branch_fwd(mut x: Tensor<3>, br: &Branch, c: &Consts) -> Tensor<3> {
    for j in 0..3 {
        let d = c.dil[j];
        let t = adain_snake(x.clone(), &c.g1[j], &c.be1[j], &c.a1[j]);
        let t = conv1d(t, br.w1[j].clone(), Some(br.b1[j].clone()), ConvOptions::new([1], [(c.k * d - d) / 2], [d], 1));
        let t = adain_snake(t, &c.g2[j], &c.be2[j], &c.a2[j]);
        let t = conv1d(t, br.w2[j].clone(), Some(br.b2[j].clone()), ConvOptions::new([1], [(c.k - 1) / 2], [1], 1));
        x = x + t;
    }
    x
}

/// The vocoder after the resblocks' first stage, fixed.
struct Tail {
    ups_w: Tensor<3>,
    ups_b: Tensor<1>,
    post_w: Tensor<3>,
    post_b: Tensor<1>,
}

impl Tail {
    fn new(t: &[(Vec<f32>, Vec<f32>, [usize; 3]); 2], dev: &Device) -> Self {
        Self {
            ups_w: up(&t[0].0, t[0].2, dev),
            ups_b: up(&t[0].1, [t[0].2[1]], dev),
            post_w: up(&t[1].0, t[1].2, dev),
            post_b: up(&t[1].1, [t[1].2[0]], dev),
        }
    }
}

/// Average of `branches` on `x`.
fn stage(x: &Tensor<3>, br: &[&Branch], cs: &[&Consts]) -> Tensor<3> {
    let mut acc = branch_fwd(x.clone(), br[0], cs[0]);
    for (b, c) in br.iter().zip(cs).skip(1) {
        acc = acc + branch_fwd(x.clone(), b, c);
    }
    acc.div_scalar(br.len() as f32)
}

/// Stage 1 → upsample ×6 (+ reflect pad 1) + noise → stage 2 → `conv_post`.
fn chain(x0: &Tensor<3>, xs1: &Tensor<3>, s0: (&[&Branch], &[&Consts]), s1: (&[&Branch], &[&Consts]), tail: &Tail) -> Tensor<3> {
    let y = activation::leaky_relu(stage(x0, s0.0, s0.1), 0.1);
    let y = conv_transpose1d(y, tail.ups_w.clone(), Some(tail.ups_b.clone()), ConvTransposeOptions::new([6], [3], [0], [1], 1));
    let [b, c, _] = y.dims();
    let y = Tensor::cat(vec![y.clone().slice([0..b, 0..c, 1..2]), y], 2) + xs1.clone();
    let y = activation::leaky_relu(stage(&y, s1.0, s1.1), 0.01);
    conv1d(y, tail.post_w.clone(), Some(tail.post_b.clone()), ConvOptions::new([1], [3], [1], 1))
}

/// Log-magnitude and sin(phase) channels (11 each).
fn split(y: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let [b, c, t] = y.dims();
    (y.clone().slice([0..b, 0..c / 2, 0..t]), y.slice([0..b, c / 2..c, 0..t]).sin())
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 4, "usage: vocoder-distill PTH VOICE.f32 OUT.safetensors [SENTENCES] [STEPS] [both|last]");
    let n_sent: usize = a.get(4).map_or(96, |s| s.parse().expect("sentences"));
    let steps: usize = a.get(5).map_or(600, |s| s.parse().expect("steps"));
    let drop0 = a.get(6).map(String::as_str) != Some("last");
    let crop: usize = a.get(7).map_or(0, |s| s.parse().expect("crop"));
    // The teacher is the unpruned model at full precision.
    // SAFETY: single-threaded here, before any other thread reads the env.
    unsafe {
        std::env::set_var("MUMMU_AUTO", "off");
    }
    let dev = mummu::backend::cpu_device();
    let mut model = Kokoro::load(Path::new(&a[1]), &dev).expect("load");
    let voice = read_voice(Path::new(&a[2])).expect("voice");
    let mut rng = Rng(0x5EED);
    // Whole sentences: short ones keep a training step affordable.
    let sents = sentences(n_sent, &mut rng, if crop == 0 { (10, 36) } else { (15, 85) });
    // Crops: (stage-1 input [256][L], noise for stage 2 [128][6L+1], n_tokens).
    let mut crops: Vec<(Vec<f32>, usize, Vec<f32>, usize, usize)> = Vec::new();
    let t0 = std::time::Instant::now();
    let cut = |x: &[f32], c: usize, t: usize, s0: usize, l: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(c * l);
        for ch in 0..c {
            v.extend_from_slice(&x[ch * t + s0..ch * t + s0 + l]);
        }
        v
    };
    for ids in &sents {
        let style = Kokoro::style_row(&voice, ids.len()).to_vec();
        let (_, caps) = model.distill_stage_inputs(ids, &style).expect("capture");
        let [_, (x0, c0, t0s), (n1, c1, t1), _] = <[_; 4]>::try_from(caps).expect("4 captures");
        let l = if crop == 0 { t0s } else { crop.min(t0s) };
        let l1 = (6 * l + 1).min(t1);
        for _ in 0..if crop == 0 { 1 } else { 2 } {
            let s0 = rng.below(t0s - l + 1);
            if 6 * s0 + l1 > t1 {
                continue;
            }
            crops.push((cut(&x0, c0, t0s, s0, l), c0, cut(&n1, c1, t1, 6 * s0, l1), c1, ids.len()));
        }
    }
    eprintln!("captured {} sentences ({} crops) in {:.0}s", sents.len(), crops.len(), t0.elapsed().as_secs_f64());
    let ad = dev.clone().autodiff();
    let tail_host = model.distill_tail().expect("tail");
    let (tail, tail_ad) = (Tail::new(&tail_host, &dev), Tail::new(&tail_host, &ad));
    // Style constants per distinct style row (keyed by token count): [block][device].
    let mut consts: std::collections::HashMap<usize, (Vec<Consts>, Vec<Consts>)> = std::collections::HashMap::new();
    for c in &crops {
        consts.entry(c.4).or_insert_with(|| {
            let style = Kokoro::style_row(&voice, c.4).to_vec();
            let p: Vec<ResBlockParams> = (0..6).map(|j| model.distill_resblock(j, &style).expect("params")).collect();
            (p.iter().map(|p| Consts::new(p, &dev)).collect(), p.iter().map(|p| Consts::new(p, &ad)).collect())
        });
    }
    let style0 = Kokoro::style_row(&voice, 40).to_vec();
    let params: Vec<ResBlockParams> = (0..6).map(|j| model.distill_resblock(j, &style0).expect("params")).collect();
    let teacher: Vec<Branch> = params.iter().map(|p| Branch::new(p, &dev, false)).collect();
    // Trainable: stage-1 branches 0, 1 (when dropping there) and stage-2 branches 3, 4.
    let train_idx: Vec<usize> = if drop0 { vec![0, 1, 3, 4] } else { vec![3, 4] };
    let mut student: Vec<Branch> = train_idx.iter().map(|&j| Branch::new(&params[j], &ad, true)).collect();
    let held = (crops.len() / 10).max(2);
    let (train, test) = crops.split_at(crops.len() - held);
    let up3 = |v: &[f32], c: usize, d: &Device| up(v, [1, c, v.len() / c], d);
    let teacher_out = |x0: &Tensor<3>, xs1: &Tensor<3>, cs: &[Consts]| {
        let tb: Vec<&Branch> = teacher.iter().collect();
        let tc: Vec<&Consts> = cs.iter().collect();
        chain(x0, xs1, (&tb[0..3], &tc[0..3]), (&tb[3..6], &tc[3..6]), &tail)
    };
    // The student's chain on `d` with its branches `sb` (indexed like `train_idx`).
    let student_out = |x0: &Tensor<3>, xs1: &Tensor<3>, cs: &[Consts], sb: &[Branch], tl: &Tail, fixed: &[Branch]| {
        let c: Vec<&Consts> = cs.iter().collect();
        if drop0 {
            chain(x0, xs1, (&[&sb[0], &sb[1]], &c[0..2]), (&[&sb[2], &sb[3]], &[c[3], c[4]]), tl)
        } else {
            let f: Vec<&Branch> = fixed.iter().collect();
            chain(x0, xs1, (&f[0..3], &c[0..3]), (&[&sb[0], &sb[1]], &[c[3], c[4]]), tl)
        }
    };
    let eval = |student: &[Branch], name: &str| {
        let sb: Vec<Branch> = student
            .iter()
            .map(|b| Branch {
                w1: b.w1.iter().map(|t| up(&host(t.clone().detach()), t.dims(), &dev)).collect(),
                b1: b.b1.iter().map(|t| up(&host(t.clone().detach()), t.dims(), &dev)).collect(),
                w2: b.w2.iter().map(|t| up(&host(t.clone().detach()), t.dims(), &dev)).collect(),
                b2: b.b2.iter().map(|t| up(&host(t.clone().detach()), t.dims(), &dev)).collect(),
            })
            .collect();
        let (mut e, mut n, mut ce, mut cs_) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        for (x0, c0, n1, c1, k) in test {
            let cs = &consts[k].0;
            let (x0, xs1) = (up3(x0, *c0, &dev), up3(n1, *c1, &dev));
            let (mt, pt) = split(teacher_out(&x0, &xs1, cs));
            let (ms, ps) = split(student_out(&x0, &xs1, cs, &sb, &tail, &teacher[0..3]));
            let (mt, pt, ms, ps) = (host(mt), host(pt), host(ms), host(ps));
            for i in 0..mt.len() {
                e += f64::from(mt[i] - ms[i]).powi(2);
                n += 1;
                let (a, b) = (f64::from(mt[i]).exp(), f64::from(ms[i]).exp());
                let (pa, pb) = (f64::from(pt[i]), f64::from(ps[i]));
                ce += (a * pa.cos() - b * pb.cos()).powi(2) + (a * pa.sin() - b * pb.sin()).powi(2);
                cs_ += a * a;
            }
        }
        // log-magnitude is natural log: × 20/ln 10 for dB.
        let db = (e / n.max(1) as f64).sqrt() * 20.0 / std::f64::consts::LN_10;
        let snr = 10.0 * (cs_ / ce.max(1e-30)).log10();
        eprintln!("{name}: held-out output log-magnitude RMS error {db:.2} dB, complex-spectrum SNR {snr:.1} dB");
        db
    };
    let before = eval(&student, "kernel-11 branch dropped, untuned");
    // Adam.
    let (lr, b1, b2, eps) = (1e-4f32, 0.9f32, 0.999f32, 1e-8f32);
    let mut m: Vec<Vec<ParamRef>> = student.iter().map(|b| b.params().into_iter().map(|p| zeros(&p)).collect()).collect();
    let mut v = m.clone();
    let t1 = std::time::Instant::now();
    let fixed_ad: Vec<Branch> = if drop0 { Vec::new() } else { params[0..3].iter().map(|p| Branch::new(p, &ad, false)).collect() };
    for step in 1..=steps {
        let (x0, c0, n1, c1, k) = &train[rng.below(train.len())];
        let cs = &consts[k];
        let (mt, pt) = split(teacher_out(&up3(x0, *c0, &dev), &up3(n1, *c1, &dev), &cs.0));
        let (mt, pt) = (up3(&host(mt), 11, &ad), up3(&host(pt), 11, &ad));
        let (ms, ps) = split(student_out(&up3(x0, *c0, &ad), &up3(n1, *c1, &ad), &cs.1, &student, &tail_ad, &fixed_ad));
        // Log-magnitude (quiet bins) + complex spectrum relative to its
        // energy (loud bins and phase coherence through the overlap-add).
        let ri = |m: Tensor<3>, p: Tensor<3>| {
            let mag = m.exp();
            (mag.clone() * p.clone().cos(), mag * p.sin())
        };
        let (rt, it) = ri(mt.clone(), pt);
        let norm = host((rt.clone() * rt.clone() + it.clone() * it.clone()).mean().detach())[0].max(1e-8);
        let (rs, is) = ri(ms.clone(), ps);
        let loss = (ms - mt).powf_scalar(2.0).mean()
            + ((rs - rt).powf_scalar(2.0).mean() + (is - it).powf_scalar(2.0).mean()).div_scalar(norm);
        let grads = loss.backward();
        if step % 25 == 0 || step == 1 {
            eprintln!("step {step}: loss {:.3e} ({:.0}s)", host(loss.clone().detach())[0], t1.elapsed().as_secs_f64());
        }
        let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for (bi, br) in student.iter_mut().enumerate() {
            let ps = br.params();
            let mut new = Vec::with_capacity(ps.len());
            for (pi, p) in ps.into_iter().enumerate() {
                macro_rules! upd {
                    ($t:expr, $mm:expr, $vv:expr, $wrap:path) => {{
                        let g = $t.grad(&grads).expect("grad");
                        let mm = $mm.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
                        let vv = $vv.clone().mul_scalar(b2) + (g.clone() * g).mul_scalar(1.0 - b2);
                        let stepv = mm.clone().div_scalar(c1) / (vv.clone().div_scalar(c2).sqrt() + eps);
                        let np = $t.clone().inner() - stepv.mul_scalar(lr);
                        ($wrap(Tensor::from_inner(np).require_grad()), $wrap(mm), $wrap(vv))
                    }};
                }
                let (np, nm, nv) = match (p, m[bi][pi].clone(), v[bi][pi].clone()) {
                    (ParamRef::W3(t), ParamRef::W3(mm), ParamRef::W3(vv)) => upd!(t, mm, vv, ParamRef::W3),
                    (ParamRef::W1(t), ParamRef::W1(mm), ParamRef::W1(vv)) => upd!(t, mm, vv, ParamRef::W1),
                    _ => unreachable!(),
                };
                m[bi][pi] = nm;
                v[bi][pi] = nv;
                new.push(np);
            }
            br.set_params(new);
        }
    }
    let after = eval(&student, "kernel-11 branch dropped, fine-tuned");
    eprintln!("output log-magnitude error {before:.2} dB -> {after:.2} dB");
    // Safetensors: JSON header (8-byte aligned) then the f32 payload.
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::json!({ "branch_drop": if drop0 { "2" } else { "1" } }));
    let mut payload: Vec<u8> = Vec::new();
    for (br, &blk) in student.iter().zip(&train_idx) {
        for l in 0..3 {
            for (which, w, b) in [("convs1", &br.w1[l], &br.b1[l]), ("convs2", &br.w2[l], &br.b2[l])] {
                let shape = w.dims();
                let (w, b) = (host(w.clone().detach()), host(b.clone().detach()));
                for (suffix, v, sh) in [("weight", w, shape.to_vec()), ("bias", b, vec![shape[0]])] {
                    let at = payload.len();
                    payload.extend(v.iter().flat_map(|f| f.to_le_bytes()));
                    header.insert(
                        format!("decoder.generator.resblocks.{blk}.{which}.{l}.{suffix}"),
                        serde_json::json!({ "dtype": "F32", "shape": sh, "data_offsets": [at, payload.len()] }),
                    );
                }
            }
        }
    }
    let mut h = serde_json::to_vec(&header).expect("header");
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&payload);
    std::fs::write(&a[3], out).expect("write");
    eprintln!("wrote {}", a[3]);
}

fn zeros(p: &ParamRef) -> ParamRef {
    match p {
        ParamRef::W3(t) => ParamRef::W3(t.clone().inner().zeros_like()),
        ParamRef::W1(t) => ParamRef::W1(t.clone().inner().zeros_like()),
    }
}
