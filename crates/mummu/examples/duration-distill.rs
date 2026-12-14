//! Streaming student for Kokoro's duration LSTM (`--features distill`):
//! a causal gated `DeltaNet` with bounded lookahead
//! ([`mummu::nn::lookdelta::LookDelta`]) in place of `predictor.lstm`,
//! trained layer-wise and then end to end through the frozen duration head.
//!
//! ```text
//! duration-distill gen   PTH VOICES_DIR CORPUS.tsv DATA_DIR N [cpu|gpu]
//! duration-distill train PTH DATA_DIR OUT.safetensors LOOKAHEAD WARM E2E BATCH [cpu|gpu]
//! duration-distill judge PTH VOICE.f32 STUDENT.safetensors HELDOUT.tsv [cpu|gpu]
//! ```
//!
//! - `gen`: runs the teacher (PL-BERT → duration encoder → LSTM → head) on
//!   the first N phonemised sentences of CORPUS (`text<TAB>ids`), each with
//!   a random voice from VOICES_DIR (`*.f32`), and stores the LSTM's input
//!   rows (f16, `x.bin`), the teacher's continuous durations (`dur.bin`)
//!   and an index (`index.tsv`: row offset, rows).
//! - `train`: WARM steps of layer-wise MSE against the teacher LSTM's
//!   output, then E2E steps of L1 on log-durations through the frozen head
//!   ([`mummu::distill::frozen`]); the last 512 sentences are held out and
//!   reported (frame MAE, rounded-duration agreement, length error).
//! - `judge`: the speech judge on the hard set, auto's 4 calibration
//!   samples and HELDOUT (last 40 lines, newest first): Whisper WER / CER /
//!   NLL of the student against the teacher's clip; passes like auto's
//!   speech judge (mean normalised rise ≤ 1).

use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::AutodiffModule;
use burn::tensor::{Device, Tensor, TensorData, activation};
use mummu::distill::{LookStudent, SeqConfig, SeqStudent, frozen, train_seq};
use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, read_voice};

const PREFIX: &str = "predictor.lstm";

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

fn device(a: Option<&String>) -> Device {
    if a.map(String::as_str) == Some("gpu") { mummu::backend::gpu_device() } else { mummu::backend::cpu_device() }
}

fn ids_of(s: &str) -> Vec<u32> {
    s.split_whitespace().filter_map(|v| v.parse().ok()).collect()
}

fn up<const D: usize>(v: Vec<f32>, shape: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::<1>::from_data(TensorData::new(v, [shape.iter().product::<usize>()]), (dev, mummu::backend::float_dtype(dev))).reshape(shape)
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("readback")
}

fn generate(a: &[String]) {
    let dev = device(a.get(7));
    let model = Kokoro::load(Path::new(&a[2]), &dev).expect("load");
    let mut voices: Vec<PathBuf> =
        std::fs::read_dir(&a[3]).expect("voices").filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "f32")).collect();
    voices.sort();
    let voices: Vec<Vec<f32>> = voices.iter().map(|p| read_voice(p).expect("voice")).collect();
    let n: usize = a[6].parse().expect("N");
    let out = PathBuf::from(&a[5]);
    std::fs::create_dir_all(&out).expect("dir");
    let mut xf = std::io::BufWriter::new(std::fs::File::create(out.join("x.bin")).expect("x"));
    let mut df = std::io::BufWriter::new(std::fs::File::create(out.join("dur.bin")).expect("dur"));
    let mut ix = std::io::BufWriter::new(std::fs::File::create(out.join("index.tsv")).expect("index"));
    let text = std::fs::read_to_string(&a[4]).expect("corpus");
    let mut rng = Rng(0xD0_5EED);
    let (t0, mut rows) = (Instant::now(), 0usize);
    for (i, l) in text.lines().take(n).enumerate() {
        let ids = ids_of(l.split_once('\t').map_or(l, |x| x.1));
        let v = &voices[rng.below(voices.len())];
        let style = Kokoro::style_row(v, ids.len()).to_vec();
        let (x, dur) = model.duration_teacher(&ids, &style).expect("teacher");
        for v in &x {
            xf.write_all(&half::f16::from_f32(*v).to_le_bytes()).expect("write");
        }
        for v in &dur {
            df.write_all(&v.to_le_bytes()).expect("write");
        }
        writeln!(ix, "{rows}\t{}", dur.len()).expect("write");
        rows += dur.len();
        if (i + 1) % 2000 == 0 {
            eprintln!("gen {} sentences, {rows} rows ({:.0}s)", i + 1, t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("gen done: {rows} rows ({:.0}s)", t0.elapsed().as_secs_f64());
}

/// The generated set: index, durations in memory, rows read from disk.
struct Data {
    x: std::fs::File,
    width: usize,
    index: Vec<(usize, usize)>,
    dur: Vec<f32>,
}

impl Data {
    fn open(dir: &Path, width: usize) -> Self {
        let index = std::fs::read_to_string(dir.join("index.tsv"))
            .expect("index")
            .lines()
            .map(|l| {
                let (o, n) = l.split_once('\t').expect("index line");
                (o.parse().expect("offset"), n.parse().expect("rows"))
            })
            .collect();
        let dur = std::fs::read(dir.join("dur.bin")).expect("dur").chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Self { x: std::fs::File::open(dir.join("x.bin")).expect("x"), width, index, dur }
    }

    fn rows(&self, i: usize) -> Vec<f32> {
        let (o, n) = self.index[i];
        let mut b = vec![0u8; n * self.width * 2];
        self.x.read_exact_at(&mut b, (o * self.width * 2) as u64).expect("read x");
        b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
    }

    fn dur(&self, i: usize) -> &[f32] {
        let (o, n) = self.index[i];
        &self.dur[o..o + n]
    }
}

/// A padded batch: `x` `[B, T, w]`, lengths, teacher durations `[B, T]`
/// (padding 1) and the mask `[B, T]`.
struct Batch {
    x: Vec<f32>,
    t: usize,
    lens: Vec<usize>,
    dur: Vec<f32>,
    mask: Vec<f32>,
    rows: Vec<Vec<f32>>,
}

fn batch(d: &Data, items: &[usize]) -> Batch {
    let rows: Vec<Vec<f32>> = items.iter().map(|&i| d.rows(i)).collect();
    let lens: Vec<usize> = items.iter().map(|&i| d.index[i].1).collect();
    let t = *lens.iter().max().expect("batch");
    let w = d.width;
    let (mut x, mut dur, mut mask) = (vec![0.0f32; items.len() * t * w], vec![1.0f32; items.len() * t], vec![0.0f32; items.len() * t]);
    for (b, (&i, r)) in items.iter().zip(&rows).enumerate() {
        x[b * t * w..b * t * w + r.len()].copy_from_slice(r);
        dur[b * t..b * t + lens[b]].copy_from_slice(d.dur(i));
        mask[b * t..b * t + lens[b]].fill(1.0);
    }
    Batch { x, t, lens, dur, mask, rows }
}

#[allow(clippy::too_many_lines)]
fn train(a: &[String]) {
    let dev = device(a.get(9));
    let ad = dev.clone().autodiff();
    let model = Kokoro::load(Path::new(&a[2]), &dev).expect("load");
    let lstm = model.lstms().into_iter().find(|(n, _)| n == PREFIX).expect("predictor.lstm").1;
    let width = lstm.input_dim();
    let data = Data::open(Path::new(&a[3]), width);
    let la: usize = a[5].parse().expect("lookahead");
    let warm: usize = a[6].parse().expect("warm steps");
    let e2e: usize = a[7].parse().expect("e2e steps");
    let bs: usize = a[8].parse().expect("batch");
    let n = data.index.len();
    let held = 512.min(n / 10);
    let train_n = n - held;
    let test: Vec<usize> = (train_n..n).collect();
    eprintln!("{n} sentences ({} rows), {held} held out; lookahead {la}, batch {bs}", data.dur.len());
    // The frozen duration head, lifted onto the autodiff device.
    let head = model.duration_head();
    let w = frozen(head.weight.val(), &ad); // [2H, 50]
    let hb = head.bias.as_ref().map(|b| frozen(b.val(), &ad)); // [50]
    let wi = frozen(head.weight.val(), &dev);
    let hbi = head.bias.as_ref().map(|b| frozen(b.val(), &dev));
    let dur_of = |y: Tensor<3>, w: &Tensor<2>, hb: &Option<Tensor<1>>| -> Tensor<2> {
        let [b, t, h] = y.dims();
        let mut l = y.reshape([b * t, h]).matmul(w.clone());
        if let Some(hb) = hb {
            l = l + hb.clone().unsqueeze::<2>();
        }
        activation::sigmoid(l).sum_dim(1).reshape([b, t])
    };
    let mut rng = Rng(0x7EA_C4E5);
    // Up to `bs` sentences, fewer when long: padded rows × (lookahead + 1)
    // ≤ 312 · `bs` (each backward window holds a whole DeltaNet state).
    let draw = |rng: &mut Rng| -> Vec<usize> {
        let mut v: Vec<usize> = Vec::new();
        let mut longest = 0;
        while v.len() < bs {
            let i = rng.below(train_n);
            let l = longest.max(data.index[i].1);
            if !v.is_empty() && l * (v.len() + 1) * (la + 1) > 312 * bs {
                break;
            }
            longest = l;
            v.push(i);
        }
        v
    };
    let t_all = Instant::now();
    // Held-out report (inference device): frame MAE, log-L1, share of
    // rounded durations equal to the teacher's, total-length error.
    let eval = |s: &LookStudent, stage: &str, step: usize| {
        let inf = s.valid();
        let (mut mae, mut ll1, mut agree, mut cnt, mut len_err) = (0.0f64, 0.0f64, 0usize, 0usize, 0.0f64);
        for ch in test.chunks(8) {
            let b = batch(&data, ch);
            let y = inf.run_batch(up(b.x.clone(), [ch.len(), b.t, width], &dev), &b.lens);
            let got = host(dur_of(y, &wi, &hbi));
            for (k, &len) in b.lens.iter().enumerate() {
                let (mut ts, mut gs) = (0.0f64, 0.0f64);
                for r in 0..len {
                    let (g, t) = (got[k * b.t + r], b.dur[k * b.t + r]);
                    mae += f64::from((g - t).abs());
                    ll1 += f64::from((g.max(1e-3).ln() - t.max(1e-3).ln()).abs());
                    agree += usize::from(g.round_ties_even().max(1.0) == t.round_ties_even().max(1.0));
                    ts += f64::from(t.round_ties_even().max(1.0));
                    gs += f64::from(g.round_ties_even().max(1.0));
                    cnt += 1;
                }
                len_err += (gs - ts).abs() / ts.max(1.0);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let c = cnt as f64;
        eprintln!(
            "EVAL {stage} step {step}: frame MAE {:.4} log-L1 {:.4} rounded agree {:.4} length err {:.4} ({:.0}s)",
            mae / c,
            ll1 / c,
            agree as f64 / c,
            len_err / test.len() as f64,
            t_all.elapsed().as_secs_f64()
        );
    };
    let mut student = LookStudent::from_lstm(lstm, la, &ad);
    eval(&student.valid(), "init", 0);
    // 1. Layer-wise warm-up: MSE against the teacher LSTM's output.
    if warm > 0 {
        let cfg = SeqConfig { steps: warm, lr: 1e-3, warmup: warm / 20, clip: 1.0, eval_every: (warm / 8).max(1) };
        let mut logl = 0.0f64;
        student = train_seq(
            student,
            &cfg,
            |s, step| {
                let b = batch(&data, &draw(&mut rng));
                let hdim = 2 * lstm.hidden();
                let mut y = vec![0.0f32; b.lens.len() * b.t * hdim];
                for (k, r) in b.rows.iter().enumerate() {
                    let t = host(lstm.fwd_lstm(up(r.clone(), [b.lens[k], width], &dev)));
                    y[k * b.t * hdim..k * b.t * hdim + t.len()].copy_from_slice(&t);
                }
                let out = s.run_batch(up(b.x, [b.lens.len(), b.t, width], &ad), &b.lens);
                let m = up(b.mask, [b.lens.len(), b.t, 1], &ad);
                let rows: f32 = b.lens.iter().sum::<usize>() as f32;
                let l = (out - up(y, [b.lens.len(), b.t, hdim], &ad)).powf_scalar(2.0).mul(m).sum().div_scalar(rows * hdim as f32);
                if step % 50 == 0 {
                    logl = f64::from(host(l.clone().detach())[0]);
                    eprintln!("warm {step}: mse {logl:.4e} ({:.0}s)", t_all.elapsed().as_secs_f64());
                }
                l
            },
            |s, step| eval(&s.valid(), "warm", step),
        );
    }
    // 2. End to end through the frozen head: L1 on log-durations (plus a
    // small L1 in frames, which weights long phonemes).
    if e2e > 0 {
        let cfg = SeqConfig { steps: e2e, lr: 5e-4, warmup: e2e / 50, clip: 1.0, eval_every: (e2e / 16).max(1) };
        student = train_seq(
            student,
            &cfg,
            |s, step| {
                let b = batch(&data, &draw(&mut rng));
                let nb = b.lens.len();
                let out = s.run_batch(up(b.x, [nb, b.t, width], &ad), &b.lens);
                let g = dur_of(out, &w, &hb);
                let t = up(b.dur, [nb, b.t], &ad);
                let m = up(b.mask, [nb, b.t], &ad);
                let rows: f32 = b.lens.iter().sum::<usize>() as f32;
                let log = (g.clone().clamp_min(1e-3).log() - t.clone().clamp_min(1e-3).log()).abs();
                let lin = (g - t).abs().mul_scalar(0.05);
                let l = (log + lin).mul(m).sum().div_scalar(rows);
                if step % 50 == 0 {
                    eprintln!("e2e {step}: loss {:.4e} ({:.0}s)", host(l.clone().detach())[0], t_all.elapsed().as_secs_f64());
                }
                l
            },
            |s, step| eval(&s.valid(), "e2e", step),
        );
    }
    // Save, plus the per-layer speed on the longest held-out sentence.
    let inf = student.valid();
    let longest = *test.iter().max_by_key(|&&i| data.index[i].1).expect("test");
    let x = up(data.rows(longest), [data.index[longest].1, width], &dev);
    let time = |f: &dyn Fn() -> Tensor<2>| {
        let _ = f().into_data();
        let t = Instant::now();
        for _ in 0..10 {
            let _ = f().into_data();
        }
        t.elapsed().as_secs_f64() * 100.0
    };
    let tl = time(&|| lstm.fwd_lstm(x.clone()));
    let td = time(&|| inf.net.forward(x.clone(), &inf.cfg));
    eprintln!("T={}: LSTM {tl:.2} ms, LookDelta {td:.2} ms ({:.2}x)", data.index[longest].1, tl / td);
    write_safetensors(Path::new(&a[4]), &inf.net.tensors().into_iter().map(|(k, v, s)| (format!("{PREFIX}.{k}"), v, s)).collect::<Vec<_>>());
    eprintln!("wrote {} ({:.0}s)", a[4], t_all.elapsed().as_secs_f64());
}

fn write_safetensors(path: &Path, out: &[(String, Vec<f32>, Vec<usize>)]) {
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (n, v, s) in out {
        let a0 = payload.len();
        payload.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(n.clone(), serde_json::json!({ "dtype": "F32", "shape": s, "data_offsets": [a0, payload.len()] }));
    }
    let mut h = serde_json::to_vec(&header).expect("json");
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut f = (h.len() as u64).to_le_bytes().to_vec();
    f.extend(h);
    f.extend(payload);
    std::fs::write(path, f).expect("write");
}

#[allow(clippy::too_many_lines)]
fn judge(a: &[String]) {
    use mummu::eval;
    let dev = device(a.get(6));
    let model = Kokoro::load(Path::new(&a[2]), &dev).expect("load");
    let voice = read_voice(Path::new(&a[3])).expect("voice");
    let t = mummu::nn::bidelta::read_tensors(Path::new(&a[4])).expect("student");
    let lstm = model.lstms().into_iter().find(|(n, _)| n == PREFIX).expect("predictor.lstm").1;
    let set = |on: bool| mummu::nn::lookdelta::install(lstm, PREFIX, on.then_some(&t), &dev).expect("install");
    let w = eval::asr().expect("whisper");
    let mut items: Vec<(String, Vec<u32>)> = eval::speech_set().into_iter().map(|(t, i)| (t.to_string(), i)).collect();
    let n_hard = items.len();
    for l in include_str!("../src/models/kokoro-sample-ids.txt").lines().take(4) {
        items.push((String::new(), ids_of(l)));
    }
    let lines: Vec<String> = std::fs::read_to_string(&a[5]).expect("heldout").lines().map(String::from).collect();
    for l in lines.iter().rev().take(40) {
        let (t, i) = l.split_once('\t').expect("tsv");
        items.push((t.to_string(), ids_of(i)));
    }
    {
        let style = Kokoro::style_row(&voice, items[0].1.len()).to_vec();
        for on in [false, true, false, true] {
            set(on);
            model.synth(&items[0].1, &style, 1.0, None).expect("warm");
        }
    }
    let (mut tl, mut td) = (0.0f64, 0.0f64);
    let (mut sum_b, mut sum_s, mut sum_d, mut worst, mut fails) = ([0.0f64; 3], [0.0f64; 3], 0.0f64, 0.0f64, Vec::new());
    for (i, (text, ids)) in items.iter().enumerate() {
        let style = Kokoro::style_row(&voice, ids.len()).to_vec();
        set(false);
        let t0 = Instant::now();
        let base = model.synth(ids, &style, 1.0, None).expect("synth");
        tl += t0.elapsed().as_secs_f64();
        set(true);
        let t0 = Instant::now();
        let got = model.synth(ids, &style, 1.0, None).expect("synth");
        td += t0.elapsed().as_secs_f64();
        let (bd, gd) = (base.durations.clone(), got.durations.clone());
        let same = bd.iter().zip(&gd).filter(|(x, y)| x == y).count();
        let (base, got) = (base.pcm, got.pcm);
        let text = if text.is_empty() { eval::transcribe_windows(&w, &base, SAMPLE_RATE).expect("asr").replace('\n', " ") } else { text.clone() };
        let b = eval::speech_score(&w, &base, &base, SAMPLE_RATE, &text).expect("score");
        let s = eval::speech_score(&w, &got, &base, SAMPLE_RATE, &text).expect("score");
        let d = eval::speech_rise(&s, &b);
        worst = worst.max(d);
        sum_d += d;
        let kind = if i < n_hard { "hard" } else if i < n_hard + 4 { "sample" } else { "heldout" };
        if d > 1.0 {
            fails.push(format!("{kind}{i}"));
        }
        for (k, (x, y)) in [(b.wer, s.wer), (b.cer, s.cer), (b.nll, s.nll)].into_iter().enumerate() {
            sum_b[k] += x;
            sum_s[k] += y;
        }
        println!(
            "{kind}{i}\tWER {:.3}->{:.3}\tCER {:.3}->{:.3}\tNLL {:.3}->{:.3}\tdist {d:.2}\tdur same {same}/{} frames {}->{}\t{:?} | {:?}",
            b.wer,
            s.wer,
            b.cer,
            s.cer,
            b.nll,
            s.nll,
            bd.len(),
            bd.iter().sum::<u32>(),
            gd.iter().sum::<u32>(),
            b.heard,
            s.heard
        );
    }
    #[allow(clippy::cast_precision_loss)]
    let n = items.len() as f64;
    let (mb, ms) = (sum_b.map(|x| x / n), sum_s.map(|x| x / n));
    let mean = sum_d / n;
    println!(
        "MEAN WER {:.3}->{:.3} CER {:.3}->{:.3} NLL {:.3}->{:.3}; mean dist {mean:.3}; worst {worst:.2}; {}/{} items over the limit: {}",
        mb[0],
        ms[0],
        mb[1],
        ms[1],
        mb[2],
        ms[2],
        fails.len(),
        items.len(),
        fails.join(" ")
    );
    println!("VERDICT {} (auto's speech rule: mean normalised rise <= 1)", if mean <= 1.0 { "PASS" } else { "FAIL" });
    println!("synth time: LSTM {tl:.2}s, student {td:.2}s ({:.2}x)", tl / td);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    // SAFETY: single-threaded, before other threads read the env.
    unsafe { std::env::set_var("MUMMU_AUTO", "off") };
    match a.get(1).map(String::as_str) {
        Some("gen") if a.len() >= 7 => generate(&a),
        Some("train") if a.len() >= 9 => train(&a),
        Some("judge") if a.len() >= 6 => judge(&a),
        _ => panic!("usage: see the module docs"),
    }
}
