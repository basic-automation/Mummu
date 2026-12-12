//! LSTM → bidirectional gated `DeltaNet` by layer-wise distillation
//! (`--features distill`), Kokoro as the first case:
//!
//! `lstm-distill PTH VOICE.f32 OUT.safetensors [SENTENCES] [STEPS] [cpu|gpu]`
//!
//! 1. Records every LSTM's `(input, output)` ([`mummu::distill::record`]) on
//!    synthetic phoneme sentences (a bigram walk over the calibration
//!    sample's ids, like `vocoder-distill`).
//! 2. Initialises a [`mummu::nn::bidelta::BiDelta`] per LSTM from its
//!    weights and fits it ([`mummu::distill::fit_layer`]); reports relative
//!    MSE before/after and per-layer speed (LSTM vs `DeltaNet`).
//! 3. Writes all students to OUT (`{lstm name}.{fwd|rev}.{tensor}`).
//!
//! Judging (speech, hard eval set) is `lstm-judge`.

use std::path::Path;
use std::time::Instant;

use burn::module::AutodiffModule;
use burn::tensor::{Tensor, TensorData};
use mummu::distill::{FitConfig, LstmStudent, Student, fit_layer, record_many};
use mummu::models::kokoro::{Kokoro, read_voice};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

fn sentences(n: usize, rng: &mut Rng) -> Vec<Vec<u32>> {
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
            let len = 10 + rng.below(110);
            let mut s = vec![starts[rng.below(starts.len())]];
            while s.len() < len {
                let last = *s.last().expect("nonempty");
                match next.get(&last) {
                    Some(v) if last != 4 => s.push(v[rng.below(v.len())]),
                    _ => s.push(starts[rng.below(starts.len())]),
                }
            }
            s.push(4);
            s
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 4, "usage: lstm-distill PTH VOICE.f32 OUT.safetensors [SENTENCES] [STEPS] [cpu|gpu]");
    let n_sent: usize = a.get(4).map_or(160, |s| s.parse().expect("sentences"));
    let steps: usize = a.get(5).map_or(1500, |s| s.parse().expect("steps"));
    // SAFETY: single-threaded, before other threads read the env.
    unsafe { std::env::set_var("MUMMU_AUTO", "off") };
    let dev = if a.get(6).map(String::as_str) == Some("gpu") { mummu::backend::gpu_device() } else { mummu::backend::cpu_device() };
    let ad = dev.clone().autodiff();
    let model = Kokoro::load(Path::new(&a[1]), &dev).expect("load");
    let voice = read_voice(Path::new(&a[2])).expect("voice");
    let mut rng = Rng(0x5EED);
    // `MUMMU_DISTILL_TEXT=file.tsv` (`text<TAB>ids`, real phonemised
    // sentences): the first SENTENCES lines; otherwise synthetic ones.
    let sents = match std::env::var("MUMMU_DISTILL_TEXT") {
        Ok(p) => std::fs::read_to_string(p)
            .expect("text")
            .lines()
            .filter_map(|l| l.split_once('\t'))
            .map(|(_, i)| i.split_whitespace().filter_map(|v| v.parse().ok()).collect::<Vec<u32>>())
            .take(n_sent)
            .collect(),
        Err(_) => sentences(n_sent, &mut rng),
    };
    let mut out: Vec<(String, Vec<f32>, Vec<usize>)> = Vec::new();
    let lstms = model.lstms();
    let t0 = Instant::now();
    let ids: Vec<usize> = lstms.iter().map(|(_, l)| mummu::nn::tap::id(*l)).collect();
    let mut all = record_many(&ids, || {
        for ids in &sents {
            let style = Kokoro::style_row(&voice, ids.len()).to_vec();
            model.synth(ids, &style, 1.0, None).expect("synth");
        }
    });
    eprintln!("recorded {} sentences ({:.0}s)", sents.len(), t0.elapsed().as_secs_f64());
    for ((name, lstm), pairs) in lstms.into_iter().zip(all.drain(..)) {
        let student = LstmStudent::from_lstm(lstm, &ad);
        let cfg = FitConfig { steps, ..FitConfig::default() };
        let (student, fit) = fit_layer(student, &pairs, &ad, &cfg, None);
        eprintln!("{name}: relative MSE {:.4} (LSTM-initialised) -> {:.4}", fit.before, fit.after);
        // Per-layer speed on the longest recorded input.
        let inf = student.valid();
        let p = pairs.iter().max_by_key(|p| p.x_shape[0]).expect("pairs");
        let x = Tensor::<1>::from_data(TensorData::new(p.x.clone(), [p.x.len()]), (&dev, mummu::backend::float_dtype(&dev))).reshape(p.x_shape);
        let time = |f: &dyn Fn() -> Tensor<2>| {
            let _ = f().into_data();
            let t = Instant::now();
            for _ in 0..10 {
                let _ = f().into_data();
            }
            t.elapsed().as_secs_f64() * 100.0
        };
        let tl = time(&|| lstm.fwd_lstm(x.clone()));
        let td = time(&|| inf.run(x.clone()));
        eprintln!("{name}: T={} LSTM {tl:.2} ms, DeltaNet {td:.2} ms ({:.2}x)", p.x_shape[0], tl / td);
        for (n, v, s) in inf.net.tensors() {
            out.push((format!("{name}.{n}"), v, s));
        }
    }
    // Safetensors.
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (n, v, s) in &out {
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
    std::fs::write(&a[3], f).expect("write");
    eprintln!("wrote {}", a[3]);
}
