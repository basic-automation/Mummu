//! convert-kokoro-check <kokoro-v1_0.pth> <voice.f32> <golden dir> [cuda]: the
//! conversion's whole-Kokoro teacher (`mummu::convert::kokoro`) stage by stage
//! against the fp32 PyTorch reference's outputs (`tools/kokoro_reference.py`,
//! noise seed 42), the reference's durations fed to the alignment.
use std::path::Path;

use burn::tensor::Tensor;
use mummu::convert::kokoro::{Kokoro, SiteKind, round_durations, style_row};

const SEED: u64 = 42;

/// A zero probe on every site, for gradients.
#[derive(Default)]
struct Probe(Vec<Tensor<3>>);

impl mummu::convert::teacher::Watch for Probe {
    fn nudge(&mut self, _l: usize, fire: Tensor<3>) -> Tensor<3> {
        let z = Tensor::<3>::zeros(fire.dims(), &fire.device()).require_grad();
        self.0.push(z.clone());
        fire + z
    }
}

fn read(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("floats")
}

fn diff(what: &str, got: Vec<f32>, want: &[f32]) {
    if got.len() != want.len() {
        println!("  {what:<22} LENGTH {} vs {}", got.len(), want.len());
        return;
    }
    let (mut max, mut sum, mut sig, mut err, mut ref_max) = (0f32, 0f64, 0f64, 0f64, 0f32);
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        max = max.max(d);
        sum += f64::from(d);
        sig += f64::from(*b) * f64::from(*b);
        err += f64::from(d) * f64::from(d);
        ref_max = ref_max.max(b.abs());
    }
    let snr = 10.0 * (sig / err.max(1e-30)).log10();
    println!("  {what:<22} max|d| {max:.3e}  mean|d| {:.3e}  (ref max|x| {ref_max:.3e}, SNR {snr:.1} dB)", sum / got.len() as f64);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(4).is_some_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let t0 = std::time::Instant::now();
    let m = Kokoro::open(Path::new(&a[1]), &dev).unwrap();
    println!("opened in {:.1}s", t0.elapsed().as_secs_f64());
    let sites = m.sites();
    let count = |k: SiteKind| sites.iter().filter(|s| s.kind == k).count();
    println!("{} sites: {} ffn, {} conv, {} lstm; {} units in all", sites.len(), count(SiteKind::Ffn), count(SiteKind::Conv), count(SiteKind::Lstm), sites.iter().map(|s| s.units).sum::<usize>());
    if std::env::var_os("SITES").is_some() {
        for (l, s) in sites.iter().enumerate() {
            println!("  {l:>3} {:?} {:>5} {}", s.kind, s.units, s.name);
        }
    }
    let voice = read(Path::new(&a[2]));
    let golden = Path::new(&a[3]);
    let lines = std::fs::read_to_string(golden.join("ids.txt")).unwrap();
    let limit: usize = std::env::var("LIMIT").map_or(4, |v| v.parse().unwrap());
    let w = &mut ();
    if std::env::var_os("AD").is_some() {
        // Gradients from the samples and the durations back to every site, sentence 0.
        let ids: Vec<i32> = lines.lines().next().unwrap().split_whitespace().map(|t| t.parse().unwrap()).collect();
        let gdur: Vec<i32> = std::fs::read(golden.join("s0.dur.i32")).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let t = std::time::Instant::now();
        let ad = m.on_autodiff();
        let mut p = Probe::default();
        let s = ad.run(&ids, style_row(&voice, ids.len()), 1.0, Some(&gdur), SEED, &mut p);
        let loss = s.pcm.powi_scalar(2).sum() + s.durations.sum();
        let g = loss.backward();
        let norms: Vec<f32> = p.0.iter().map(|z| z.grad(&g).map_or(0.0, |x| host(x.powi_scalar(2).sum().sqrt())[0])).collect();
        let live = norms.iter().filter(|v| v.is_finite() && **v > 0.0).count();
        println!("autodiff: {live} of {} sites get a finite nonzero gradient ({:.1}s)", norms.len(), t.elapsed().as_secs_f64());
        for (l, v) in norms.iter().enumerate().filter(|(_, v)| !(v.is_finite() && **v > 0.0)) {
            println!("  no gradient at {l} {}: {v}", sites[l].name);
        }
    }
    for (i, line) in lines.lines().enumerate().take(limit) {
        let ids: Vec<i32> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
        let g = |k: &str| read(&golden.join(format!("s{i}.{k}.f32")));
        let gdur: Vec<i32> = std::fs::read(golden.join(format!("s{i}.dur.i32"))).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let row = style_row(&voice, ids.len());
        let t = std::time::Instant::now();
        let s = m.run(&ids, row, 1.0, Some(&gdur), SEED, w);
        let ours = round_durations(&s.durations);
        let off = ours.iter().zip(&gdur).filter(|(a, b)| a != b).count();
        println!("s{i}: {} tokens, {} frames, run {:.1}s; predicted durations differ at {off} of {} tokens", ids.len() + 2, gdur.iter().sum::<i32>(), t.elapsed().as_secs_f64(), gdur.len());
        diff("bert", host(s.bert), &g("bert"));
        diff("t_en", host(s.t_en), &g("t_en"));
        diff("dur_enc", host(s.dur_enc), &g("dur_enc"));
        diff("f0", host(s.f0), &g("f0"));
        diff("dec_encode", host(s.dec_encode), &g("dec_encode"));
        let pcm = host(s.pcm);
        diff("gen", pcm.clone(), &g("gen"));
        diff("pcm", pcm, &g("pcm"));
        // The vocoder alone on the reference's pitch (pitch error is amplified by the source's running phase).
        let gf0 = g("f0");
        let f0 = Tensor::<2>::from_data(burn::tensor::TensorData::new(gf0.clone(), [1, gf0.len()]), &dev);
        let full: Vec<i32> = std::iter::once(0).chain(ids.iter().copied()).chain([0]).collect();
        let voice_s = m.style(row, true);
        let asr = m.align(m.t_en(&full, w).swap_dims(1, 2), &gdur).swap_dims(1, 2);
        let (f0h, nh) = m.dec_inputs(&f0, &s.n, w);
        let enc = m.dec_encode(&asr, &f0h, &nh, &voice_s, w);
        let x = m.dec_blocks(enc, &asr, &f0h, &nh, &voice_s, w);
        let (mag, ph) = m.spectrum(x, &voice_s, &f0, SEED, w);
        diff("pcm (reference f0)", host(m.istft(mag.clone(), ph.clone())), &g("pcm"));
        // With the reference's vocoder intermediates (DEBUG=dir of `tools/kokoro_reference.py` outputs that hold them).
        if let Some(d) = std::env::var_os("DEBUG").map(std::path::PathBuf::from).filter(|d| d.join(format!("s{i}.har_src.f32")).exists()) {
            let r = |k: &str| read(&d.join(format!("s{i}.{k}.f32")));
            diff("excitation", host(m.excitation(&f0, SEED)), &r("har_src"));
            let src = m.source(&f0, SEED);
            let [_, c, fr] = src.dims();
            diff("source magnitude", host(src.clone().slice([0..1, 0..c / 2, 0..fr])), &r("mag"));
            let (got, want) = (host(src.slice([0..1, c / 2..c, 0..fr])), r("ph"));
            let flips = got.iter().zip(&want).filter(|(a, b)| (*a - *b).abs() > 1.0).count();
            println!("  source phase: {flips} of {} bins off by more than 1 rad", want.len());
            diff("spectrum magnitude", host(mag), &r("spec"));
            diff("spectrum phase", host(ph), &r("phase"));
            let up = |v: Vec<f32>| { let n = v.len() / 11; Tensor::<3>::from_data(burn::tensor::TensorData::new(v, [1, 11, n]), &dev) };
            diff("istft of ref spectrum", host(m.istft(up(r("spec")), up(r("phase")))), &g("pcm"));
        }
    }
}
