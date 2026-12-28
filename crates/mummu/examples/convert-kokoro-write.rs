//! convert-kokoro-write <group.bin> <out dir> [cpu|cuda]: Kokoro with the
//! groups of `convert-kokoro-split`, every expert on, written in voice
//! layout v1 (`mummu::convert::kokoro::write`), then read back as a whole
//! model and checked against the original: the weights rebuilt exactly
//! (in the file's unit order), and stage by stage on the golden sentences
//! (the reference's durations fed to the alignment), samples against the
//! golden ones for both.
//! Env: `KOKORO_PTH`, `KOKORO_VOICE`, `KOKORO_GOLDEN`, `LIMIT` (sentences, 4), `SHEXP`.
use std::path::{Path, PathBuf};

use burn::tensor::Tensor;
use mummu::convert::kokoro::{Kokoro, checkpoint_dict, checkpoint_order_from_file, dense_from_file, permuted_dict, read_groups, style_row, unit_order, write_with};

const K: &str = "/home/physics515/Projects/mummu-scratch-keep";
const SEED: u64 = 42;

fn env(k: &str, d: &str) -> PathBuf {
    std::env::var_os(k).map_or_else(|| PathBuf::from(d), PathBuf::from)
}

fn read(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("floats")
}

/// max |d|, mean |d| and SNR of `got` against `want`.
fn diff(got: &[f32], want: &[f32]) -> (f32, f64, f64) {
    assert_eq!(got.len(), want.len(), "lengths");
    let (mut max, mut sum, mut sig, mut err) = (0f32, 0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        max = max.max(d);
        sum += f64::from(d);
        sig += f64::from(*b) * f64::from(*b);
        err += f64::from(d) * f64::from(d);
    }
    (max, sum / got.len().max(1) as f64, 10.0 * (sig / err.max(1e-30)).log10())
}

fn show(what: &str, got: &[f32], want: &[f32]) {
    let (max, mean, snr) = diff(got, want);
    println!("  {what:<26} max|d| {max:.3e}  mean|d| {mean:.3e}  SNR {snr:.1} dB");
}

/// `[1, T, C]` (or `[1, C, T]` with `channels_first`) with channel block
/// `off..off + perm.len()` put back in the original order.
fn unpermute(v: &[f32], dims: [usize; 3], channels_first: bool, blocks: &[(usize, Vec<usize>)]) -> Vec<f32> {
    let mut out = v.to_vec();
    let (t, c) = if channels_first { (dims[2], dims[1]) } else { (dims[1], dims[2]) };
    let at = |ti: usize, ci: usize| if channels_first { ci * t + ti } else { ti * c + ci };
    for (off, perm) in blocks {
        for ti in 0..t {
            for (i, &p) in perm.iter().enumerate() {
                out[at(ti, off + p)] = v[at(ti, off + i)];
            }
        }
    }
    out
}

/// Samples from the decoder alone on a given pitch `f0` (`[1, 2F]`): the
/// source's running phase amplifies pitch differences of f32 rounding
/// (about 1e-3 Hz) to tens of dB, so the vocoders are compared on one pitch.
fn vocode(m: &Kokoro, ids: &[i32], row: &[f32], dur: &[i32], f0: &[f32], n: &[f32]) -> Vec<f32> {
    let dev = &m.device;
    let w = &mut ();
    let t = |v: &[f32]| Tensor::<2>::from_data(burn::tensor::TensorData::new(v.to_vec(), [1, v.len()]), dev);
    let full: Vec<i32> = std::iter::once(0).chain(ids.iter().copied()).chain([0]).collect();
    let voice = m.style(row, true);
    let asr = m.align(m.t_en(&full, w).swap_dims(1, 2), dur).swap_dims(1, 2);
    let (f0h, nh) = m.dec_inputs(&t(f0), &t(n), w);
    let enc = m.dec_encode(&asr, &f0h, &nh, &voice, w);
    let x = m.dec_blocks(enc, &asr, &f0h, &nh, &voice, w);
    host(m.generator(x, &voice, &t(f0), SEED, w))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (group, out) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]));
    let dev = if a.get(3).is_some_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let pth = env("KOKORO_PTH", &format!("{K}/ref/hf/kokoro-v1_0.pth"));
    let voice = read(&env("KOKORO_VOICE", &format!("{K}/ref/hf/voices/af_heart.f32")));
    let golden = env("KOKORO_GOLDEN", &format!("{K}/golden"));

    let t0 = std::time::Instant::now();
    // SHEXP=0: always-on units as expert 0 (for a loader without shared experts at the sites).
    write_with(&pth, &group, &out, std::env::var("SHEXP").map_or(true, |v| v != "0")).unwrap();
    let size = std::fs::metadata(out.join("model.gguf")).unwrap().len();
    println!("wrote {} ({:.1} MB) in {:.1}s", out.join("model.gguf").display(), size as f64 / 1e6, t0.elapsed().as_secs_f64());

    // The weights back from the file against the original in the file's order.
    let dense = dense_from_file(&out).unwrap();
    let want = permuted_dict(&pth, &group).unwrap();
    let (mut worst, mut values, mut missing) = (0f32, 0usize, Vec::new());
    for (n, (s, v)) in &want {
        let Some((s2, v2)) = dense.get(n) else {
            missing.push(n.clone());
            continue;
        };
        assert_eq!(s, s2, "{n}: shape");
        worst = v.iter().zip(v2).fold(worst, |w, (x, y)| w.max((x - y).abs()));
        values += v.len();
    }
    println!("weights rebuilt from the file: {} tensors, {values} values, max |d| {worst:.3e}; {} missing {:?}", want.len(), missing.len(), &missing[..missing.len().min(5)]);

    // And put back in the checkpoint's order: the checkpoint, bit for bit.
    let back = checkpoint_order_from_file(&out, &group).unwrap();
    let ck = checkpoint_dict(&pth).unwrap();
    let (mut same, mut differ, mut absent) = (0usize, Vec::new(), Vec::new());
    for (n, (s, v)) in &ck {
        match back.get(n) {
            Some((s2, v2)) if s == s2 && v.iter().zip(v2).all(|(a, b)| a.to_bits() == b.to_bits()) => same += 1,
            Some(_) => differ.push(n.clone()),
            None => absent.push(n.clone()),
        }
    }
    println!("in the checkpoint's order: {same} of {} tensors bit for bit; differ {differ:?}; not in the file {absent:?}", ck.len());
    if std::env::var_os("ONLY_WEIGHTS").is_some() {
        return;
    }
    let m0 = Kokoro::open(&pth, &dev).unwrap();
    let m1 = Kokoro::from_dict(dense, &dev).unwrap();
    // The channel orders of the stages that come out of a reordered LSTM.
    let (experts, rows) = read_groups(&group).unwrap();
    let order = |site: &str| unit_order(&rows[site], experts).0;
    let te = [(0, order("text_encoder.lstm.forward")), (256, order("text_encoder.lstm.reverse"))];
    let de = [(0, order("predictor.text_encoder.lstms.4.forward")), (256, order("predictor.text_encoder.lstms.4.reverse"))];

    let lines = std::fs::read_to_string(golden.join("ids.txt")).unwrap();
    let limit: usize = std::env::var("LIMIT").map_or(4, |v| v.parse().unwrap());
    let w = &mut ();
    for (i, line) in lines.lines().enumerate().take(limit) {
        let ids: Vec<i32> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
        let gdur: Vec<i32> = std::fs::read(golden.join(format!("s{i}.dur.i32"))).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let row = style_row(&voice, ids.len());
        let s0 = m0.run(&ids, row, 1.0, Some(&gdur), SEED, w);
        let s1 = m1.run(&ids, row, 1.0, Some(&gdur), SEED, w);
        println!("s{i}: {} tokens, {} frames; file's model against the original:", ids.len() + 2, gdur.iter().sum::<i32>());
        show("bert", &host(s1.bert), &host(s0.bert));
        let td = s1.t_en.dims();
        show("t_en", &unpermute(&host(s1.t_en), td, true, &te), &host(s0.t_en));
        let dd = s1.dur_enc.dims();
        show("dur_enc", &unpermute(&host(s1.dur_enc), dd, false, &de), &host(s0.dur_enc));
        show("durations (unrounded)", &host(s1.durations), &host(s0.durations));
        show("f0", &host(s1.f0), &host(s0.f0.clone()));
        show("n", &host(s1.n), &host(s0.n.clone()));
        show("dec_encode", &host(s1.dec_encode), &host(s0.dec_encode));
        let (p0, p1) = (host(s0.pcm), host(s1.pcm));
        show("pcm", &p1, &p0);
        let gp = read(&golden.join(format!("s{i}.pcm.f32")));
        let (_, _, snr0) = diff(&p0, &gp);
        let (_, _, snr1) = diff(&p1, &gp);
        println!("  pcm against golden: original {snr0:.2} dB, file {snr1:.2} dB (difference {:.2} dB)", snr1 - snr0);
        // Both vocoders on the original's pitch and energy.
        let (f0, n) = (host(s0.f0), host(s0.n));
        let (v0, v1) = (vocode(&m0, &ids, row, &gdur, &f0, &n), vocode(&m1, &ids, row, &gdur, &f0, &n));
        show("pcm, one pitch", &v1, &v0);
        let (_, _, snr0) = diff(&v0, &gp);
        let (_, _, snr1) = diff(&v1, &gp);
        println!("  pcm on one pitch against golden: original {snr0:.2} dB, file {snr1:.2} dB (difference {:.2} dB)", snr1 - snr0);
    }
}
