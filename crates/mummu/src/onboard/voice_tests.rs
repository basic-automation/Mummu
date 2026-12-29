//! A voice model's file of experts, written here to the layout
//! ([`super::voice`]): what it reads back, and (with the official Kokoro
//! checkpoint at hand) that a file of it with every expert on speaks as the
//! reference does.

use std::path::{Path, PathBuf};

use super::voice::{self, Kind, Rate};
use crate::gguf::tests::TestGguf;
use crate::gguf::GgufFile;

/// A file being written: tensors in the checkpoint's order of axes.
pub struct Writer {
    header: Option<TestGguf>,
    payload: Vec<u8>,
}

impl Writer {
    pub fn new(arch: &str) -> Self {
        Self { header: Some(TestGguf::new().kv_str("general.architecture", arch)), payload: Vec::new() }
    }

    fn with(&mut self, f: impl FnOnce(TestGguf) -> TestGguf) {
        self.header = Some(f(self.header.take().expect("a header")));
    }

    pub fn tensor(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{name}");
        let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        let at = self.payload.len() as u64;
        self.payload.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.payload.resize(self.payload.len().div_ceil(32) * 32, 0);
        self.with(|h| h.tensor(name, &dims, 0, at));
    }

    pub fn widths(&mut self, key: &str, w: &[usize]) {
        let w: Vec<i32> = w.iter().map(|&x| i32::try_from(x).unwrap()).collect();
        self.with(|h| h.kv_i32_array(key, &w));
    }

    pub fn u32(&mut self, key: &str, v: usize) {
        self.with(|h| h.kv_u32(key, u32::try_from(v).unwrap()));
    }

    pub fn str(&mut self, key: &str, v: &str) {
        self.with(|h| h.kv_str(key, v));
    }

    pub fn write(mut self, path: &Path) {
        let bytes = self.header.take().expect("a header").build_with_payload(&self.payload);
        std::fs::write(path, bytes).unwrap();
    }
}

/// `n` units cut into at most `e` experts of different widths.
pub fn cut(n: usize, e: usize) -> Vec<usize> {
    let e = e.clamp(1, n);
    let mut w: Vec<usize> = (0..e).map(|i| if i % 2 == 0 { 3 } else { 1 }).collect();
    let total: usize = w.iter().sum();
    let mut w: Vec<usize> = w.iter_mut().map(|x| (*x * n / total).max(1)).collect();
    let over = w.iter().sum::<usize>() as isize - n as isize;
    let last = w.len() - 1;
    w[last] = usize::try_from(w[last] as isize - over).unwrap();
    assert!(w.iter().all(|&x| x > 0) && w.iter().sum::<usize>() == n, "{w:?} of {n}");
    w
}

/// Rows a router of `e` experts over `inputs` might have: small, and each
/// its own.
pub fn router(e: usize, inputs: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..e * inputs)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.02
        })
        .collect()
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mummu-voice-{}-{name}.gguf", std::process::id()))
}

fn put_site(w: &mut Writer, p: &str, widths: &[usize], inputs: usize, rate: &str) {
    w.tensor(&format!("{p}.ffn_gate_inp.weight"), &[widths.len(), inputs], &router(widths.len(), inputs, p.len() as u64));
    w.widths(&format!("{p}.expert_feed_forward_lengths"), widths);
    w.str(&format!("{p}.rate"), rate);
}

/// The expert tensors of a conv pair and of an LSTM's direction come back
/// under the checkpoint's names, value for value; what a site says is
/// held to its tensors.
#[test]
fn a_voice_file_reads_back_under_the_checkpoints_names() {
    let seq = |n: usize, k: f32| (0..n).map(|i| k + i as f32).collect::<Vec<f32>>();
    let (n, inp, out, k, style, h) = (6, 4, 5, 3, 2, 3);
    let mut w = Writer::new("kokoro");
    let p = "decoder.generator.resblocks.0.convs1.1";
    put_site(&mut w, p, &[2, 1, 3], inp, "sample");
    w.u32(&format!("{p}.expert_used_count"), 2);
    w.tensor(&format!("{p}.ffn_up_exps.weight"), &[n, inp, k], &seq(n * inp * k, 0.0));
    w.tensor(&format!("{p}.ffn_up_exps.bias"), &[n], &seq(n, 100.0));
    w.tensor(&format!("{p}.ffn_down_exps.weight"), &[out, n, k], &seq(out * n * k, 200.0));
    w.tensor(&format!("{p}.ffn_down.bias"), &[out], &seq(out, 400.0));
    w.tensor(&format!("{p}.snake_exps.alpha"), &[n], &seq(n, 500.0));
    w.tensor(&format!("{p}.ada_exps.weight"), &[2, n, style], &seq(2 * n * style, 600.0));
    w.tensor(&format!("{p}.ada_exps.bias"), &[2, n], &seq(2 * n, 700.0));
    let q = "predictor.shared.reverse";
    put_site(&mut w, q, &[1, 2], inp, "frame");
    w.tensor(&format!("{q}.lstm_ih_exps.weight"), &[4, h, inp], &seq(4 * h * inp, 0.5));
    w.tensor(&format!("{q}.lstm_hh_exps.weight"), &[4, h, h], &seq(4 * h * h, 50.5));
    w.tensor(&format!("{q}.lstm_exps.bias"), &[4, h], &seq(4 * h, 90.5));
    w.tensor("decoder.generator.conv_post.weight", &[2, 3, 1], &seq(6, -1.0));
    let path = temp("reads-back");
    w.write(&path);
    let f = std::sync::Arc::new(GgufFile::open(&path).unwrap());
    let sites = voice::sites(&f).unwrap();
    assert_eq!(sites.len(), 2);
    let s = &sites[p];
    assert_eq!((s.widths.clone(), s.used, s.rate, s.router.inputs), (vec![2, 1, 3], 2, Rate::Sample, inp));
    assert!(matches!(&s.kind, Kind::Pair(pair) if pair.second.ends_with("convs2.1") && pair.norm.ends_with("adain2.1.fc") && pair.snake.as_deref() == Some("decoder.generator.resblocks.0.alpha2.1")));
    assert_eq!(s.ranges(), vec![0..2, 2..3, 3..6]);
    assert!(!s.all_on());
    assert_eq!((sites[q].kind.clone(), sites[q].used, sites[q].rate), (Kind::Lstm { lstm: "predictor.shared".into(), reverse: true }, 2, Rate::Frame));
    let d = voice::state_dict(&f, &sites).unwrap();
    let get = |name: &str| {
        let e = d.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no {name}"));
        (e.shape.clone(), e.values().unwrap())
    };
    let r = "decoder.generator.resblocks.0";
    assert_eq!(get(&format!("{r}.convs1.1.weight")), (vec![n, inp, k], seq(n * inp * k, 0.0)));
    assert_eq!(get(&format!("{r}.convs1.1.bias")), (vec![n], seq(n, 100.0)));
    assert_eq!(get(&format!("{r}.convs2.1.weight")), (vec![out, n, k], seq(out * n * k, 200.0)));
    assert_eq!(get(&format!("{r}.convs2.1.bias")), (vec![out], seq(out, 400.0)));
    assert_eq!(get(&format!("{r}.alpha2.1")), (vec![1, n, 1], seq(n, 500.0)));
    assert_eq!(get(&format!("{r}.adain2.1.fc.weight")), (vec![2 * n, style], seq(2 * n * style, 600.0)));
    assert_eq!(get(&format!("{r}.adain2.1.fc.bias")), (vec![2 * n], seq(2 * n, 700.0)));
    assert_eq!(get("predictor.shared.weight_ih_l0_reverse"), (vec![4 * h, inp], seq(4 * h * inp, 0.5)));
    assert_eq!(get("predictor.shared.weight_hh_l0_reverse"), (vec![4 * h, h], seq(4 * h * h, 50.5)));
    assert_eq!(get("predictor.shared.bias_ih_l0_reverse"), (vec![4 * h], seq(4 * h, 90.5)));
    assert_eq!(get("predictor.shared.bias_hh_l0_reverse"), (vec![4 * h], vec![0.0; 4 * h]));
    assert_eq!(get("decoder.generator.conv_post.weight"), (vec![2, 3, 1], seq(6, -1.0)));
    assert_eq!(d.tensors.len(), 12, "nothing else: the routers are the sites'");
    std::fs::remove_file(&path).ok();

    // What a site says, held to its tensors.
    let refused = |edit: &dyn Fn(&mut Writer)| {
        let mut w = Writer::new("kokoro");
        edit(&mut w);
        let path = temp("refused");
        w.write(&path);
        let f = std::sync::Arc::new(GgufFile::open(&path).unwrap());
        let e = voice::sites(&f).and_then(|s| voice::state_dict(&f, &s).map(drop)).err().expect("refused");
        std::fs::remove_file(&path).ok();
        e
    };
    let conv = |w: &mut Writer, widths: &[usize]| {
        put_site(w, "text_encoder.cnn.0.0", widths, inp, "token");
        w.tensor("text_encoder.cnn.0.0.ffn_up_exps.weight", &[n, inp, k], &seq(n * inp * k, 0.0));
    };
    let e = refused(&|w| conv(w, &[2, 2]));
    assert!(e.contains("add up to 4") && e.contains("6 units"), "{e}");
    let e = refused(&|w| {
        conv(w, &[3, 3]);
        w.u32("text_encoder.cnn.0.0.expert_used_count", 3);
    });
    assert!(e.contains("expert_used_count"), "{e}");
    let e = refused(&|w| {
        w.tensor("x.ffn_gate_inp.weight", &[2, inp], &router(2, inp, 1));
    });
    assert!(e.contains("no experts"), "{e}");
    let e = refused(&|w| {
        conv(w, &[3, 3]);
        w.tensor("decoder.encode.conv1.ffn_down_exps.weight", &[out, n, k], &seq(out * n * k, 0.0));
    });
    assert!(e.contains("belongs to no site"), "{e}");
    let e = refused(&|w| {
        put_site(w, "decoder.F0_conv", &[3, 3], inp, "frame");
        w.tensor("decoder.F0_conv.ffn_up_exps.weight", &[n, inp, k], &seq(n * inp * k, 0.0));
        w.tensor("decoder.F0_conv.ffn_down_exps.weight", &[out, n, k], &seq(out * n * k, 0.0));
    });
    assert!(e.contains("begins no conv pair"), "{e}");
    let e = refused(&|w| {
        put_site(w, "text_encoder.cnn.0.0", &[3, 3], inp, "minute");
        w.tensor("text_encoder.cnn.0.0.ffn_up_exps.weight", &[n, inp, k], &seq(n * inp * k, 0.0));
    });
    assert!(e.contains("token, frame or sample"), "{e}");
}

/// The official checkpoint written as a file of experts with every expert
/// on (the text encoder's feed-forward part, every conv pair, the text
/// encoder's convs and every LSTM direction cut into at most `experts`,
/// the feed-forward part into `ffn`, of different widths, routers of small
/// rows), as the converter writes one.
pub fn write_all_on(pth: &Path, to: &Path, experts: usize, ffn: usize) -> Result<(), String> {
    let mut dict = crate::pytorch::StateDict::open(pth)?;
    dict.tensors.iter_mut().for_each(|t| t.name = t.name.replacen(".module.", ".", 1));
    let has = |n: &str| dict.tensors.iter().any(|t| t.name == n);
    let get = |n: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let e = dict.tensors.iter().find(|t| t.name == n).ok_or_else(|| format!("no {n}"))?;
        Ok((e.shape.clone(), e.values()?))
    };
    // A conv's weight with its weight norm resolved.
    let conv = |of: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        if has(&format!("{of}.weight")) {
            return get(&format!("{of}.weight"));
        }
        let (_, g) = get(&format!("{of}.weight_g"))?;
        let (s, mut v) = get(&format!("{of}.weight_v"))?;
        crate::nn::conv::fold_weight_norm(&g, &mut v);
        Ok((s, v))
    };
    let mut w = Writer::new("kokoro");
    let mut done = std::collections::HashSet::new();
    let mut take = |n: String| {
        done.insert(n.clone());
        n
    };

    // The text encoder, in a text model's names, its feed-forward part in
    // experts without a gate.
    let meta = vec![("general.architecture".to_string(), crate::gguf::GgufValue::Str("albert".into()))];
    let text = super::hf::part(pth, &dict, meta, "bert.")?;
    for t in &text.tensors {
        let v = text.read_tensor_f32(&t.name).map_err(|e| e.to_string())?;
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        let name = match t.name.as_str() {
            "blk.0.ffn_up.weight" => "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_up.bias" => "blk.0.ffn_up_exps.bias",
            "blk.0.ffn_down.weight" => "blk.0.ffn_down_exps.weight",
            n => n,
        };
        w.tensor(&format!("bert.{name}"), &shape, &v);
        if name == "blk.0.ffn_up_exps.weight" {
            let [n, inputs] = shape[..] else { return Err(format!("ffn_up is {shape:?}")) };
            let widths = cut(n, ffn);
            w.tensor("bert.blk.0.ffn_gate_inp.weight", &[widths.len(), inputs], &router(widths.len(), inputs, 7));
            w.widths("kokoro.bert.expert_feed_forward_lengths", &widths);
            w.u32("kokoro.bert.expert_count", widths.len());
            w.u32("kokoro.bert.expert_used_count", widths.len());
        }
    }
    for t in dict.tensors.iter().filter(|t| t.name.starts_with("bert.")) {
        take(t.name.clone());
    }

    let names: Vec<String> = dict.tensors.iter().map(|t| t.name.clone()).collect();
    let stem = |n: &str| n.strip_suffix(".weight_v").or_else(|| n.strip_suffix(".weight")).map(str::to_string);
    let site = |w: &mut Writer, p: &str, n: usize, inputs: usize, rate: &str| {
        let widths = cut(n, experts);
        put_site(w, p, &widths, inputs, rate);
        w.u32(&format!("{p}.expert_used_count"), widths.len());
    };
    let rate = |p: &str| if p.starts_with("decoder.generator") { "sample" } else if p.starts_with("predictor.text_encoder") || p.starts_with("predictor.lstm") || p.starts_with("text_encoder") { "token" } else { "frame" };
    let wn = |n: &str| [format!("{n}.weight"), format!("{n}.weight_g"), format!("{n}.weight_v")];
    for first in names.iter().filter_map(|n| stem(n)).collect::<std::collections::BTreeSet<_>>() {
        let pair = if let Some(b) = first.strip_suffix(".conv1") {
            Some((format!("{b}.conv2"), format!("{b}.norm2.fc"), None))
        } else if let Some((s, j)) = first.rsplit_once(".convs1.") {
            Some((format!("{s}.convs2.{j}"), format!("{s}.adain2.{j}.fc"), Some(format!("{s}.alpha2.{j}"))))
        } else {
            None
        };
        let lone = first.starts_with("text_encoder.cnn.") && first.ends_with(".0") || first == "decoder.asr_res.0";
        if pair.is_none() && !lone {
            continue;
        }
        let (s, v) = conv(&first)?;
        let [n, inputs, _] = s[..] else { return Err(format!("{first} is {s:?}")) };
        site(&mut w, &first, n, inputs, rate(&first));
        w.tensor(&format!("{first}.ffn_up_exps.weight"), &s, &v);
        let (bs, b) = get(&format!("{first}.bias"))?;
        w.tensor(&format!("{first}.ffn_up_exps.bias"), &bs, &b);
        for x in wn(&first) {
            take(x);
        }
        take(format!("{first}.bias"));
        if let Some((second, norm, snake)) = pair {
            let (s2, v2) = conv(&second)?;
            w.tensor(&format!("{first}.ffn_down_exps.weight"), &s2, &v2);
            let (bs, b) = get(&format!("{second}.bias"))?;
            w.tensor(&format!("{first}.ffn_down.bias"), &bs, &b);
            let (_, a) = get(&format!("{norm}.weight"))?;
            w.tensor(&format!("{first}.ada_exps.weight"), &[2, n, a.len() / (2 * n)], &a);
            let (_, ab) = get(&format!("{norm}.bias"))?;
            w.tensor(&format!("{first}.ada_exps.bias"), &[2, n], &ab);
            if let Some(sn) = snake {
                let (_, al) = get(&sn)?;
                w.tensor(&format!("{first}.snake_exps.alpha"), &[n], &al);
                take(sn);
            }
            for x in wn(&second) {
                take(x);
            }
            take(format!("{second}.bias"));
            take(format!("{norm}.weight"));
            take(format!("{norm}.bias"));
        }
    }
    for lstm in names.iter().filter_map(|n| n.strip_suffix(".weight_ih_l0")).map(str::to_string).collect::<Vec<_>>() {
        for (dir, sfx) in [("forward", ""), ("reverse", "_reverse")] {
            let p = format!("{lstm}.{dir}");
            let (si, ih) = get(&format!("{lstm}.weight_ih_l0{sfx}"))?;
            let (_, hh) = get(&format!("{lstm}.weight_hh_l0{sfx}"))?;
            let (_, b1) = get(&format!("{lstm}.bias_ih_l0{sfx}"))?;
            let (_, b2) = get(&format!("{lstm}.bias_hh_l0{sfx}"))?;
            let (n, inputs) = (si[0] / 4, si[1]);
            site(&mut w, &p, n, inputs, rate(&lstm));
            w.tensor(&format!("{p}.lstm_ih_exps.weight"), &[4, n, inputs], &ih);
            w.tensor(&format!("{p}.lstm_hh_exps.weight"), &[4, n, n], &hh);
            w.tensor(&format!("{p}.lstm_exps.bias"), &[4, n], &b1.iter().zip(&b2).map(|(a, b)| a + b).collect::<Vec<_>>());
            for x in ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"] {
                take(format!("{lstm}.{x}{sfx}"));
            }
        }
    }
    // The rest, as it is (weight norms resolved).
    for n in &names {
        if done.contains(n) {
            continue;
        }
        if let Some(of) = n.strip_suffix(".weight_v") {
            let (s, v) = conv(of)?;
            w.tensor(&format!("{of}.weight"), &s, &v);
            done.insert(format!("{of}.weight_g"));
        } else if !n.ends_with(".weight_g") {
            let (s, v) = get(n)?;
            w.tensor(n, &s, &v);
        }
    }
    w.write(to);
    Ok(())
}

/// The official checkpoint, written as a file of experts with every expert
/// on ([`write_all_on`]), speaks as the reference: the same durations, the
/// samples within `MUMMU_KOKORO_SNR` dB (default 20: the float graph's own
/// distance from the reference, 21.5 dB on s0 under auto before experts)
/// of the golden ones; and how its convs and LSTMs are cut into experts
/// changes nothing (two cuts, the same bits). Another cut of the
/// feed-forward part adds its experts in another order: how far that moves
/// the samples is printed. `MUMMU_KOKORO_PTH` (read only
/// to write the files), `MUMMU_KOKORO_GOLDEN`, `MUMMU_KOKORO_VOICE`.
#[test]
#[ignore = "needs the official Kokoro checkpoint and golden files"]
fn a_kokoro_file_of_experts_all_on_speaks_as_the_reference() {
    use crate::models::kokoro::{Kokoro, read_voice};
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(pth), Some(golden), Some(voice)) = (var("MUMMU_KOKORO_PTH"), var("MUMMU_KOKORO_GOLDEN"), var("MUMMU_KOKORO_VOICE")) else {
        eprintln!("skipped: MUMMU_KOKORO_PTH, MUMMU_KOKORO_GOLDEN and MUMMU_KOKORO_VOICE say where");
        return;
    };
    let want_snr: f64 = std::env::var("MUMMU_KOKORO_SNR").ok().and_then(|v| v.parse().ok()).unwrap_or(20.0);
    let voice = read_voice(&voice).unwrap();
    let read = |p: PathBuf| std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<_>>();
    let lines: Vec<Vec<u32>> = std::fs::read_to_string(golden.join("ids.txt")).unwrap().lines().map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect()).collect();
    let snr = |got: &[f32], want: &[f32]| {
        let (mut sig, mut err) = (0f64, 0f64);
        for (a, b) in got.iter().zip(want) {
            sig += f64::from(*b).powi(2);
            err += f64::from(a - b).powi(2);
        }
        10.0 * (sig / err.max(1e-30)).log10()
    };
    let mut spoken: Vec<Vec<Vec<f32>>> = Vec::new();
    for (experts, ffn) in [(8, 16), (3, 16), (8, 5)] {
        let file = temp(&format!("kokoro-all-on-{experts}-{ffn}"));
        write_all_on(&pth, &file, experts, ffn).unwrap();
        let mut model = crate::init::tuning_first(|| Kokoro::load(&file, &crate::backend::cpu_device())).expect("load");
        model.set_post_processing(false);
        let mut worst = f64::INFINITY;
        let mut pcm = Vec::new();
        for (i, ids) in lines.iter().enumerate() {
            let out = model.synth(ids, Kokoro::style_row(&voice, ids.len()), 1.0, Some(42)).unwrap();
            let want_dur: Vec<u32> = read(golden.join(format!("s{i}.dur.i32"))).into_iter().map(|b| u32::try_from(i32::from_le_bytes(b)).unwrap()).collect();
            let want: Vec<f32> = read(golden.join(format!("s{i}.pcm.f32"))).into_iter().map(f32::from_le_bytes).collect();
            let s = snr(&out.pcm, &want);
            println!("at most {experts} experts a part ({ffn} in the feed-forward part), s{i}: {} tokens, durations {}, {} samples (want {}), SNR against the reference {s:.1} dB", ids.len(), if out.durations == want_dur { "the same" } else { "DIFFER" }, out.pcm.len(), want.len());
            assert_eq!(out.durations, want_dur, "s{i}: durations");
            assert_eq!(out.pcm.len(), want.len(), "s{i}: length");
            worst = worst.min(s);
            pcm.push(out.pcm);
        }
        std::fs::remove_file(&file).ok();
        assert!(worst >= want_snr, "worst SNR {worst:.1} dB against the reference, want {want_snr} dB");
        spoken.push(pcm);
    }
    for (i, ((a, b), c)) in spoken[0].iter().zip(&spoken[1]).zip(&spoken[2]).enumerate() {
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("s{i}: convs and LSTMs cut two ways: {}; the feed-forward part cut two ways: SNR {:.1} dB", if same { "the same bits".to_string() } else { format!("SNR {:.1} dB", snr(b, a)) }, snr(c, a));
        assert!(same, "s{i}: two cuts of the convs and LSTMs differ");
    }
}

fn site(widths: &[usize], used: usize, inputs: usize, weight: Vec<f32>, chunk: usize, fill: Option<Vec<f32>>) -> voice::Site {
    voice::Site { kind: Kind::Conv, widths: widths.to_vec(), used, router: voice::Router { weight, bias: None, inputs }, rate: Rate::Frame, reads: None, fill, chunk, core: 0 }
}

/// A router picks its `used` experts of the highest scores for each chunk
/// of positions, from the chunk's mean input; every unit of a picked expert
/// runs.
#[test]
fn a_gate_picks_the_experts_of_the_highest_scores_for_each_chunk() {
    // Expert 0 scores the first input, expert 1 the second, expert 2 neither.
    let w = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    assert!(voice::Gate::of(&site(&[1, 2, 1], 3, 2, w.clone(), 1, None)).is_none(), "every expert on: no gate");
    let g = voice::Gate::of(&site(&[1, 2, 1], 1, 2, w.clone(), 1, None)).unwrap();
    let x = [5.0, 1.0, 1.0, 5.0, -1.0, -2.0];
    assert_eq!(g.choose(&x, 3), vec![1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 1.], "the third: expert 2's 0 beats the others");
    let g = voice::Gate::of(&site(&[1, 2, 1], 2, 2, w, 2, None)).unwrap();
    // Positions 0 and 1 by their mean (3, 3): a tie, to the lower experts;
    // the third (scores -1, -2, 0): experts 2 and 0.
    assert_eq!(g.choose(&x, 3), vec![1., 1., 1., 0., 1., 1., 1., 0., 1., 0., 0., 1.]);
}

/// The norm of a pair counts only the frames where its channel ran, and a
/// channel left out stands at its fill.
#[test]
fn a_pairs_norm_counts_the_frames_its_channel_ran() {
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (c, t, s) = (2, 4, 3);
    let fc = super::layers::linear(crate::nn::linear_from(Tensor::<2>::from_data(TensorData::new((0..s * 2 * c).map(|i| 0.1 * i as f32).collect::<Vec<f32>>(), [s, 2 * c]), &d), None), 1);
    let style = vec![0.5f32, -1.0, 2.0];
    let x: Vec<f32> = vec![1.0, 2.0, 4.0, 8.0, -1.0, 3.0, 0.5, 2.0];
    let m: Vec<f32> = vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let got = voice::masked_adain(&fc, Tensor::<3>::from_data(TensorData::new(x.clone(), [1, c, t]), &d), Tensor::<2>::from_data(TensorData::new(style.clone(), [1, s]), &d), &Tensor::<3>::from_data(TensorData::new(m.clone(), [1, c, t]), &d));
    let got = got.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
    for ch in 0..c {
        let h = |row: usize| (0..s).map(|k| f64::from(style[k]) * 0.1 * (k * 2 * c + row) as f64).sum::<f64>();
        let (g, b) = (h(ch), h(c + ch));
        let ran: Vec<f64> = (0..t).filter(|&i| m[ch * t + i] > 0.0).map(|i| f64::from(x[ch * t + i])).collect();
        let mean = ran.iter().sum::<f64>() / ran.len() as f64;
        let var = ran.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ran.len() as f64;
        for i in 0..t {
            let want = (1.0 + g) * (f64::from(x[ch * t + i]) - mean) / (var + 1e-5).sqrt() + b;
            assert!((f64::from(got[ch * t + i]) - want).abs() < 1e-4 * want.abs().max(1.0), "channel {ch}, frame {i}: {} vs {want}", got[ch * t + i]);
        }
    }
    let g = voice::Gate::of(&site(&[1, 1], 1, 1, vec![1.0, 0.0], 1, Some(vec![7.0, -3.0]))).unwrap();
    let y = g.off(Tensor::<3>::from_data(TensorData::new(x.clone(), [1, c, t]), &d), &Tensor::<3>::from_data(TensorData::new(m.clone(), [1, c, t]), &d));
    let y = y.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
    let want: Vec<f32> = (0..c * t).map(|i| if m[i] > 0.0 { x[i] } else { [7.0, -3.0][i / t] }).collect();
    assert_eq!(y, want);
}

/// An LSTM direction whose units a router leaves out: a unit left out at a
/// step gives 0 there and keeps its cell; the other direction, without a
/// gate, is the plain layer's.
#[test]
fn an_lstm_unit_left_out_gives_nothing_and_keeps_its_cell() {
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (t, inp, h) = (5, 3, 4);
    let val = |n: usize, k: u64| -> Vec<f32> { router(1, n, k).iter().map(|v| v * 60.0).collect() };
    let wih = val(inp * 8 * h, 1); // [in, 8H]
    let b = val(8 * h, 2);
    let whh = val(2 * h * 4 * h, 3); // [2][H][4H]
    let x = val(t * inp, 4);
    let l = crate::nn::lstm::BiLstm::new(Tensor::<2>::from_data(TensorData::new(wih.clone(), [inp, 8 * h]), &d), Tensor::<1>::from_data(TensorData::new(b.clone(), [8 * h]), &d), whh.clone(), h);
    // Two experts of two units; the router reads the input.
    let rw = val(2 * inp, 5);
    let gate = voice::Gate::of(&site(&[2, 2], 1, inp, rw, 1, None)).unwrap();
    let mask = gate.choose(&x, t);
    assert!(mask.iter().any(|&m| m == 0.0) && mask.iter().any(|&m| m == 1.0));
    let xt = Tensor::<3>::from_data(TensorData::new(x.clone(), [1, t, inp]), &d);
    let got = voice::gated_lstm(&l, xt.clone(), &[None, Some(gate)]).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
    let plain = super::layers::lstm(crate::nn::lstm::BiLstm::new(Tensor::<2>::from_data(TensorData::new(wih.clone(), [inp, 8 * h]), &d), Tensor::<1>::from_data(TensorData::new(b.clone(), [8 * h]), &d), whh.clone(), h)).forward(xt).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let (mut hs, mut cs) = (vec![0f64; h], vec![0f64; h]);
    for k in 0..t {
        let s = t - 1 - k;
        let mut g = vec![0f64; 4 * h];
        for (r, gr) in g.iter_mut().enumerate() {
            *gr = f64::from(b[4 * h + r]) + (0..inp).map(|i| f64::from(x[s * inp + i]) * f64::from(wih[i * 8 * h + 4 * h + r])).sum::<f64>() + (0..h).map(|j| hs[j] * f64::from(whh[h * 4 * h + j * 4 * h + r])).sum::<f64>();
        }
        for j in 0..h {
            if mask[s * h + j] > 0.0 {
                cs[j] = sig(g[h + j]) * cs[j] + sig(g[j]) * g[2 * h + j].tanh();
                hs[j] = sig(g[3 * h + j]) * cs[j].tanh();
            } else {
                hs[j] = 0.0;
            }
            let at = s * 2 * h + h + j;
            assert!((f64::from(got[at]) - hs[j]).abs() < 1e-5, "step {s}, unit {j}: {} vs {}", got[at], hs[j]);
        }
        for j in 0..h {
            let at = s * 2 * h + j;
            assert!((got[at] - plain[at]).abs() < 1e-6, "forward, step {s}, unit {j}");
        }
    }
}

/// The official checkpoint written as a file of experts
/// (`MUMMU_KOKORO_PTH`, `MUMMU_KOKORO_GOLDEN`, `MUMMU_KOKORO_VOICE`), with
/// experts left out: half of every part's on every sentence, and then one
/// part at a time, 1 of its experts on, a part of each kind (a styled pair,
/// a decoder pair, a residual stack of the vocoder and of its noise branch,
/// a text-encoder conv, `asr_res`, each LSTM). Each speaks without errors,
/// all finite; and each part left out changes what is said (its router is
/// read), against the same file with every expert on.
#[test]
#[ignore = "needs the official Kokoro checkpoint and golden files"]
fn a_kokoro_file_with_experts_left_out_speaks() {
    use crate::models::kokoro::{Kokoro, read_voice};
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(pth), Some(golden), Some(voice)) = (var("MUMMU_KOKORO_PTH"), var("MUMMU_KOKORO_GOLDEN"), var("MUMMU_KOKORO_VOICE")) else {
        eprintln!("skipped: MUMMU_KOKORO_PTH, MUMMU_KOKORO_GOLDEN and MUMMU_KOKORO_VOICE say where");
        return;
    };
    let voice = read_voice(&voice).unwrap();
    let lines: Vec<Vec<u32>> = std::fs::read_to_string(golden.join("ids.txt")).unwrap().lines().map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect()).collect();
    let base = temp("kokoro-all-on");
    write_all_on(&pth, &base, 8, 16).unwrap();
    let load = |file: &Path| {
        let mut m = crate::init::tuning_first(|| Kokoro::load(file, &crate::backend::cpu_device())).expect("load");
        m.set_post_processing(false);
        m
    };
    let say = |m: &Kokoro, ids: &[u32]| m.synth(ids, Kokoro::style_row(&voice, ids.len()), 1.0, Some(42)).unwrap().pcm;
    let rms = |v: &[f32]| (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt();
    let every = say(&load(&base), &lines[0]);

    let file = temp("kokoro-some-on");
    with_used(&base, &file, &|_, n| n.div_ceil(2)).unwrap();
    let model = load(&file);
    for (i, ids) in lines.iter().enumerate() {
        let pcm = say(&model, ids);
        let want: Vec<f32> = std::fs::read(golden.join(format!("s{i}.pcm.f32"))).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        println!("half on, s{i}: {} samples (the reference {}), rms {:.4} (the reference {:.4})", pcm.len(), want.len(), rms(&pcm), rms(&want));
        assert!(!pcm.is_empty() && pcm.iter().all(|v| v.is_finite()), "s{i}");
    }
    drop(model);

    let parts = [
        "predictor.F0.0.conv1",
        "decoder.decode.0.conv1",
        "decoder.generator.resblocks.0.convs1.0",
        "decoder.generator.noise_res.0.convs1.0",
        "text_encoder.cnn.0.0",
        "decoder.asr_res.0",
        "predictor.text_encoder.lstms.0.forward",
        "predictor.lstm.reverse",
        "predictor.shared.forward",
        "text_encoder.lstm.reverse",
    ];
    for p in parts {
        let key = format!("{p}.expert_used_count");
        with_used(&base, &file, &|k, n| if k == key { 1 } else { n }).unwrap();
        let pcm = say(&load(&file), &lines[0]);
        assert!(!pcm.is_empty() && pcm.iter().all(|v| v.is_finite()), "{p}");
        let snr = if pcm.len() == every.len() {
            let noise: f64 = pcm.iter().zip(&every).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            10.0 * (every.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / noise.max(1e-30)).log10()
        } else {
            f64::NEG_INFINITY
        };
        println!("{p}, 1 expert on: {} samples (every expert on: {}), SNR {snr:.1} dB against every expert on", pcm.len(), every.len());
        assert!(snr < 100.0, "{p}: its router is not read (the same samples as with every expert on)");
    }
    // Each site's first expert as units that always run: every expert on,
    // the same samples; experts left out around them, finite and changed.
    with_core(&base, &file).unwrap();
    let cored = say(&load(&file), &lines[0]);
    assert_eq!(cored, every, "units that always run, every expert on: the same bits");
    let half = temp("kokoro-core-half");
    with_used(&file, &half, &|_, n| n.div_ceil(2)).unwrap();
    let pcm = say(&load(&half), &lines[0]);
    let snr = if pcm.len() == every.len() {
        let noise: f64 = pcm.iter().zip(&every).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        10.0 * (every.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / noise.max(1e-30)).log10()
    } else {
        f64::NEG_INFINITY
    };
    println!("first expert always on, half the others: {} samples, SNR {snr:.1} dB against every expert on", pcm.len());
    assert!(!pcm.is_empty() && pcm.iter().all(|v| v.is_finite()) && snr < 100.0);
    std::fs::remove_file(&half).ok();
    std::fs::remove_file(&file).ok();
    std::fs::remove_file(&base).ok();
}

/// The file at `from` again at `to`, each site's `expert_used_count` `n`
/// (the key, the count) made `used(key, n)`.
fn with_used(from: &Path, to: &Path, used: &dyn Fn(&str, u64) -> u64) -> Result<(), String> {
    let f = GgufFile::open(from).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(from).map_err(|e| e.to_string())?;
    let mut w = Writer::new("kokoro");
    for (k, v) in &f.metadata {
        if k == "general.architecture" {
            continue;
        }
        let v = match (k.strip_suffix(".expert_used_count"), v.as_u64()) {
            (Some(_), Some(n)) => crate::gguf::GgufValue::U32(u32::try_from(used(k, n)).unwrap()),
            _ => v.clone(),
        };
        w.with(|h| h.kv_value(k, &v));
    }
    for t in &f.tensors {
        let (start, len) = (f.data_offset + t.offset, t.byte_len());
        let v: Vec<f32> = bytes[start as usize..(start + len) as usize].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        w.tensor(&t.name, &shape, &v);
    }
    w.write(to);
    Ok(())
}

fn values3(t: burn::tensor::Tensor<3>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

/// Two residual stacks over one input, the first with every expert on,
/// the second's first pair with 1 of its 2 experts (widths 3 and 5) on:
/// with their convs on int8 as without, the experts left out stay out. The
/// plain float run (no int8) is the reference; the run with every expert
/// on is far from it, so the test sees a gate that is not read.
#[test]
fn stacks_leave_experts_out_with_their_convs_on_int8_too() {
    use super::styled::{Layer, Levels, ResStack, Stacks};
    use crate::nn::conv::{Conv, ConvSpec, Pad};
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (c, t, s) = (8usize, 48usize, 4usize);
    let val = |n: usize, k: u64, scale: f32| -> Vec<f32> { router(1, n, k).iter().map(|v| v * scale).collect() };
    let t3 = |v: Vec<f32>, sh: [usize; 3]| Tensor::<3>::from_data(TensorData::new(v, sh), &d);
    let t1 = |v: Vec<f32>| Tensor::<1>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
    let conv = |k: u64, dil: usize| Conv::new(t3(val(c * c * 3, k, 40.0), [c, c, 3]), Some(t1(val(c, k + 1, 10.0))), ConvSpec::new(3).with_dilation(dil).with_pad(Pad::Explicit(dil, dil)));
    let fc = |k: u64| super::layers::linear(crate::nn::linear_from(Tensor::<2>::from_data(TensorData::new(val(s * 2 * c, k, 30.0), [s, 2 * c]), &d), Some(t1(val(2 * c, k + 1, 10.0)))), 1);
    let build = |gated: bool| {
        let stack = |base: u64, gate: bool| {
            let layers = [1usize, 3]
                .iter()
                .enumerate()
                .map(|(j, &dil)| {
                    let k = base + 10 * j as u64;
                    let g = (gate && j == 0).then(|| voice::Gate::of(&site(&[3, 5], 1, c, router(2, c, k), 1, None)).unwrap());
                    Layer {
                        convs: [super::layers::conv_ranges(conv(k, dil), &[0..3, 3..8]), super::layers::conv(conv(k + 2, 1), 1)],
                        norms: [fc(k + 4), fc(k + 6)],
                        slopes: [t3(vec![1.0; c], [1, c, 1]), t3(vec![0.7; c], [1, c, 1])],
                        gate: g,
                    }
                })
                .collect();
            ResStack::new(layers, 0)
        };
        Stacks::new(vec![stack(100, false), stack(200, gated)], std::sync::Arc::new(Levels::default()), None)
    };
    let x = t3(val(c * t, 7, 100.0), [1, c, t]);
    let style = t3(val(s, 8, 100.0), [1, 1, s]);
    let energy = t3(vec![1.0; t], [1, 1, t]);
    let run = |st: &Stacks| values3(st.forward(x.clone(), style.clone(), energy.clone()));
    let int8 = |st: &mut Stacks| {
        for r in &mut st.stacks {
            for q in r.sites() {
                crate::auto::QuantSite::quantise(q, None).unwrap();
            }
        }
    };
    let rms = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / a.iter().map(|x| x * x).sum::<f32>()).sqrt();
    let (mut gated, mut all) = (build(true), build(false));
    let (reference, every) = (run(&gated), run(&all));
    let apart = rms(&every, &reference);
    int8(&mut gated);
    int8(&mut all);
    let (got, every8) = (run(&gated), run(&all));
    let (off, on) = (rms(&got, &reference), rms(&every8, &every));
    println!("every expert on is {apart:.3} from the gated float run; int8, gated: {off:.4} from it; int8, every expert on: {on:.4} from its float run");
    assert!(apart > 0.05, "the gate changes the answer: {apart}");
    assert!(off < apart / 5.0 && off < 0.03, "int8 with experts left out: {off} from the float run ({apart} with every expert on)");
}

/// 8-bit weights kept for a stack's first conv and dropped for the rest
/// (calibration releasing one site, a conv that cannot take them): the
/// stack runs float whole, bit for bit the unquantised run — the int8
/// path reads every conv's 8-bit weights, so taking it in part crashed.
#[test]
fn a_stack_quantised_in_part_runs_float_whole() {
    use super::styled::{Layer, Levels, ResStack, Stacks};
    use crate::nn::conv::{Conv, ConvSpec, Pad};
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (c, t, s) = (8usize, 48usize, 4usize);
    let val = |n: usize, k: u64, scale: f32| -> Vec<f32> { router(1, n, k).iter().map(|v| v * scale).collect() };
    let t3 = |v: Vec<f32>, sh: [usize; 3]| Tensor::<3>::from_data(TensorData::new(v, sh), &d);
    let t1 = |v: Vec<f32>| Tensor::<1>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
    let conv = |k: u64, dil: usize| Conv::new(t3(val(c * c * 3, k, 40.0), [c, c, 3]), Some(t1(val(c, k + 1, 10.0))), ConvSpec::new(3).with_dilation(dil).with_pad(Pad::Explicit(dil, dil)));
    let fc = |k: u64| super::layers::linear(crate::nn::linear_from(Tensor::<2>::from_data(TensorData::new(val(s * 2 * c, k, 30.0), [s, 2 * c]), &d), Some(t1(val(2 * c, k + 1, 10.0)))), 1);
    let layers = [1usize, 3]
        .iter()
        .enumerate()
        .map(|(j, &dil)| {
            let k = 100 + 10 * j as u64;
            Layer {
                convs: [super::layers::conv(conv(k, dil), 1), super::layers::conv(conv(k + 2, 1), 1)],
                norms: [fc(k + 4), fc(k + 6)],
                slopes: [t3(vec![1.0; c], [1, c, 1]), t3(vec![0.7; c], [1, c, 1])],
                gate: None,
            }
        })
        .collect();
    let mut stacks = Stacks::new(vec![ResStack::new(layers, 0)], std::sync::Arc::new(Levels::default()), None);
    let x = t3(val(c * t, 7, 100.0), [1, c, t]);
    let style = t3(val(s, 8, 100.0), [1, 1, s]);
    let energy = t3(vec![1.0; t], [1, 1, t]);
    let run = |st: &Stacks| values3(st.forward(x.clone(), style.clone(), energy.clone()));
    let reference = run(&stacks);
    // Only the first conv quantised; the rest dropped. Then all but the
    // last conv quantised. Neither may take the int8 path or crash.
    for keep in [1, 3] {
        for (i, q) in stacks.stacks[0].sites().enumerate() {
            if i < keep {
                crate::auto::QuantSite::quantise(q, None).unwrap();
            } else {
                crate::auto::QuantSite::release(q);
            }
        }
        assert_eq!(run(&stacks), reference, "{keep} of 4 convs quantised: the float run, bit for bit");
    }
    // Every conv quantised still takes the int8 path (near, not equal).
    for q in stacks.stacks[0].sites() {
        crate::auto::QuantSite::quantise(q, None).unwrap();
    }
    let got = run(&stacks);
    assert!(got.iter().all(|v| v.is_finite()) && got != reference, "all quantised: the int8 path runs");
}

/// Two ungated residual stacks, int8 kept for one and dropped for the
/// other: the host path is chosen for every running stack together
/// (`Stacks::forward` asks `all`), so a later stack without int8 sends
/// the first through float too instead of panicking in `fwd_tm` on the
/// later stack's missing int8 convs — and the other way round. Quantise
/// keeps the float weights until settle, so the mixed runs answer
/// bit for bit as the all-float run; with every stack quantised the
/// int8 path really engages and the answer moves.
#[test]
fn a_stack_without_int8_sends_every_stack_through_float() {
    use super::styled::{Layer, Levels, ResStack, Stacks};
    use crate::nn::conv::{Conv, ConvSpec, Pad};
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (c, t, s) = (8usize, 48usize, 4usize);
    let val = |n: usize, k: u64, scale: f32| -> Vec<f32> { router(1, n, k).iter().map(|v| v * scale).collect() };
    let t3 = |v: Vec<f32>, sh: [usize; 3]| Tensor::<3>::from_data(TensorData::new(v, sh), &d);
    let t1 = |v: Vec<f32>| Tensor::<1>::from_data(TensorData::new(v.clone(), [v.len()]), &d);
    let conv = |k: u64, dil: usize| Conv::new(t3(val(c * c * 3, k, 40.0), [c, c, 3]), Some(t1(val(c, k + 1, 10.0))), ConvSpec::new(3).with_dilation(dil).with_pad(Pad::Explicit(dil, dil)));
    let fc = |k: u64| super::layers::linear(crate::nn::linear_from(Tensor::<2>::from_data(TensorData::new(val(s * 2 * c, k, 30.0), [s, 2 * c]), &d), Some(t1(val(2 * c, k + 1, 10.0)))), 1);
    let build = || {
        let stack = |base: u64| {
            let layers = [1usize, 3]
                .iter()
                .enumerate()
                .map(|(j, &dil)| {
                    let k = base + 10 * j as u64;
                    Layer {
                        convs: [super::layers::conv(conv(k, dil), 1), super::layers::conv(conv(k + 2, 1), 1)],
                        norms: [fc(k + 4), fc(k + 6)],
                        slopes: [t3(vec![1.0; c], [1, c, 1]), t3(vec![0.7; c], [1, c, 1])],
                        gate: None,
                    }
                })
                .collect();
            ResStack::new(layers, 0)
        };
        Stacks::new(vec![stack(100), stack(200)], std::sync::Arc::new(Levels::default()), None)
    };
    let x = t3(val(c * t, 7, 100.0), [1, c, t]);
    let style = t3(val(s, 8, 100.0), [1, 1, s]);
    let energy = t3(vec![1.0; t], [1, 1, t]);
    let run = |st: &Stacks| values3(st.forward(x.clone(), style.clone(), energy.clone()));
    let quantise = |st: &mut Stacks, which: usize| {
        for q in st.stacks[which].sites() {
            crate::auto::QuantSite::quantise(q, None).unwrap();
        }
    };
    let reference = run(&build());
    // Int8 kept for the first stack, dropped for the later one: the case
    // the roadmap item names. No panic, and float throughout.
    let mut first_only = build();
    quantise(&mut first_only, 0);
    assert_eq!(run(&first_only), reference, "a later stack without int8 sends every stack through float");
    // The other way round, on a fresh build.
    let mut later_only = build();
    quantise(&mut later_only, 1);
    assert_eq!(run(&later_only), reference, "a first stack without int8 sends every stack through float");
    // Every stack quantised: the int8 host path engages, so the exact
    // equality above is the float path being taken, not int8 being a no-op.
    quantise(&mut first_only, 1);
    let both = run(&first_only);
    assert!(both.iter().all(|v| v.is_finite()), "both stacks on int8: finite");
    assert_ne!(both, reference, "both stacks on int8: the int8 path engages");
}

/// Every part of Kokoro with units of its own has a router, whatever its
/// width; only the output heads and a one-channel F0_conv / N_conv are
/// kept whole. The message names the part.
#[test]
fn a_part_with_units_of_its_own_and_no_router_is_refused() {
    let site_at = || site(&[2, 2], 1, 4, router(2, 4, 3), 1, None);
    let mut sites = voice::Sites::new();
    let parts: Vec<(&str, Vec<usize>)> = vec![
        ("predictor.F0.0.conv1.weight", vec![16, 8, 3]),
        ("predictor.F0.0.norm2.fc.weight", vec![32, 4]),
        ("predictor.F0.0.conv2.weight", vec![16, 16, 3]),
        ("predictor.F0_proj.weight", vec![1, 16, 1]),
        ("predictor.N_proj.weight", vec![1, 16, 1]),
        ("decoder.F0_conv.weight", vec![1, 1, 3]),
        ("decoder.N_conv.weight", vec![1, 1, 3]),
        ("decoder.generator.conv_post.weight", vec![22, 16, 7]),
        ("decoder.generator.noise_convs.0.weight", vec![16, 22, 1]),
        ("decoder.generator.resblocks.0.convs1.0.weight", vec![16, 16, 3]),
        ("decoder.generator.resblocks.0.convs2.0.weight", vec![16, 16, 3]),
        ("predictor.shared.weight_ih_l0", vec![4 * 12, 8]),
        ("predictor.shared.weight_ih_l0_reverse", vec![4 * 12, 8]),
    ];
    let check = |sites: &voice::Sites, parts: &[(&str, Vec<usize>)]| voice::check_split(parts.iter().map(|(n, s)| (*n, &s[..])), sites);
    let e = check(&sites, &parts).unwrap_err();
    assert!(e.starts_with("'decoder.generator.resblocks.0.convs1.0' (16 units) has no router") && e.contains("3 more"), "{e}");
    for p in ["predictor.F0.0.conv1", "decoder.generator.resblocks.0.convs1.0", "predictor.shared.forward"] {
        sites.insert(p.into(), site_at());
    }
    let e = check(&sites, &parts).unwrap_err();
    assert!(e.starts_with("'predictor.shared.reverse' (12 units) has no router") && !e.contains("more"), "{e}");
    sites.insert("predictor.shared.reverse".into(), site_at());
    check(&sites, &parts).unwrap();
    // F0_conv of more than one channel has units of its own.
    let mut wider = parts.clone();
    wider[5].1 = vec![2, 1, 3];
    let e = check(&sites, &wider).unwrap_err();
    assert!(e.starts_with("'decoder.F0_conv' (2 units) has no router"), "{e}");
}

/// A router must be able to choose (every expert on is fine), read the
/// site's input at its width, and say it reads that; an LSTM unit has no
/// fill.
#[test]
fn a_router_that_cannot_choose_or_read_its_site_is_refused() {
    let (n, inp, k) = (6, 4, 3);
    let write = |edit: &dyn Fn(&mut Writer)| {
        let mut w = Writer::new("kokoro");
        edit(&mut w);
        let path = temp("router");
        w.write(&path);
        let f = GgufFile::open(&path).unwrap();
        let sites = voice::sites(&f);
        std::fs::remove_file(&path).ok();
        sites
    };
    let p = "text_encoder.cnn.0.0";
    let conv = |w: &mut Writer, widths: &[usize], rows: Vec<f32>| {
        w.tensor(&format!("{p}.ffn_gate_inp.weight"), &[widths.len(), inp], &rows);
        w.widths(&format!("{p}.expert_feed_forward_lengths"), widths);
        w.str(&format!("{p}.rate"), "token");
        w.tensor(&format!("{p}.ffn_up_exps.weight"), &[n, inp, k], &vec![0.5; n * inp * k]);
    };
    let e = write(&|w| conv(w, &[3, 3], vec![0.0; 2 * inp])).unwrap_err();
    assert!(e.contains("router of 'text_encoder.cnn.0.0' scores every expert alike"), "{e}");
    let e = write(&|w| conv(w, &[6], router(1, inp, 2))).unwrap_err();
    assert!(e.contains("scores every expert alike"), "one expert cannot choose: {e}");
    let sites = write(&|w| conv(w, &[3, 3], router(2, inp, 2))).unwrap();
    sites[p].check_reads(p, inp).unwrap();
    let e = sites[p].check_reads(p, inp + 1).unwrap_err();
    assert!(e.contains("reads 4 values, but the site's input has 5"), "{e}");
    let sites = write(&|w| {
        conv(w, &[3, 3], router(2, inp, 2));
        w.str(&format!("{p}.route_reads"), "text_encoder.cnn.0.1.gamma");
    })
    .unwrap();
    let e = sites[p].check_reads(p, inp).unwrap_err();
    assert!(e.contains("route_reads"), "{e}");
    let sites = write(&|w| {
        conv(w, &[3, 3], router(2, inp, 2));
        w.str(&format!("{p}.route_reads"), &format!("{p}.ffn_up_exps.weight"));
    })
    .unwrap();
    sites[p].check_reads(p, inp).unwrap();
    let q = "predictor.shared.forward";
    let sites = write(&|w| {
        put_site(w, q, &[1, 2], inp, "frame");
        w.tensor(&format!("{q}.lstm_ih_exps.weight"), &[4, 3, inp], &vec![0.1; 12 * inp]);
        w.tensor(&format!("{q}.lstm_hh_exps.weight"), &[4, 3, 3], &[0.1; 36]);
        w.tensor(&format!("{q}.lstm_exps.bias"), &[4, 3], &[0.0; 12]);
        w.tensor(&format!("{q}.fill_exps"), &[3], &[1.0; 3]);
    })
    .unwrap();
    let e = sites[q].check_reads(q, inp).unwrap_err();
    assert!(e.contains("fill_exps") && e.contains("keeps its cell"), "{e}");
}

/// A unit left out before a norm counts as 0 there, whatever its fill;
/// after the activation it stands at its fill.
#[test]
fn a_unit_left_out_before_a_norm_is_zero_whatever_its_fill() {
    use super::ir::{Block, Graph, Modality, Origin};
    use burn::tensor::{Tensor, TensorData};
    let d = crate::backend::cpu_device();
    let (c, t) = (2, 3);
    // Expert 0 (unit 0) wins on a positive input, expert 1 on a negative.
    let gate = voice::Gate::of(&site(&[1, 1], 1, 1, vec![1.0, -1.0], 1, Some(vec![7.0, -3.0]))).unwrap();
    let y = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [1, c, t]), &d);
    let x = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, -1.0, 1.0], [1, 1, t]), &d);
    let run = |zero: bool| {
        let mut g = Graph::new(Modality::FeatureEncoder, 0, 0, Vec::new());
        g.push(Block::Side(0), &[], 0, Origin::Exact);
        g.push(Block::Side(1), &[], 1, Origin::Exact);
        g.push(Block::Masked { gate: std::sync::Arc::clone(&gate), time_major: false, zero }, &[0, 1], 2, Origin::Exact);
        g.outputs = vec![2];
        g.finalize().unwrap();
        values3(g.run_all(&[], &[y.clone(), x.clone()], &d).remove(0))
    };
    assert_eq!(run(true), vec![1.0, 0.0, 3.0, 0.0, 5.0, 0.0]);
    assert_eq!(run(false), vec![1.0, 7.0, 3.0, -3.0, 5.0, -3.0]);
}

/// Units that always run (`_shexp`) come before the experts' in unit order:
/// each tensor of a site is its `_shexp` and its `_exps` joined along the
/// unit axis; the router chooses among the experts only, and a gate keeps
/// the units that always run on.
#[test]
fn units_that_always_run_come_first_and_are_never_left_out() {
    let seq = |n: usize, k: f32| (0..n).map(|i| k + i as f32).collect::<Vec<f32>>();
    let (core, n, inp, out, k, style, h) = (2, 4, 3, 2, 3, 2, 2);
    let mut w = Writer::new("kokoro");
    let p = "decoder.decode.0.conv1";
    put_site(&mut w, p, &[1, 3], inp, "frame");
    w.u32(&format!("{p}.expert_used_count"), 1);
    w.u32(&format!("{p}.expert_shared_feed_forward_length"), core);
    let put = |w: &mut Writer, name: &str, core_shape: &[usize], exps_shape: &[usize], k0: f32| {
        w.tensor(&format!("{p}.{}", name.replacen("_exps", "_shexp", 1)), core_shape, &seq(core_shape.iter().product(), k0));
        w.tensor(&format!("{p}.{name}"), exps_shape, &seq(exps_shape.iter().product(), k0 + 1000.0));
    };
    put(&mut w, "ffn_up_exps.weight", &[core, inp, k], &[n, inp, k], 0.0);
    put(&mut w, "ffn_up_exps.bias", &[core], &[n], 100.0);
    put(&mut w, "ffn_down_exps.weight", &[out, core, k], &[out, n, k], 200.0);
    put(&mut w, "ada_exps.weight", &[2, core, style], &[2, n, style], 300.0);
    put(&mut w, "ada_exps.bias", &[2, core], &[2, n], 400.0);
    w.tensor(&format!("{p}.ffn_down.bias"), &[out], &seq(out, 500.0));
    let q = "predictor.shared.forward";
    put_site(&mut w, q, &[1, 1], inp, "frame");
    let total = 1 + 2;
    w.tensor(&format!("{q}.lstm_ih_shexp.weight"), &[4, 1, inp], &seq(4 * inp, 0.0));
    w.tensor(&format!("{q}.lstm_ih_exps.weight"), &[4, h, inp], &seq(4 * h * inp, 1000.0));
    w.tensor(&format!("{q}.lstm_hh_shexp.weight"), &[4, 1, total], &seq(4 * total, 0.0));
    w.tensor(&format!("{q}.lstm_hh_exps.weight"), &[4, h, total], &seq(4 * h * total, 1000.0));
    w.tensor(&format!("{q}.lstm_shexp.bias"), &[4, 1], &seq(4, 0.0));
    w.tensor(&format!("{q}.lstm_exps.bias"), &[4, h], &seq(4 * h, 1000.0));
    let path = temp("core");
    w.write(&path);
    let f = std::sync::Arc::new(GgufFile::open(&path).unwrap());
    let sites = voice::sites(&f).unwrap();
    assert_eq!((sites[p].core, sites[p].units(), sites[p].ranges()), (core, core + n, vec![0..2, 2..3, 3..6]));
    assert_eq!((sites[q].core, sites[q].units()), (1, total));
    let d = voice::state_dict(&f, &sites).unwrap();
    let get = |name: &str| {
        let e = d.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no {name}"));
        (e.shape.clone(), e.values().unwrap())
    };
    // Joined along the unit axis: per outer index, the core's run, then the experts'.
    let join = |outer: usize, a: Vec<f32>, b: Vec<f32>| -> Vec<f32> {
        let (ra, rb) = (a.len() / outer, b.len() / outer);
        (0..outer).flat_map(|o| a[o * ra..(o + 1) * ra].iter().chain(&b[o * rb..(o + 1) * rb]).copied().collect::<Vec<_>>()).collect()
    };
    assert_eq!(get(&format!("{p}.weight")), (vec![core + n, inp, k], join(1, seq(core * inp * k, 0.0), seq(n * inp * k, 1000.0))));
    assert_eq!(get(&format!("{p}.bias")), (vec![core + n], join(1, seq(core, 100.0), seq(n, 1100.0))));
    assert_eq!(get("decoder.decode.0.conv2.weight"), (vec![out, core + n, k], join(out, seq(out * core * k, 200.0), seq(out * n * k, 1200.0))));
    assert_eq!(get("decoder.decode.0.conv2.bias"), (vec![out], seq(out, 500.0)));
    assert_eq!(get("decoder.decode.0.norm2.fc.weight"), (vec![2 * (core + n), style], join(2, seq(2 * core * style, 300.0), seq(2 * n * style, 1300.0))));
    assert_eq!(get("decoder.decode.0.norm2.fc.bias"), (vec![2 * (core + n)], join(2, seq(2 * core, 400.0), seq(2 * n, 1400.0))));
    assert_eq!(get("predictor.shared.weight_ih_l0"), (vec![4 * total, inp], join(4, seq(4 * inp, 0.0), seq(4 * h * inp, 1000.0))));
    assert_eq!(get("predictor.shared.weight_hh_l0"), (vec![4 * total, total], join(4, seq(4 * total, 0.0), seq(4 * h * total, 1000.0))));
    assert_eq!(get("predictor.shared.bias_ih_l0"), (vec![4 * total], join(4, seq(4, 0.0), seq(4 * h, 1000.0))));
    std::fs::remove_file(&path).ok();
    // The gate: units 0 and 1 always on; one of the experts (1 unit, 3 units).
    let g = voice::Gate::of(&sites[p]).unwrap();
    let m = g.choose(&[1.0, -2.0, 0.5, -1.0, 3.0, 0.0], 2);
    for row in m.chunks(core + n) {
        assert_eq!(&row[..core], &[1.0, 1.0]);
        assert!(row[core..] == [1.0, 0.0, 0.0, 0.0] || row[core..] == [0.0, 1.0, 1.0, 1.0], "{row:?}");
    }
}

/// [`write_all_on`]'s file again with each site's first expert made units
/// that always run (`_shexp`): its rows cut from every expert tensor along
/// the unit axis, its router row and width dropped.
fn with_core(from: &Path, to: &Path) -> Result<(), String> {
    let f = GgufFile::open(from).map_err(|e| e.to_string())?;
    let read = |n: &str| -> (Vec<usize>, Vec<f32>) { (f.tensor(n).unwrap().dims.iter().rev().map(|&d| d as usize).collect(), f.read_tensor_f32(n).unwrap()) };
    let sites: Vec<String> = f.tensors.iter().filter_map(|t| t.name.strip_suffix(".ffn_gate_inp.weight")).filter(|p| !p.starts_with(voice::TEXT)).map(str::to_string).collect();
    let width0 = |p: &str| -> usize { f.get(&format!("{p}.expert_feed_forward_lengths")).and_then(|v| v.as_array()).unwrap()[0].as_i64().unwrap() as usize };
    let axis = |name: &str| -> Option<usize> {
        [("lstm_ih_exps.weight", 1), ("lstm_hh_exps.weight", 1), ("lstm_exps.bias", 1), ("ffn_up_exps.weight", 0), ("ffn_up_exps.bias", 0), ("ffn_down_exps.weight", 1), ("ada_exps.weight", 1), ("ada_exps.bias", 1), ("snake_exps.alpha", 0)]
            .iter()
            .find(|(s, _)| name.ends_with(&format!(".{s}")))
            .map(|&(_, a)| a)
    };
    let cut = |shape: &[usize], v: &[f32], axis: usize, from: usize, n: usize| -> (Vec<usize>, Vec<f32>) {
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let mut out = Vec::new();
        for o in 0..outer {
            out.extend_from_slice(&v[(o * shape[axis] + from) * inner..(o * shape[axis] + from + n) * inner]);
        }
        let mut s = shape.to_vec();
        s[axis] = n;
        (s, out)
    };
    let mut w = Writer::new("kokoro");
    for (k, v) in &f.metadata {
        if k == "general.architecture" {
            continue;
        }
        let site = sites.iter().find(|p| k.strip_prefix(p.as_str()).is_some_and(|r| r.starts_with('.')));
        let v = match (site, k.rsplit_once('.').map(|x| x.1)) {
            (Some(_), Some("expert_feed_forward_lengths")) => crate::gguf::GgufValue::Array(v.as_array().unwrap()[1..].to_vec()),
            (Some(p), Some("expert_used_count")) => {
                let e = f.get(&format!("{p}.expert_feed_forward_lengths")).and_then(|v| v.as_array()).unwrap().len() as u64;
                crate::gguf::GgufValue::U32(v.as_u64().unwrap().min(e - 1) as u32)
            }
            _ => v.clone(),
        };
        w.with(|h| h.kv_value(k, &v));
    }
    for t in &f.tensors {
        let (shape, v) = read(&t.name);
        let site = sites.iter().find(|p| t.name.strip_prefix(p.as_str()).is_some_and(|r| r.starts_with('.')));
        match (site, axis(&t.name)) {
            (Some(p), Some(a)) => {
                let c = width0(p);
                let (sc, vc) = cut(&shape, &v, a, 0, c);
                let (se, ve) = cut(&shape, &v, a, c, shape[a] - c);
                w.tensor(&t.name.replacen("_exps", "_shexp", 1), &sc, &vc);
                w.tensor(&t.name, &se, &ve);
            }
            (Some(_), None) if t.name.ends_with(".ffn_gate_inp.weight") => {
                let (s, r) = cut(&shape, &v, 0, 1, shape[0] - 1);
                w.tensor(&t.name, &s, &r);
            }
            _ => w.tensor(&t.name, &shape, &v),
        }
    }
    w.write(to);
    Ok(())
}
