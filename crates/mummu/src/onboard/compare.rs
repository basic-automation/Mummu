//! TEMPORARY: the one loader against the family loaders it replaces.
use super::*;
use crate::models::CausalLm as _;
use burn::tensor::{Tensor, TensorData};

fn v<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

fn logits(g: &Graph, prompt: &[u32], steps: usize, d: &Device) -> Vec<Vec<f32>> {
    let mut c = g.new_cache();
    let mut out = vec![v(g.forward(prompt, 0, &mut c, d))];
    for i in 0..steps {
        let last = out.last().unwrap();
        let next = (0..last.len()).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as u32;
        out.push(v(g.forward(&[next], prompt.len() + i, &mut c, d)));
    }
    if let Some(m) = &g.mtp {
        let w = m.nodes.iter().find_map(|n| if let Block::MtpInput(i) = &n.block { Some(i.hidden * (1 + i.streams)) } else { None }).unwrap();
        let x: Vec<f32> = (0..3 * w).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        let x = Tensor::<3>::from_data(TensorData::new(x, [1, 3, w]), d);
        let mut c = m.new_cache();
        out.push(v(m.forward_embeds(x, 0, &mut c, d, true).unwrap()));
    }
    out
}

fn same(what: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    assert_eq!(a.len(), b.len(), "{what}: draft heads differ");
    let mut worst = 0f32;
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.len(), b.len(), "{what}");
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale;
        assert!(d < 1e-4, "{what}: step {i} apart by {d}");
        worst = worst.max(d);
    }
    eprintln!("{what}: worst {worst:e} over {} outputs", a.len());
}

#[test]
fn toys() {
    let d = crate::backend::cpu_device();
    for t in toys::Toy::all() {
        for blocks in [false, true] {
            let p = t.file(blocks);
            let f = crate::gguf::GgufFile::open(&p).unwrap();
            let new = load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap_or_else(|e| panic!("{}: {e}", t.arch));
            let ids = [5u32, 17, 40, 3, 22, 9, 61, 7, 8, 80, 12, 13];
            let a = logits(&new, &ids, 6, &d);
            if !blocks {
                same(&format!("{} made", t.arch), &logits(&t.graph(&d), &ids, 6, &d), &a);
            }
            if t.arch == "nobody" { continue; }
            let old = load_old(&f, &p, &d, Options::default()).unwrap_or_else(|e| panic!("old {}: {e}", t.arch));
            let a = if blocks { logits(&load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap(), &ids, 6, &d) } else { a };
            same("  old again", &logits(&old, &ids, 6, &d), &logits(&load_old(&f, &p, &d, Options::default()).unwrap(), &ids, 6, &d));
            assert_eq!(old.eos, new.eos);
            assert_eq!(old.max_positions.or(new.max_positions), new.max_positions);
            same(&format!("{} blocks {blocks}", t.arch), &logits(&old, &ids, 6, &d), &a);
        }
    }
}

#[test]
#[ignore = "needs MUMMU_COMPARE=<gguf>:<gguf>"]
fn real() {
    let d = crate::backend::cpu_device();
    for p in std::env::var("MUMMU_COMPARE").unwrap().split(':') {
        let p = Path::new(p);
        let f = crate::gguf::GgufFile::open_sharded(p).unwrap();
        let ids = [785u32, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374];
        let run = |g: Graph| logits(&g, &ids, 6, &d);
        let t = std::time::Instant::now();
        let _ = run(load_old(&f, p, &d, Options::default()).unwrap());
        let old = run(load_old(&f, p, &d, Options::default()).unwrap());
        let mid = t.elapsed();
        let again = run(load_old(&f, p, &d, Options::default()).unwrap());
        same("  old again", &old, &again);
        if std::env::var_os("MUMMU_COMPARE_BIG").is_some() {
            same(&p.display().to_string(), &old, &run(load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap()));
            continue;
        }
        let truth = run(crate::import::with_float_load(|| load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap()));
        let far = |a: &[Vec<f32>]| a.iter().zip(&truth).map(|(a, b)| a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>().sqrt()).collect::<Vec<_>>();
        eprintln!("old from float {:.2?}", far(&old));
        let mut g = load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap();
        eprintln!("new from float {:.2?}", far(&run(load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap())));
        // The old loader rounded a float router to 8 bits.
        if std::env::var_os("MUMMU_COMPARE_ROUTER").is_some() {
            for n in &mut g.nodes {
                if let Block::Routed(r) = &mut n.block {
                    let w = r.router.weight.val();
                    let [inp, out] = w.dims();
                    let rows = v(w.swap_dims(0, 1));
                    r.router.weight = burn::module::Param::from_tensor(crate::import::packed_or_float(&rows, out, inp, crate::quant::QuantPolicy::Q8, &d));
                }
            }
            let rounded = run(g);
            same("with its rounding", &old, &rounded);
            continue;
        }
        let new = run(load(&f, &features::Features::of(&f).unwrap(), &d, Options::default()).unwrap());
        eprintln!("old {mid:?} new {:?}", t.elapsed() - mid);
        same(&p.display().to_string(), &old, &new);
    }
}

