//! Placement on a real model and a real card: a trunk (and its experts) that
//! may take only part of the card gives the same answer, follows a room that
//! shrinks and grows between requests, makes room for a long prompt, and
//! gives every byte back.
//!
//! ```text
//! MUMMU_GGUF_PATH=model.gguf cargo test -p mummu --release --features cuda \
//!   --test real_placement -- --ignored --nocapture
//! ```

#![cfg(feature = "cuda")]

use burn::tensor::Device;
use mummu::models::CausalLm;
use mummu::onboard::{Graph, Options, onboard_gguf, place};

fn logits(g: &Graph, ids: &[u32], device: &Device) -> Vec<f32> {
    let mut c = g.new_cache();
    let _ = g.forward(ids, 0, &mut c, device);
    g.forward(&[ids[0]], ids.len(), &mut c, device).into_data().convert::<f32>().try_into_vec().unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// `(parts, whole rows, mib)` of [`place::describe_placement`].
fn held(g: &Graph) -> (usize, usize, u64) {
    let d = place::describe_placement(g).expect("placed");
    let get = |k: &str| d.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap().split('/').next().unwrap().parse::<u64>().unwrap();
    println!("  {d}");
    (get("parts=") as usize, get("whole=") as usize, get("mib="))
}

#[test]
#[ignore = "needs MUMMU_GGUF_PATH and a CUDA card"]
fn a_placement_follows_the_room() {
    let path = std::path::PathBuf::from(std::env::var("MUMMU_GGUF_PATH").expect("MUMMU_GGUF_PATH"));
    let (host, card) = (mummu::backend::cpu_device(), mummu::backend::cuda_device());
    let id = mummu::auto::file_id(&path);
    let used = || mummu::vram::memory().expect("a card").used >> 20;
    let ids: Vec<u32> = (0..64u32).map(|i| 1000 + i * 37 % 5000).collect();
    let before = used();
    let mut after = Vec::new();
    // Twice: the driver's own context and the kernels stay after the first.
    for _ in 0..2 {
        cycle(&path, &id, &ids, &host, &card, before);
        mummu::backend::return_memory(&card);
        after.push(used());
    }
    println!("card: {before} MiB before, {after:?} MiB after each cycle");
    assert!(after[1] <= after[0] + 256 && after[0] <= before + 2048, "unloading gave the memory back");
}

fn cycle(path: &std::path::Path, id: &str, ids: &[u32], host: &Device, card: &Device, before: u64) {
    let used = || mummu::vram::memory().expect("a card").used >> 20;
    {
        let mut g = onboard_gguf(path, host, Options::default()).unwrap().graph;
        let want = logits(&g, ids, host);
        assert!(used() <= before + 2100, "loading put nothing on the card");
        place::place_within(&mut g, id, card, 600 << 20).unwrap();
        let small = held(&g);
        assert!(small.2 <= 600 && small.0 + small.1 > 0, "{small:?}");
        let same = |g: &Graph, what: &str| {
            let c = cosine(&logits(g, ids, card), &want);
            println!("{what}: cosine with the host {c:.6}");
            assert!(c > 0.995, "{what}: {c}");
        };
        same(&g, "600 MiB");
        // Another program leaves: more goes to the card between requests.
        place::limit(&mut g, 2000 << 20);
        for _ in 0..40 {
            let _ = logits(&g, ids, card);
            place::idle(&mut g);
        }
        let more = held(&g);
        assert!(more.2 > small.2, "{small:?} -> {more:?}");
        same(&g, "grown");
        // It is back: weights go home, nothing is uploaded.
        place::limit(&mut g, 300 << 20);
        place::idle(&mut g);
        let less = held(&g);
        assert!(less.2 <= 300, "{less:?}");
        same(&g, "shrunk");
        // A prompt past the idle reserve, on whatever is free.
        place::limit(&mut g, u64::MAX);
        place::after_request(&mut g);
        held(&g);
        let long: Vec<u32> = ids.iter().copied().cycle().take(6000).collect();
        place::before_request(&mut g, long.len() + 64, 0);
        assert!(logits(&g, &long, card).iter().all(|v| v.is_finite()));
        held(&g);
    }
}
