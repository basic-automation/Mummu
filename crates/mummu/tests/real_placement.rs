//! Placement on a real mixture and a real card: a trunk (and its experts) that
//! may take only part of the card gives the same answer, follows a room that
//! shrinks and grows between requests, makes room for a long prompt, and
//! gives every byte back.
//!
//! The design's five placement checks (21 Dec 2026), and where each lives:
//! load and unload twice and the card's memory is back within 256 MiB —
//! here, over three cycles, tighter (128 MiB of driver memory, 1 MiB live);
//! a swapped place gives the same scores as a fresh load — here, grown and
//! shrunk against a graph placed straight at the same room, and against the
//! host at every size; an all-host row and a mixed row agree within 1e-3
//! for any set of experts — `nn::moe`'s
//! `a_partly_resident_row_matches_the_reference`, every subset; a longer
//! context leaves fewer experts before the prompt starts —
//! `onboard::place`'s
//! `a_longer_context_leaves_fewer_experts_before_the_prompt_starts`, and the
//! long prompt here; two cards leave no stale copy — `nn::placement`'s
//! `bytes_never_exceed_the_room_whatever_changes`, held against the fake
//! cards' own record at every step. The first two want a real expert file:
//! this test is that run, and it is ignored until a card and a file are
//! there to run it on.
//!
//! ```text
//! MUMMU_OLMOE_GGUF=olmoe-*.gguf cargo test -p mummu --release --features cuda \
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

/// What this process holds on the card. Other programs come and go on it, so
/// what the whole card has in use says nothing here.
#[derive(Clone, Copy, Debug)]
struct Own {
    /// Bytes in live tensors, per the allocator.
    live: u64,
    /// MiB of this process, per the driver: pages nobody uses, kernels and the
    /// driver's own context are in it too.
    driver: u64,
}

impl Own {
    /// Now, with everything unused handed back.
    fn now(card: &Device) -> Self {
        mummu::backend::return_memory(card);
        let transient = mummu::backend::transient_in_use(card).expect("the allocator says");
        let weights = mummu::backend::persistent_memory(card).expect("the allocator says");
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
            .output()
            .expect("nvidia-smi");
        let pid = std::process::id().to_string();
        let driver = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.split_once(", "))
            .find(|(p, _)| *p == pid)
            .and_then(|(_, m)| m.trim().parse().ok())
            .expect("the driver lists this process");
        Self { live: transient + weights, driver }
    }

    /// Was something kept since `was`? A smallest weight is far more than what
    /// the allocator may differ by; the driver's figure has kernels in it.
    fn leaked_since(self, was: Self) -> bool {
        self.live > was.live + (1 << 20) || self.driver > was.driver + 128
    }
}

/// Every CPU busy with somebody else's work, until dropped.
struct Busy(Vec<std::process::Child>);

impl Busy {
    fn new() -> Self {
        let n = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        let spin = || std::process::Command::new("sh").args(["-c", "while :; do :; done"]).spawn().expect("a shell");
        let busy = Self((0..n).map(|_| spin()).collect());
        std::thread::sleep(std::time::Duration::from_millis(300));
        busy
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        for c in &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// What a test saved of a model that is none.
struct Forget(String);

impl Drop for Forget {
    fn drop(&mut self) {
        for f in std::fs::read_dir(mummu::persist::dir()).into_iter().flatten().flatten() {
            if f.file_name().to_string_lossy().contains(&self.0) {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }
}

#[test]
#[ignore = "needs MUMMU_OLMOE_GGUF and a CUDA card"]
fn a_placement_follows_the_room() {
    let Some(path) = std::env::var_os("MUMMU_OLMOE_GGUF").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set MUMMU_OLMOE_GGUF to a local OLMoE GGUF");
        return;
    };
    assert!(path.is_file(), "MUMMU_OLMOE_GGUF is not a file: {}", path.display());
    let (host, card) = (mummu::backend::cpu_device(), mummu::backend::cuda_device());
    let id = mummu::auto::file_id(&path);
    let ids: Vec<u32> = (0..64u32).map(|i| 1000 + i * 37 % 5000).collect();
    // The driver's own context and the kernels stay after the first cycle.
    cycle(&path, &id, &ids, &host, &card, false);
    let first = Own::now(&card);
    cycle(&path, &id, &ids, &host, &card, false);
    let second = Own::now(&card);
    // Under a name nothing is saved for: placed by size on a busy machine,
    // timed once it is quiet.
    let fresh = Forget(format!("room-test-{}", std::process::id()));
    cycle(&path, &fresh.0, &ids, &host, &card, true);
    let busy = Own::now(&card);
    println!("held after each cycle: {first:?}, {second:?}, placed while busy {busy:?}");
    assert!(first.live < 64 << 20, "a model that is gone left {} MiB", first.live >> 20);
    assert!(second.driver <= first.driver + 256, "loaded and unloaded twice, the card's memory is back within 256 MiB: {first:?} -> {second:?}");
    assert!(!second.leaked_since(first), "unloading gave the memory back");
    assert!(!busy.leaked_since(first), "so did a model placed while the machine was busy");

    // The check sees what a leak would leave: one small tensor, a model.
    let was = Own::now(&card);
    let small = burn::tensor::Tensor::<1>::ones([1 << 20], &card);
    assert!(Own::now(&card).leaked_since(was), "4 MiB kept went unseen");
    drop(small);
    assert!(!Own::now(&card).leaked_since(was));
    let mut g = onboard_gguf(&path, &host, Options::default()).unwrap().graph;
    place::place_within(&mut g, &id, &card, 600 << 20).unwrap();
    assert!(Own::now(&card).leaked_since(was), "a model kept went unseen");
    drop(g);
    assert!(!Own::now(&card).leaked_since(was));
}

fn cycle(path: &std::path::Path, id: &str, ids: &[u32], host: &Device, card: &Device, busy: bool) {
    let live = || mummu::backend::persistent_memory(card).expect("the allocator says");
    {
        let mut g = onboard_gguf(path, host, Options::default()).unwrap().graph;
        let want = logits(&g, ids, host);
        assert!(live() < 1 << 20, "loading put nothing on the card");
        let work = busy.then(Busy::new);
        place::place_within(&mut g, id, card, 600 << 20).unwrap();
        assert!(!busy || place::retime_due(&g), "nothing is timed on a busy machine");
        drop(work);
        let small = held(&g);
        assert!(small.2 <= 600 && small.0 + small.1 > 0, "{small:?}");
        let same = |g: &Graph, what: &str| {
            let c = cosine(&logits(g, ids, card), &want);
            println!("{what}: cosine with the host {c:.6}");
            assert!(c > 0.995, "{what}: {c}");
        };
        same(&g, "600 MiB");
        if busy {
            std::thread::sleep(std::time::Duration::from_millis(500));
            // Other programs may still be at work; then it stays as it is.
            println!("timed and placed again: {}", place::retime(&mut g, &|| false));
            same(&g, "timed once quiet");
        }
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
        // A place swapped into gives the scores a fresh load placed
        // straight there gives: another graph, placed at the shrunk room
        // from the start, beside the one that grew and shrank into it.
        {
            let mut fresh = onboard_gguf(path, host, Options::default()).unwrap().graph;
            place::place_within(&mut fresh, id, card, 300 << 20).unwrap();
            held(&fresh);
            let (swapped, loaded) = (logits(&g, ids, card), logits(&fresh, ids, card));
            let c = cosine(&swapped, &loaded);
            println!("swapped against fresh: cosine {c:.6}");
            assert!(c > 0.995, "a swapped place scores as a fresh load: {c}");
        }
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
