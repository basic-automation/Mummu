//! Allocations on the hot path: `alloc-count <gguf> [cpu|cuda] [gen]`.
//!
//! A counting global allocator (this example only — the library and every
//! other binary keep the system allocator untouched) wraps `System`, the
//! graph is auto-tuned exactly as `compete` does, and the real decode
//! driver (`capture::generate_auto`) runs twice (the first request records
//! the decode graph). Reported per steady-state request: allocations and
//! bytes from call to first token (prefill) and per decoded token after it.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
// SAFETY: forwards every call to `System` unchanged; only counts.
static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local!(static IN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
static SITES: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);
/// Sample every 509th allocation's call stack while armed (`trace` argument).
fn sample() {
    if !ARMED.load(Relaxed) || ALLOCS.load(Relaxed) % 509 != 0 {
        return;
    }
    IN.with(|f| {
        if f.get() {
            return;
        }
        f.set(true);
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let key: Vec<&str> = bt
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("at ") && !l.contains("alloc::") && !l.contains("Counting") && !l.contains("backtrace") && !l.contains("alloc_count::sample"))
            .take(6)
            .collect();
        *SITES.lock().unwrap().get_or_insert_with(Default::default).entry(key.join(" <- ")).or_default() += 1;
        f.set(false);
    });
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        sample();
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n as u64, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

fn snap() -> (u64, u64) {
    (ALLOCS.load(Relaxed), BYTES.load(Relaxed))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let dev = match a.get(2).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => panic!("device must be cpu or cuda"),
    };
    let ngen: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev).expect("tune");
    let p = tok.encode("Once upon a time", false).unwrap().get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let trace = a.get(4).is_some_and(|s| s == "trace");
    for run in 0..2 {
        ARMED.store(false, Relaxed);
        let start = snap();
        let mut first = None;
        let mut last = start;
        let mut n = 0usize;
        // Per-token deltas, to show whether the remainder is steady or bursty.
        let mut per: Vec<u64> = Vec::with_capacity(ngen + 1);
        rt.block_on(mummu::capture::generate_auto(&g, &p, ngen + 1, &mummu::decode::SamplerOptions::greedy(), &dev, |_| {
            let s = snap();
            first.get_or_insert(s);
            if run == 1 && trace {
                ARMED.store(true, Relaxed);
            }
            per.push(s.0 - last.0);
            last = s;
            n += 1;
            std::ops::ControlFlow::Continue(())
        }, None))
        .ok();
        ARMED.store(false, Relaxed);
        let end = snap();
        let f = first.unwrap_or(end);
        let dec = n.saturating_sub(1).max(1) as u64;
        per.remove(0);
        let mut sorted = per.clone();
        sorted.sort_unstable();
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
        println!(
            "run {run}: prefill {} tok: {} allocs {} B | decode {} tok: {:.2} allocs/tok {:.0} B/tok (median {med}, max {}) | tail {} allocs",
            p.len(),
            f.0 - start.0,
            f.1 - start.1,
            n.saturating_sub(1),
            (last.0 - f.0) as f64 / dec as f64,
            (last.1 - f.1) as f64 / dec as f64,
            sorted.last().copied().unwrap_or(0),
            end.0 - last.0,
        );
    }
    if let Some(m) = SITES.lock().unwrap().take() {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        for (k, n) in v.into_iter().take(25) {
            println!("{n:6} {k}");
        }
    }
}
