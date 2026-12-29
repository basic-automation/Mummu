//! What Kokoro holds: `heap-live PTH VOICE.f32 IDS.txt`. Live heap bytes and
//! the biggest holders at each phase's peak, by call site.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const BIG: usize = 64 << 10;
struct Track;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
thread_local!(static IN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
type Site = std::sync::Arc<backtrace_lite::Trace>;
mod backtrace_lite {
    pub struct Trace(pub std::backtrace::Backtrace);
}
#[derive(Default)]
struct Book {
    at: HashMap<usize, (usize, Site)>,
    top: Vec<(usize, Site)>,
    top_live: usize,
}
static BOOK: Mutex<Option<Book>> = Mutex::new(None);

fn add(p: *mut u8, n: usize) {
    let live = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(live, Relaxed);
    if n < BIG || IN.with(|f| f.replace(true)) {
        return;
    }
    let t = std::sync::Arc::new(backtrace_lite::Trace(std::backtrace::Backtrace::force_capture()));
    let mut b = BOOK.lock().unwrap();
    let b = b.get_or_insert_with(Book::default);
    b.at.insert(p as usize, (n, t));
    if live > b.top_live + (4 << 20) {
        b.top_live = live;
        b.top = b.at.values().cloned().collect();
    }
    IN.with(|f| f.set(false));
}
fn sub(p: *mut u8, n: usize) {
    LIVE.fetch_sub(n, Relaxed);
    if n < BIG || IN.with(|f| f.replace(true)) {
        return;
    }
    if let Some(b) = BOOK.lock().unwrap().as_mut() {
        b.at.remove(&(p as usize));
    }
    IN.with(|f| f.set(false));
}
// SAFETY: forwards to `System`.
unsafe impl GlobalAlloc for Track {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        add(p, l.size());
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        add(p, l.size());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        sub(p, l.size());
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Track = Track;

fn print(what: &str, v: &[(usize, Site)]) {
    let mut by: HashMap<String, (usize, usize)> = HashMap::new();
    for (n, t) in v {
        let s = t.0.to_string();
        let k: Vec<&str> = s
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("at ") && (l.contains("mummu::") || l.contains("burn_flex::ops")) && !l.contains("heap_live"))
            .take(4)
            .map(|l| l.split_once(": ").map_or(l, |x| x.1))
            .collect();
        let e = by.entry(k.join(" <- ")).or_default();
        *e = (e.0 + n, e.1 + 1);
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    println!("-- {what}");
    for (k, (n, c)) in v.iter().take(16) {
        println!("{:7.1} MiB {c:5}x {k}", *n as f64 / 1048576.0);
    }
}
fn rss() -> String {
    std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|l| l.starts_with("VmHWM") || l.starts_with("RssAnon") || l.starts_with("RssFile")).map(|l| l.split_whitespace().take(2).collect::<Vec<_>>().join("")).collect::<Vec<_>>().join(" ")
}
fn phase(name: &str) {
    IN.with(|f| f.set(true));
    let (live, peak) = (LIVE.load(Relaxed), PEAK.load(Relaxed));
    println!("== {name}: live {} MiB, peak {} MiB, {}", live >> 20, peak >> 20, rss());
    let mut g = BOOK.lock().unwrap();
    let b = g.get_or_insert_with(Book::default);
    let top = std::mem::take(&mut b.top);
    let now: Vec<_> = b.at.values().cloned().collect();
    b.top_live = 0;
    drop(g);
    print("at the peak", &top);
    print("now", &now);
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    IN.with(|f| f.set(false));
}
fn main() {
    use mummu::models::kokoro::{Kokoro, read_voice};
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "lm" {
        let dev = mummu::backend::cpu_device();
        let path = std::path::PathBuf::from(&a[2]);
        let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
        phase("load");
        let tok = ob.tokenizer.expect("tokenizer");
        let p = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        rt.block_on(mummu::capture::generate_auto(&ob.graph, &p, 32, &mummu::decode::SamplerOptions::greedy(), &dev, |_| std::ops::ControlFlow::Continue(()), None)).ok();
        phase("answer");
        return;
    }
    let path = std::path::Path::new(&a[1]);
    std::thread::spawn(|| {
        IN.with(|f| f.set(true));
        let t = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            eprintln!("@{:.0} live {} MiB {}", t.elapsed().as_secs_f64(), LIVE.load(Relaxed) >> 20, rss());
        }
    });
    let m = mummu::init::tuning_first(|| Kokoro::load(path, &mummu::backend::cpu_device())).expect("load");
    phase("load");
    let v = read_voice(std::path::Path::new(&a[2])).expect("voice");
    for (i, l) in std::fs::read_to_string(&a[3]).unwrap().lines().enumerate() {
        let ids: Vec<u32> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
        let s = m.synth(&ids, Kokoro::style_row(&v, ids.len()), 1.0, Some(0)).unwrap();
        phase(&format!("sentence {i}, {} samples", s.pcm.len()));
    }
}
