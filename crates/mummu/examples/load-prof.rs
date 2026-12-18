//! Load time + peak RSS of one GGUF: `load-prof <gguf> [cpu|cuda]`.
//!
//! Prints `onboard_s`, `tune_s` (auto tune as real use runs it) and the
//! process peak RSS (`VmHWM`) after each, one JSON line.
fn hwm_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .unwrap_or(0)
        / 1024
}
fn main() {
    // Let a sampling profiler (eu-stack) attach under Yama ptrace_scope 1.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0);
    }
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let dev = match a.get(2).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => panic!("device must be cpu or cuda"),
    };
    let t = std::time::Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let onboard_s = t.elapsed().as_secs_f64();
    let rss_onboard = hwm_mib();
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let t = std::time::Instant::now();
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let tune = mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev);
    let tune_s = t.elapsed().as_secs_f64();
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!(
        "{{\"onboard_s\":{onboard_s:.3},\"tune_s\":{tune_s:.3},\"tune_ok\":{},\"rss_onboard_mib\":{rss_onboard},\"rss_peak_mib\":{},\"loadavg\":\"{}\"}}",
        tune.is_ok(),
        hwm_mib(),
        load.split_whitespace().next().unwrap_or("")
    );
}
