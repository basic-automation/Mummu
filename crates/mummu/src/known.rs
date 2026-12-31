//! **Known tunes**: what [`crate::auto`] settled on for a model, kept with the
//! model, for every kind of hardware it was tuned on.
//!
//! One small JSON file per model, kept up to date as races finish: `tunes.json`
//! inside a `.mummu` pack, `<weights>.tunes.json` beside weights in Mummu's own
//! models folder, in the cache directory for weights anywhere else. One that
//! somebody put beside those is read, but Mummu leaves no files in other
//! programs' folders, and never touches the weights. An app ships one with
//! [`import`], made with [`export`] on the device it is for.
//!
//! A load starts from the first of these there is:
//! 1. what this machine's own cache holds: used, final;
//! 2. an entry for exactly this hardware: used, and checked once when idle
//!    (the picks judged and timed together, not raced);
//! 3. the entry for the nearest similar hardware (same core types and
//!    instruction sets; for the card the same family too): used until
//!    everything has been raced here, each race starting at its settings;
//! 4. nothing: safe defaults, as before.
//!
//! The file is not trusted. Every value is checked for its form and range, an
//! entry carries a checksum, and a setting that can change answers is only
//! taken with the loss it was measured to have, for these weights, by this
//! version's judge. Whatever does not pass is left out. The file names
//! hardware, nothing about whose it is.
//!
//! A file an app hands over itself may also hold compiled kernels for a card
//! ([`import_with_kernels`]); a release ships such files beside its binary
//! and takes them all up at startup ([`import_shipped`]), so an update's
//! changed kernels are not compiled and raced again on the first sentence.

mod kernels;
pub use kernels::{export_with_kernels, import_shipped, import_with_kernels};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, OnceLock, PoisonError};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::auto::KNOBS_KEY;

const FORMAT: &str = "mummu-tunes";
const VERSION: u32 = 1;
/// More than any real file has: a larger one is not read.
const MAX_BYTES: u64 = 64 << 20;
const MAX_MACHINES: usize = 256;
const MAX_TUNES: usize = 8192;

/// What a borrowed knob entry says about where it is from
/// ([`crate::auto`] clears it once it has checked or raced it).
pub(crate) const EXACT: &str = "exact";
pub(crate) const SIMILAR: &str = "similar";

/// The hash [`std::collections::hash_map::DefaultHasher`] has had so far
/// (SipHash-1-3, keys zero), which the standard library does not promise to
/// keep. Saved keys are made with this one, so they outlive a new compiler.
#[must_use]
pub(crate) fn stable_hash(parts: &[&[u8]]) -> u64 {
    const fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[2] = v[2].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[1]);
        v[0] = v[0].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].rotate_left(32);
    }
    let mut v = [0x736f_6d65_7073_6575u64, 0x646f_7261_6e64_6f6d, 0x6c79_6765_6e65_7261, 0x7465_6462_7974_6573];
    let mut word = |w: u64| {
        v[3] ^= w;
        round(&mut v);
        v[0] ^= w;
    };
    let (mut tail, mut n, mut len) = ([0u8; 8], 0usize, 0u64);
    for &b in parts.iter().copied().flatten() {
        tail[n] = b;
        n += 1;
        len += 1;
        if n == 8 {
            word(u64::from_le_bytes(tail));
            (tail, n) = ([0; 8], 0);
        }
    }
    tail[7] = (len & 0xff) as u8;
    word(u64::from_le_bytes(tail));
    v[2] ^= 0xff;
    for _ in 0..3 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// What a tune depends on of a machine. Types of hardware only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Hardware {
    arch: String,
    /// Core types: vendor and family/model, or implementer and part.
    core_types: Vec<String>,
    /// As the processor calls itself.
    processors: Vec<String>,
    cores: usize,
    /// CPU numbers, the fastest first.
    fastest_first: Vec<usize>,
    instruction_sets: Vec<String>,
    gpus: Vec<String>,
}

/// CPUs in a kernel list such as `0-3,8`.
fn cpu_list(s: &str) -> Vec<usize> {
    let range = |r: &str| -> Option<std::ops::RangeInclusive<usize>> {
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        Some(a.trim().parse().ok()?..=b.trim().parse().ok().filter(|b| *b < 4096)?)
    };
    s.trim().split(',').filter_map(range).flatten().collect()
}

impl Hardware {
    /// This machine's, whatever part of it the process may use right now.
    fn mine() -> &'static Self {
        static MINE: OnceLock<Hardware> = OnceLock::new();
        MINE.get_or_init(|| {
            let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let (core_types, processors) = Self::cores_of(&cpuinfo);
            #[cfg(target_vendor = "apple")]
            let (core_types, processors) = crate::apple::processor().map_or((core_types, processors), |(t, p)| (t, vec![p]));
            let present = std::fs::read_to_string("/sys/devices/system/cpu/present").map(|s| cpu_list(&s).len());
            Self {
                arch: std::env::consts::ARCH.into(),
                core_types,
                processors,
                cores: present.ok().filter(|n| *n > 0).unwrap_or_else(|| std::thread::available_parallelism().map_or(0, std::num::NonZero::get)),
                fastest_first: crate::backend::all_cpus_ranked(),
                instruction_sets: instruction_sets(),
                gpus: Vec::new(),
            }
        })
    }

    /// With its cards, which take a moment to list.
    fn with_cards() -> Self {
        let gpus = crate::backend::inventory().gpus.iter().map(|g| g.name.clone()).collect();
        Self { gpus, ..Self::mine().clone() }
    }

    /// Core types and processor names in a `/proc/cpuinfo`, each once.
    fn cores_of(cpuinfo: &str) -> (Vec<String>, Vec<String>) {
        let (mut types, mut names) = (Vec::new(), Vec::new());
        for cpu in cpuinfo.split("\n\n") {
            let field = |k: &str| cpu.lines().filter_map(|l| l.split_once(':')).find(|(n, _)| n.trim() == k).map(|(_, v)| v.trim());
            types.extend(match (field("vendor_id"), field("CPU part")) {
                (Some(v), _) => Some(format!("{v} {}/{}", field("cpu family").unwrap_or("?"), field("model").unwrap_or("?"))),
                (None, Some(p)) => Some(format!("{}/{p}", field("CPU implementer").unwrap_or("?"))),
                _ => None,
            });
            names.extend(field("model name").or_else(|| field("Hardware")).map(String::from));
        }
        for v in [&mut types, &mut names] {
            v.sort_unstable();
            v.dedup();
        }
        (types, names)
    }

    /// The key of whatever is timed on its processor.
    fn fingerprint(&self) -> String {
        let text = format!("{}|{:?}|{:?}|{}|{:?}|{:?}", self.arch, self.core_types, self.processors, self.cores, self.fastest_first, self.instruction_sets);
        format!("{:016x}", stable_hash(&[text.as_bytes()]))
    }

    fn same_processor(&self, o: &Self) -> bool {
        // One that says nothing of itself is like none.
        !self.core_types.is_empty() && self.fingerprint() == o.fingerprint()
    }

    /// How far another machine of the same core types and instruction sets is
    /// from this one; `None`: it is of another kind.
    fn distance(&self, o: &Self) -> Option<usize> {
        let alike = !self.core_types.is_empty() && self.arch == o.arch && self.core_types == o.core_types && self.instruction_sets == o.instruction_sets;
        alike.then(|| 4 * self.cores.abs_diff(o.cores) + 2 * usize::from(self.processors != o.processors) + usize::from(self.gpus != o.gpus))
    }

    /// Are the first cards of the same family (`RTX 4070` and `RTX 4080`)?
    fn similar_card(&self, o: &Self) -> bool {
        let family = |h: &Self| h.gpus.first().and_then(|g| card_family(g));
        family(self).is_some_and(|f| family(o) == Some(f))
    }
}

/// `NVIDIA GeForce RTX 4070 Ti` is an `NVIDIA GEFORCE RTX 40`.
fn card_family(name: &str) -> Option<String> {
    let upper = name.to_uppercase();
    let mut out = Vec::new();
    for w in upper.split_whitespace() {
        let digits = w.chars().filter(char::is_ascii_digit).count();
        if digits >= 3 {
            let mut keep = digits - 2;
            out.push(w.chars().take_while(|c| !c.is_ascii_digit() || { keep = keep.wrapping_sub(1); keep != usize::MAX }).collect());
            return Some(out.join(" "));
        }
        out.push(w.to_string());
    }
    None
}

/// The instruction sets a kernel of Mummu is chosen by.
fn instruction_sets() -> Vec<String> {
    let mut v: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! has { ($($f:tt),*) => { $(if std::is_x86_feature_detected!($f) { v.push($f); })* } }
        has!("avx2", "avx512bw", "avx512dq", "avx512f", "avx512vl", "avx512vnni", "f16c", "fma");
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! has { ($($f:tt),*) => { $(if std::arch::is_aarch64_feature_detected!($f) { v.push($f); })* } }
        has!("dotprod", "fp16", "i8mm", "sve", "sve2");
    }
    v.sort_unstable();
    v.into_iter().map(String::from).collect()
}

/// This machine's processor as a key.
pub(crate) fn cpu_key() -> &'static str {
    static KEY: OnceLock<String> = OnceLock::new();
    KEY.get_or_init(|| Hardware::mine().fingerprint())
}

/// The CPUs that are on and that this process may not use now: Android gives
/// an app fewer of them in the background than on the screen. Threads raced
/// meanwhile are not this machine's.
pub(crate) fn restricted() -> bool {
    #[cfg(test)]
    {
        RESTRICTED.get()
    }
    #[cfg(not(test))]
    {
        let mine = crate::backend::process_cpus();
        !mine.is_empty() && std::fs::read_to_string("/sys/devices/system/cpu/online").is_ok_and(|on| cpu_list(&on).iter().any(|c| !mine.contains(c)))
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static RESTRICTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The keys this machine's processor had before [`cpu_key`], best first: they
/// also said how many CPUs the process could use at the time, so one phone had
/// several.
fn old_cpu_keys() -> Vec<String> {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let of = |n| old_cpu_key(&cpuinfo, &Hardware::mine().fastest_first, n);
    (1..=Hardware::mine().cores).rev().map(of).collect()
}

fn old_cpu_key(cpuinfo: &str, ranked: &[usize], usable: usize) -> String {
    let word = |n: usize| (n as u64).to_le_bytes();
    let lines: Vec<&str> = cpuinfo.lines().filter(|l| l.starts_with("model name") || l.starts_with("CPU part") || l.starts_with("Hardware")).collect();
    let mut b = word(lines.len()).to_vec();
    for l in lines {
        b.extend(l.as_bytes());
        b.push(0xff);
    }
    b.extend(word(ranked.len()));
    ranked.iter().for_each(|&c| b.extend(word(c)));
    b.extend(word(usable));
    format!("{:016x}", stable_hash(&[&b]))
}

/// Everything in the cache `dir` that was saved under one of [`old_cpu_keys`]
/// gets a copy under the new one, once. The old files stay: another build may
/// read them.
pub(crate) fn carry_over(dir: &Path) {
    let new = cpu_key();
    let done = dir.join(format!("hardware-key-{new}"));
    if done.exists() {
        return;
    }
    let Ok(all) = std::fs::read_dir(dir) else { return };
    let old = old_cpu_keys();
    let mut found: Vec<(usize, String, String)> = all
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| !n.contains("-partial"))
        .filter_map(|n| old.iter().position(|k| n.contains(k.as_str())).map(|i| (i, n.replace(&old[i], new), n)))
        .collect();
    // The one timed on the most CPUs wins.
    found.sort();
    for (i, to, from) in found {
        let (from, to) = (dir.join(from), dir.join(&to));
        if to.exists() {
            continue;
        }
        if i == 0 {
            if std::fs::hard_link(&from, &to).is_err() {
                let _ = std::fs::copy(&from, &to);
            }
        } else if let (Ok(v), Some(name)) = (std::fs::read_to_string(&from), to.file_name().and_then(|n| n.to_str())) {
            // Not timed on all of them.
            let v = if DRAFTS.iter().chain(&["knobs-", "threads-"]).any(|p| name.starts_with(p)) { provisional(&v, false) } else { v };
            let _ = std::fs::write(&to, v);
        }
    }
    let _ = std::fs::write(done, "");
}

/// Plain values that end in a mark when they are to be raced again.
const DRAFTS: [&str; 6] = ["decode-team-", "draft-steps-", "kv-cache-", "prompt-batch-", "prompt-piece-", "specdec-"];

/// `v`, to be used until it has been raced here. `near`: the race may start
/// from it.
fn provisional(v: &str, near: bool) -> String {
    if let Ok(Value::Object(mut o)) = serde_json::from_str(v) {
        o.insert("busy".into(), true.into());
        if near {
            o.insert("from".into(), SIMILAR.into());
        }
        return Value::Object(o).to_string();
    }
    let mut v = v.trim().to_string();
    for w in ["busy", "near"].into_iter().take(1 + usize::from(near)) {
        if !v.split_whitespace().any(|x| x == w) {
            v = format!("{v} {w}");
        }
    }
    v
}

// ---------------------------------------------------------------- the entries

/// What may be kept with a model, by the key it is saved under.
#[derive(Debug, Clone, Copy)]
struct Kind {
    /// Timed on the card.
    card: bool,
    /// Of use on similar hardware too.
    near: bool,
    /// Does this value have the right form and range?
    sound: fn(&str) -> bool,
}

const MODEL: &str = "{weights}";
const CPU: &str = "{cpu}";
const MACHINE: &str = "{machine}";

/// The kind of the key `t`, whose weights and hardware are placeholders.
/// What is not listed stays on its machine: what depends on the memory that
/// happened to be free (placement), what refreshes itself while it runs, the
/// ledger (the choices enter their losses as they are put on), and the words a
/// model has read and written (`specvocab`), which are nobody else's business.
fn kind(t: &str) -> Option<Kind> {
    let host = |near, sound| Some(Kind { card: false, near, sound });
    let card = |near, sound| Some(Kind { card: true, near, sound });
    if let Some((head, tail)) = t.split_once(MODEL) {
        if head.contains(CPU) || head.contains(MACHINE) {
            let on_host = head.contains("-DeviceFlex");
            return (head.starts_with("specdec-") && head.ends_with("-accept-") && tail.is_empty()).then_some(Kind { card: !on_host, near: true, sound: accept });
        }
        return match (head, tail) {
            (h, "-{cpu}") if h.strip_prefix(KNOBS_KEY).is_some_and(|r| r.starts_with('-')) => host(true, knobs),
            (h, "-card-{cpu}") if h.strip_prefix(KNOBS_KEY).is_some_and(|r| r.starts_with('-')) => card(true, knobs),
            (h, "-{cpu}") if h.starts_with("calib-") => host(true, calib),
            (h, "-{cpu}") if h.starts_with("threads-") => host(true, |v| words(v, |n| (1..=4096).contains(&n), &["busy", "normal"])),
            (h, "-{cpu}") if h.starts_with("decode-team-") => host(true, |v| words(v, |n| n <= 4096, &["busy"])),
            (h, "-{cpu}") if h.starts_with("draft-steps-") => host(true, |v| words(v, |n| (1..=4096).contains(&n), &["busy", "team", "idle"])),
            (h, "-{cpu}") if h.starts_with("kv-cache-") => host(true, kv_cache),
            (h, t) if h.starts_with("prompt-batch-") && t.ends_with("-host-{cpu}") => host(true, |v| words(v, |n| (1..=1 << 20).contains(&n), &["busy"])),
            (h, t) if h.starts_with("prompt-piece-") && t.ends_with(MACHINE) => card(true, |v| words(v, |n| (1..=1 << 20).contains(&n), &["busy"])),
            (h, t) if h.starts_with("onboard-static-") && t.ends_with(MACHINE) => card(false, |v| v == "0" || v.strip_prefix("1 ").is_some_and(loss)),
            // Not timed at all: how the layers were cut, for any hardware.
            (h, t) if h.starts_with("onboard-blocks-") && t.starts_with("-c") => host(true, permutation),
            _ => None,
        };
    }
    // Verdicts on a shape, whatever the weights: the same hardware's only, a
    // kernel as exact here may not be there.
    let few = |v: &str| words(v, |n| n <= 4096, &[]);
    if t.starts_with("specdec-") && t.ends_with("{cpu}-lazyhead") {
        return Some(Kind { card: !t.contains("-DeviceFlex"), near: true, sound: |v| words(v, |n| n <= 1, &["busy"]) });
    }
    if t.starts_with("host-attn-") && t.contains(CPU) {
        return host(false, |v| matches!(v.trim(), "0" | "1"));
    }
    if t.starts_with("kq-route-") && t.contains(MACHINE) {
        return Some(Kind { card: !t.contains("-Device_Flex"), near: false, sound: few });
    }
    None
}

/// `<number>` and then only `may`.
fn words(v: &str, ok: impl Fn(usize) -> bool, may: &[&str]) -> bool {
    let mut it = v.split_whitespace();
    it.next().and_then(|n| n.parse().ok()).is_some_and(ok) && it.all(|w| may.contains(&w))
}

/// A measured loss inside the budget.
fn loss(v: &str) -> bool {
    v.trim().parse::<f64>().is_ok_and(within)
}

fn within(l: f64) -> bool {
    (0.0..=crate::auto::QUALITY_BUDGET + 1e-7).contains(&l)
}

fn accept(v: &str) -> bool {
    let w: Vec<&str> = v.split_whitespace().collect();
    matches!(w[..], [s, l] | [s, l, "busy"] if s.parse::<usize>().is_ok_and(|s| s < crate::spec::ACCEPT_STEPS.len()) && loss(l))
}

fn kv_cache(v: &str) -> bool {
    let w: Vec<&str> = v.split_whitespace().collect();
    matches!(w[..], [n, l] | [n, l, "busy"] if n.parse::<usize>().is_ok_and(|n| n <= 1 << 24 || n == usize::MAX) && loss(l))
}

fn permutation(v: &str) -> bool {
    let Ok(p) = serde_json::from_str::<Vec<usize>>(v) else { return false };
    let mut seen = vec![false; p.len()];
    p.len() <= 1 << 20 && p.iter().all(|&i| seen.get_mut(i).is_some_and(|s| !std::mem::replace(s, true)))
}

/// Knob picks; lossy ones only with what they were judged to lose together.
fn knobs(v: &str) -> bool {
    let Ok(o) = serde_json::from_str::<Value>(v) else { return false };
    let Some(picks) = o["picks"].as_array().filter(|p| p.len() <= 256) else { return false };
    let setting = |p: &Value| p[0].as_str().is_some_and(|n| n.len() <= 100).then(|| p[1].as_u64().filter(|s| *s < 256)).flatten();
    let Some(picks) = picks.iter().map(setting).collect::<Option<Vec<u64>>>() else { return false };
    let judged = match (o["loss"].as_f64(), o["distance"].as_f64()) {
        (Some(l), _) => within(l),
        (None, Some(d)) => (0.0..=1.0).contains(&d),
        (None, None) => false,
    };
    o["busy"].is_boolean() && (o["state"].is_null() || o["state"].is_string()) && (judged || picks.iter().all(|s| *s == 0))
}

/// Which parts run in int8, with the ranges they were calibrated to and what
/// that was judged to lose.
fn calib(v: &str) -> bool {
    let Ok(o) = serde_json::from_str::<Value>(v) else { return false };
    let (Some(amax), Some(on)) = (o["amax"].as_array(), o["on"].as_array()) else { return false };
    let range = |a: &Value| a.is_null() || a.as_array().is_some_and(|a| a.iter().all(|x| x.as_f64().is_some_and(|x| (0.0..1e30).contains(&x))));
    amax.len() == on.len()
        && amax.iter().all(range)
        && on.iter().all(Value::is_boolean)
        && (on.iter().all(|b| *b == false) || o["distance"].as_f64().is_some_and(|d| (0.0..=1.0).contains(&d)))
}

/// Borrowed and not yet checked or raced here, or timed where a guess had put
/// the weights: not this machine's result.
fn borrowed(v: &str) -> bool {
    let said = |o: &Value, k: &str| o[k].as_str().is_some_and(|f| !f.is_empty());
    v.split_whitespace().any(|w| w == "near") || serde_json::from_str::<Value>(v).is_ok_and(|o| said(&o, "from") || said(&o, "guess"))
}

// ------------------------------------------------------------------- the file

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Entry {
    hardware: Hardware,
    /// Whose judgement the losses in it are.
    judge: String,
    tunes: BTreeMap<String, String>,
    /// Over all of the above: a damaged entry is left out.
    check: String,
    /// For its card ([`kernels`]); has a check of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kernels: Option<kernels::Kernels>,
}

impl Entry {
    fn new(weights: &str, hardware: Hardware, tunes: BTreeMap<String, String>) -> Self {
        let mut e = Self { hardware, judge: KNOBS_KEY.into(), tunes, check: String::new(), kernels: None };
        e.check = e.sum(weights);
        e
    }

    fn sum(&self, weights: &str) -> String {
        let text = serde_json::to_vec(&(weights, &self.hardware, &self.judge, &self.tunes)).unwrap_or_default();
        format!("{:016x}", stable_hash(&[&text]))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Bundle {
    format: String,
    version: u32,
    /// [`crate::auto::file_id`] of the weights.
    weights: String,
    machines: Vec<Entry>,
}

impl Bundle {
    fn new(weights: &str) -> Self {
        Self { format: FORMAT.into(), version: VERSION, weights: weights.into(), machines: Vec::new() }
    }

    /// The file's entries that are whole, or why there are none.
    fn parse(text: &str) -> Result<Self, String> {
        let mut b: Self = serde_json::from_str(text).map_err(|e| format!("not a file of known tunes: {e}"))?;
        if b.format != FORMAT || b.version != VERSION {
            return Err(format!("known tunes of another format ({} {})", b.format, b.version));
        }
        if b.weights.len() != 16 || !b.weights.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("known tunes of no weights".into());
        }
        let weights = b.weights.clone();
        b.machines.truncate(MAX_MACHINES);
        b.machines.retain(|e| e.tunes.len() <= MAX_TUNES && e.check == e.sum(&weights));
        Ok(b)
    }

    fn read(path: &Path) -> Option<Self> {
        let len = std::fs::metadata(path).ok()?.len();
        (len <= MAX_BYTES).then(|| std::fs::read_to_string(path).ok())?.and_then(|t| Self::parse(&t).ok())
    }

    fn text(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// What a model starts from on this machine ([`import`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// It was tuned here before; nothing was taken.
    Own,
    /// Tuned on exactly this hardware: checked once, when idle.
    Exact,
    /// Tuned on similar hardware: used until it has been raced here, from
    /// those settings on.
    Similar,
    /// Nothing in the file is for a machine like this one.
    Nothing,
}

/// This machine as its keys and entries name it.
struct Here {
    hardware: Hardware,
    cpu: String,
    machine: String,
}

impl Here {
    fn new() -> Self {
        Self { hardware: Hardware::with_cards(), cpu: cpu_key().into(), machine: crate::persist::name_of(crate::persist::machine_fingerprint()) }
    }

    fn template(&self, name: &str, weights: &str) -> String {
        name.replace(weights, MODEL).replace(&self.machine, MACHINE).replace(&self.cpu, CPU)
    }

    fn key(&self, template: &str, weights: &str) -> String {
        template.replace(MODEL, weights).replace(MACHINE, &self.machine).replace(CPU, &self.cpu)
    }

    /// What the cache holds for `weights`, and the verdicts on shapes this
    /// process has met, less what was borrowed.
    fn own(&self, weights: &str) -> BTreeMap<String, String> {
        let names = std::fs::read_dir(crate::persist::dir()).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok());
        let met = MET.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let mut all: BTreeMap<String, String> = BTreeMap::new();
        for name in names.filter(|n| n.contains(weights)).chain(met) {
            let t = self.template(&name, weights);
            if let Some(k) = kind(&t)
                && let Some(v) = crate::persist::peek(&name)
                && (k.sound)(&v)
            {
                all.insert(t, v);
            }
        }
        // Of the versions of one key, the last.
        let newest: HashMap<String, (u64, String)> = all.keys().fold(HashMap::new(), |mut m, t| {
            let (plain, v) = versioned(t);
            let best = m.entry(plain).or_insert((v, t.clone()));
            if v > best.0 {
                *best = (v, t.clone());
            }
            m
        });
        all.retain(|t, _| newest.values().any(|(_, n)| n == t));
        // A side whose picks are borrowed is not this machine's result.
        let own = |card| all.iter().any(|(t, v)| t.starts_with(KNOBS_KEY) && kind(t).is_some_and(|k| k.card == card) && !borrowed(v));
        let sides = [own(false), own(true)];
        all.retain(|t, v| kind(t).is_some_and(|k| sides[usize::from(k.card)]) && !borrowed(v));
        all
    }

    /// Put what `b` has for this machine in the cache.
    fn take(&self, b: &Bundle) -> Start {
        let tuned = |card| {
            let names = std::fs::read_dir(crate::persist::dir()).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok());
            names.filter(|n| n.starts_with(KNOBS_KEY) && n.contains(&b.weights)).any(|n| kind(&self.template(&n, &b.weights)).is_some_and(|k| k.card == card))
        };
        let own = [tuned(false), tuned(true)];
        let mut start = if own[0] || own[1] { Start::Own } else { Start::Nothing };
        let picks = |e: &Entry, card: bool| e.tunes.iter().any(|(t, v)| t.starts_with(KNOBS_KEY) && kind(t).is_some_and(|k| k.card == card && (k.sound)(v)));
        for card in [false, true].into_iter().filter(|c| !own[usize::from(*c)]) {
            let from = || b.machines.iter().filter(|e| e.judge == KNOBS_KEY && picks(e, card));
            let exact = from().find(|e| e.hardware.same_processor(&self.hardware) && (!card || e.hardware.gpus == self.hardware.gpus));
            let near = || from().filter(|e| !card || e.hardware.similar_card(&self.hardware)).filter_map(|e| Some((self.hardware.distance(&e.hardware)?, e))).min_by_key(|(d, _)| *d).map(|(_, e)| e);
            let Some(e) = exact.or_else(near) else { continue };
            for (t, v) in &e.tunes {
                let Some(k) = kind(t).filter(|k| k.card == card && (k.near || exact.is_some()) && (k.sound)(v)) else { continue };
                let v = match exact {
                    // How the layers are cut is not raced.
                    _ if (t.starts_with("onboard-blocks-") || t.starts_with("calib-")) => v.clone(),
                    Some(_) if t.starts_with(KNOBS_KEY) => to_check(v),
                    Some(_) => v.clone(),
                    None => provisional(v, t.starts_with(KNOBS_KEY) || t.starts_with("threads-")),
                };
                debug_assert!(k.card == card);
                let key = self.key(t, &b.weights);
                if crate::persist::peek(&key).is_none() {
                    crate::persist::note(&key, &v);
                }
            }
            let this = if exact.is_some() { Start::Exact } else { Start::Similar };
            if start != Start::Exact {
                start = this;
            }
        }
        if crate::auto::trace_on() && start != Start::Nothing {
            eprintln!("mummu::known: {} starts from {start:?}", b.weights);
        }
        start
    }
}

/// Knob picks `v` of the same hardware, to be checked once.
fn to_check(v: &str) -> String {
    let Ok(Value::Object(mut o)) = serde_json::from_str(v) else { return v.into() };
    o.insert("from".into(), EXACT.into());
    Value::Object(o).to_string()
}

/// `t` without the version in it, and that.
fn versioned(t: &str) -> (String, u64) {
    let mut version = 0;
    let of = |w: &str| w.strip_prefix('v').and_then(|n| n.parse::<u64>().ok());
    let plain: Vec<&str> = t
        .split('-')
        .map(|w| of(w).map_or(w, |n| {
            version = n;
            "v"
        }))
        .collect();
    (plain.join("-"), version)
}

/// Verdicts on shapes this process has read or raced.
static MET: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Mutex::default);
/// The weights this process has seen, and their files.
static SEEN: LazyLock<Mutex<HashMap<String, PathBuf>>> = LazyLock::new(Mutex::default);

/// The key `name` was read or, `written`, changed ([`crate::persist`]).
pub(crate) fn met(name: &str, written: bool) {
    if ["host-attn-", "kq-route-"].iter().any(|p| name.starts_with(p)) || name.starts_with("specdec-") && name.ends_with("-lazyhead") {
        let mut m = MET.lock().unwrap_or_else(PoisonError::into_inner);
        if m.len() < MAX_TUNES / 2 && !m.contains(name) {
            m.insert(name.into());
        }
    }
    if !written || name.contains("-partial") {
        return;
    }
    let of = SEEN.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(id, _)| name.contains(id.as_str())).map(|(id, p)| (id.clone(), p.clone()));
    if let Some((id, path)) = of {
        let here = Here::new();
        if kind(&here.template(name, &id)).is_some() {
            save(&here, &id, &path);
        }
    }
}

/// The files the known tunes of some weights may be in, the best first.
struct Places {
    read: Vec<PathBuf>,
    /// The first of these that can be written is.
    write: Vec<PathBuf>,
}

impl Places {
    fn of(path: &Path, id: &str) -> Self {
        // A cache directory named for this run is all it uses: what a
        // benchmark tunes there is neither helped by the model's folder nor
        // kept in it.
        let cache = crate::persist::dir().join(format!("tunes-{id}.json"));
        if crate::persist::apart() {
            return Self { read: vec![cache.clone()], write: vec![cache] };
        }
        Self::among(path, cache, &crate::persist::models_dir())
    }

    /// A file beside any model is read. It is written there only in a pack or
    /// in `models`, Mummu's own folder: anywhere else is another program's or
    /// the user's, and theirs to put it in ([`export`]).
    fn among(path: &Path, cache: PathBuf, models: &Path) -> Self {
        let beside = path.file_name().map(|n| path.with_file_name(format!("{}.tunes.json", n.to_string_lossy())));
        // By where the folder really is, not by what it is called.
        let real = |p: &Path| p.canonicalize().ok();
        let ours = path.parent().and_then(real).zip(real(models)).is_some_and(|(folder, models)| folder.starts_with(models));
        let own = beside.clone().filter(|_| ours);
        let write: Vec<PathBuf> = own.into_iter().chain([cache]).collect();
        let read = write.iter().cloned().chain(beside.filter(|_| !ours)).collect();
        Self { read, write }
    }

    /// What all of them know of `id`; of two entries for one machine the first.
    fn gather(&self, id: &str) -> Bundle {
        let mut all = Bundle::new(id);
        for e in self.read.iter().filter_map(|p| Bundle::read(p)).filter(|b| b.weights == id).flat_map(|b| b.machines) {
            if !all.machines.iter().any(|h| h.hardware == e.hardware && h.judge == e.judge) {
                all.machines.push(e);
            }
        }
        all
    }

    fn put(&self, text: &str) {
        // Written already, by an earlier run or race.
        if !self.write.iter().find(|p| p.exists()).is_some_and(|p| std::fs::read_to_string(p).is_ok_and(|t| t == text)) {
            let _ = self.write.iter().any(|p| write_whole(p, text));
        }
    }
}

/// Keep what this machine has settled on for `id`, beside what is there for
/// others. Gives all of it.
fn save(here: &Here, id: &str, path: &Path) -> Bundle {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let places = Places::of(path, id);
    let mut b = places.gather(id);
    let mut mine = here.own(id);
    if !mine.keys().any(|t| t.starts_with(KNOBS_KEY)) {
        return b;
    }
    for e in b.machines.extract_if(.., |e| e.hardware == here.hardware) {
        // Shapes an earlier run met.
        for (t, v) in e.tunes {
            if !t.contains(MODEL) && kind(&t).is_some_and(|k| (k.sound)(&v)) {
                mine.entry(t).or_insert(v);
            }
        }
    }
    b.machines.insert(0, Entry::new(id, here.hardware.clone(), mine));
    places.put(&b.text());
    b
}

fn write_whole(p: &Path, text: &str) -> bool {
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    let done = std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, p).is_ok();
    if !done {
        let _ = std::fs::remove_file(&tmp);
    }
    done
}

/// The weights at `path` are `id`: from here on their tunes are kept with
/// them, and what is known of them already is taken up. Every loader asks for
/// the id before it tunes ([`crate::auto::file_id`]), so no model has to do
/// anything for it.
pub(crate) fn seen(path: &Path, id: &str) {
    if SEEN.lock().unwrap_or_else(PoisonError::into_inner).insert(id.into(), path.into()).is_some() {
        return;
    }
    let here = Here::new();
    let start = here.take(&Places::of(path, id).gather(id));
    if matches!(start, Start::Own | Start::Nothing) {
        save(&here, id, path);
    }
}

/// The known tunes of the weights at `path`, this machine's included, to ship
/// with an app ([`import`]). `None`: there are none.
#[must_use]
pub fn export(path: &Path) -> Option<String> {
    let id = crate::auto::file_id(path);
    let b = save(&Here::new(), &id, path);
    (!b.machines.is_empty()).then(|| b.text())
}

/// Take up the tunes in `text` (what [`export`] gave, on whatever machine),
/// before the model they are for is loaded. Says what that model starts from
/// here. Tunes this machine made itself are never replaced.
///
/// # Errors
/// It is not a file of known tunes.
pub fn import(text: &str) -> Result<Start, String> {
    if text.len() as u64 > MAX_BYTES {
        return Err("too large for a file of known tunes".into());
    }
    let b = Bundle::parse(text)?;
    Ok(Here::new().take(&b))
}

/// Check a file of known tunes without taking anything up: how many
/// machines' entries in it are whole (format, version, weights id and
/// per-entry checksum all pass — the same gate [`import`] applies).
/// For verifying an export on the machine that made it, or in a release
/// pipeline, before it ships to the desktop, Mac or phone it is for:
/// a file that validates here and names that hardware is taken up there
/// as [`Start::Exact`] or [`Start::Similar`], never silently dropped
/// for damage nobody looked for.
///
/// # Errors
/// It is not a file of known tunes, or it is too large to be one.
pub fn validate(text: &str) -> Result<usize, String> {
    if text.len() as u64 > MAX_BYTES {
        return Err("too large for a file of known tunes".into());
    }
    Ok(Bundle::parse(text)?.machines.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(cores: usize, gpu: &str) -> Hardware {
        Hardware {
            arch: "aarch64".into(),
            core_types: vec!["0x41/0xd80".into(), "0x41/0xd81".into()],
            processors: vec!["Tensor".into()],
            cores,
            fastest_first: (0..cores).rev().collect(),
            instruction_sets: vec!["dotprod".into(), "i8mm".into()],
            gpus: vec![gpu.into()],
        }
    }

    fn here(h: Hardware) -> Here {
        Here { cpu: h.fingerprint(), machine: format!("{}-card", h.fingerprint()), hardware: h }
    }

    fn picks(setting: u64, loss: &str) -> String {
        format!("{{\"state\":null,\"picks\":[[\"k\",{setting}]],\"busy\":false,\"loss\":{loss},\"on\":\"host\"}}")
    }

    fn entry(id: &str, h: Hardware, more: &[(&str, &str)]) -> Entry {
        let mut t: BTreeMap<String, String> = [(format!("{KNOBS_KEY}-graph-{MODEL}-{CPU}"), picks(2, "0.01"))].into();
        t.extend(more.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())));
        Entry::new(id, h, t)
    }

    fn bundle(id: &str, machines: Vec<Entry>) -> Bundle {
        Bundle { machines, ..Bundle::new(id) }
    }

    #[test]
    fn the_fixed_hash_is_the_one_keys_were_made_with() {
        use std::hash::Hasher;
        for n in [0usize, 1, 7, 8, 9, 64, 1000] {
            let b: Vec<u8> = (0..n).map(|i| (i * 7) as u8).collect();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            h.write(&b);
            assert_eq!(stable_hash(&[&b]), h.finish(), "{n} bytes");
            assert_eq!(stable_hash(&[&b[..n / 3], &b[n / 3..]]), h.finish());
        }
        // Whatever the standard library does later.
        assert_eq!(stable_hash(&[]), 0xd1fb_a762_150c_532c);
    }

    #[test]
    fn exact_then_nearest_then_nothing() {
        let id = "00000000000000a1";
        let start = |id: &str, machines| here(machine(8, "Mali G715")).take(&bundle(id, machines));
        assert_eq!(start(id, vec![entry(id, machine(6, "x"), &[]), entry(id, machine(8, "x"), &[])]), Start::Exact);
        assert_eq!(start(id, vec![]), Start::Own, "never replaced");
        let id = "00000000000000a2";
        let far = entry(id, machine(4, "x"), &[("threads-graph-v3-{weights}-{cpu}", "4 normal")]);
        let near = entry(id, machine(9, "x"), &[("threads-graph-v3-{weights}-{cpu}", "6 normal"), ("host-attn-v3-{cpu}-a", "1")]);
        assert_eq!(start(id, vec![far, near]), Start::Similar);
        let me = here(machine(8, "x"));
        let read = |t: &str| crate::persist::peek(&me.key(t, id));
        assert_eq!(read("threads-graph-v3-{weights}-{cpu}").as_deref(), Some("6 normal busy near"), "the nearest, to be raced");
        assert_eq!(read("host-attn-v3-{cpu}-a"), None, "a verdict of its own hardware only");
        let k: Value = serde_json::from_str(&read(&format!("{KNOBS_KEY}-graph-{MODEL}-{CPU}")).unwrap()).unwrap();
        assert_eq!((k["busy"].as_bool(), k["from"].as_str()), (Some(true), Some(SIMILAR)));
        // Other cores, or the same without an instruction set: nothing to go by.
        let id = "00000000000000a3";
        let mut other = machine(8, "x");
        other.core_types.pop();
        let mut less = machine(8, "x");
        less.instruction_sets.pop();
        assert_eq!(start(id, vec![entry(id, other, &[]), entry(id, less, &[])]), Start::Nothing);
    }

    #[test]
    fn the_card_side_needs_a_card_of_the_family() {
        assert_eq!(card_family("NVIDIA GeForce RTX 4070 Ti SUPER").as_deref(), Some("NVIDIA GEFORCE RTX 40"));
        assert_eq!(card_family("AMD Radeon RX7900 XTX").as_deref(), Some("AMD RADEON RX79"));
        assert_eq!(card_family("llvmpipe"), None);
        let card = format!("{KNOBS_KEY}-graph-{MODEL}-card-{CPU}");
        let v = picks(1, "0.0");
        let start = |id: &str, theirs: &str| {
            let e = entry(id, machine(8, theirs), &[(card.as_str(), v.as_str())]);
            let me = here(machine(8, "NVIDIA GeForce RTX 4070"));
            assert_eq!(me.take(&bundle(id, vec![e])), Start::Exact, "the host's side at least");
            crate::persist::peek(&me.key(&card, id)).map(|v| if v.contains(SIMILAR) { SIMILAR } else { EXACT })
        };
        assert_eq!(start("00000000000000b1", "NVIDIA GeForce RTX 4070"), Some(EXACT));
        assert_eq!(start("00000000000000b2", "NVIDIA GeForce RTX 4080"), Some(SIMILAR));
        assert_eq!(start("00000000000000b3", "NVIDIA GeForce RTX 3080"), None);
    }

    #[test]
    fn bad_and_foreign_files_are_left_out() {
        for text in ["", "{", "[]", "null", "{\"format\":\"mummu-tunes\"}", &"[".repeat(100_000)] {
            assert!(import(text).is_err());
        }
        let id = "00000000000000c1";
        let good = bundle(id, vec![entry(id, Hardware::with_cards(), &[])]);
        let mut newer = good.clone();
        newer.version += 1;
        assert!(import(&newer.text()).is_err());
        let mut path = good.clone();
        path.weights = "../../../etc/pass".into();
        assert!(import(&path.text()).is_err());
        // One changed digit, another judge, another model's entry.
        assert_eq!(import(&good.text().replace("0.01", "0.00")), Ok(Start::Nothing));
        let mut judged = good.machines[0].clone();
        judged.judge = "knobs-v1".into();
        judged.check = judged.sum(id);
        assert_eq!(import(&bundle(id, vec![judged]).text()), Ok(Start::Nothing));
        assert_eq!(import(&bundle("00000000000000c2", good.machines).text()), Ok(Start::Nothing));
    }

    #[test]
    fn values_out_of_range_are_left_out() {
        let ok = |t: &str, v: &str| kind(t).is_some_and(|k| (k.sound)(v));
        let k = format!("{KNOBS_KEY}-graph-{MODEL}-{CPU}");
        assert!(ok(&k, &picks(2, "0.01")) && ok(&k, &picks(0, "null")));
        assert!(!ok(&k, &picks(2, "null")), "lossy, by no judgement");
        assert!(!ok(&k, &picks(2, "0.5")) && !ok(&k, &picks(2, "-1")) && !ok(&k, &picks(9999, "0.0")) && !ok(&k, "7"));
        assert!(ok("threads-graph-v3-{weights}-{cpu}", "8 busy normal"));
        assert!(!ok("threads-graph-v3-{weights}-{cpu}", "0") && !ok("threads-graph-v3-{weights}-{cpu}", "99999999") && !ok("threads-graph-v3-{weights}-{cpu}", "8 x"));
        assert!(ok("prompt-piece-v1-{weights}-2048-cuda-{machine}", "2048 busy") && !ok("prompt-piece-v1-{weights}-2048-cuda-{machine}", "0"));
        assert!(ok("kv-cache-v1-{weights}-{cpu}", &format!("{} 0", usize::MAX)) && !ok("kv-cache-v1-{weights}-{cpu}", "0 NaN"));
        assert!(ok("specdec-Graph1-DeviceFlexCpu-{cpu}-accept-{weights}", "2 0.01") && !ok("specdec-Graph1-DeviceFlexCpu-{cpu}-accept-{weights}", "2"));
        assert!(ok("onboard-blocks-v4-{weights}-c2-l0", "[1,0,2]") && !ok("onboard-blocks-v4-{weights}-c2-l0", "[1,1,2]") && !ok("onboard-blocks-v4-{weights}-c2-l0", "[1,3,2]"));
        assert!(ok("calib-x-{weights}-{cpu}", "{\"amax\":[[1.5],null],\"on\":[true,false],\"distance\":0.4}"));
        assert!(!ok("calib-x-{weights}-{cpu}", "{\"amax\":[[1.5],null],\"on\":[true,false]}"));
        // Never leaves the machine.
        for t in ["specvocab-{weights}-1", "quality-ledger-v1-{weights}-{cpu}", "knobs-v24-graph-{weights}-place11-cuda-{cpu}", "request-memory-v3-{weights}-cuda", "../{weights}-{cpu}"] {
            assert!(kind(t).is_none(), "{t}");
        }
    }

    /// One phone, on the screen and in the background: one key, and what was
    /// saved under any of the old ones is found.
    #[test]
    fn a_cpuset_does_not_change_the_key_and_old_ones_are_carried_over() {
        let me = Hardware::mine();
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        // As it was made before: the standard hasher over the same.
        let before = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            cpuinfo.lines().filter(|l| l.starts_with("model name") || l.starts_with("CPU part") || l.starts_with("Hardware")).collect::<Vec<_>>().hash(&mut h);
            me.fastest_first.hash(&mut h);
            3usize.hash(&mut h);
            format!("{:016x}", h.finish())
        };
        assert_eq!(old_cpu_key(&cpuinfo, &me.fastest_first, 3), before);
        let old = old_cpu_keys();
        if old.len() < 2 {
            return;
        }
        let dir = std::env::temp_dir().join(format!("mummu-carry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (most, fewer, new) = (&old[0], &old[1], cpu_key());
        let put = |n: String, v: &str| std::fs::write(dir.join(n), v).unwrap();
        put(format!("threads-graph-v3-a-{fewer}"), "4");
        put(format!("threads-graph-v3-a-{most}"), "8 normal");
        put(format!("threads-graph-v3-b-{fewer}"), "4 normal");
        put(format!("knobs-v24-graph-b-{fewer}"), &picks(1, "0.0"));
        carry_over(&dir);
        let read = |n: String| std::fs::read_to_string(dir.join(n)).unwrap();
        assert_eq!(read(format!("threads-graph-v3-a-{new}")), "8 normal", "timed on the most CPUs");
        assert_eq!(read(format!("threads-graph-v3-b-{new}")), "4 normal busy", "to be raced on all of them");
        assert!(read(format!("knobs-v24-graph-b-{new}")).contains("\"busy\":true"));
        assert_eq!(read(format!("threads-graph-v3-a-{fewer}")), "4", "the old ones stay");
        // Once.
        put(format!("threads-graph-v3-c-{most}"), "2");
        carry_over(&dir);
        assert!(!dir.join(format!("threads-graph-v3-c-{new}")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What is exported here and read by a machine just like this one that has
    /// nothing is what was saved; and it says nothing of whose machine it was.
    #[test]
    fn a_round_trip_gives_the_same_tunes() {
        let file = std::env::temp_dir().join(format!("mummu-known-{}.gguf", std::process::id()));
        std::fs::write(&file, b"weights").unwrap();
        assert!(export(&file).is_none(), "not tuned yet");
        let id = crate::auto::file_id(&file);
        let cpu = cpu_key();
        let saved = [
            (format!("{KNOBS_KEY}-graph-{id}-{cpu}"), picks(1, "0.012")),
            (format!("threads-graph-v3-{id}-{cpu}"), "8 normal".to_string()),
            (format!("threads-graph-v2-{id}-{cpu}"), "2".to_string()),
            (format!("kv-cache-v1-{id}-{cpu}"), "512 0.001".to_string()),
        ];
        saved.iter().for_each(|(k, v)| crate::persist::write(k, v));
        crate::persist::write(&format!("quality-ledger-v1-{id}-x-{cpu}"), "{}");
        let text = export(&file).unwrap();
        assert!(!text.contains("quality-ledger") && !text.contains("threads-graph-v2"));
        assert!(!text.contains(&*std::env::temp_dir().to_string_lossy()) && !text.contains("mummu-known"));
        assert_eq!(std::fs::read(&file).unwrap(), b"weights");
        // Another machine like it: an empty cache.
        saved.iter().for_each(|(k, _)| crate::persist::remove(k));
        if Hardware::mine().core_types.is_empty() {
            assert_eq!(import(&text), Ok(Start::Nothing), "it cannot be told from others");
            return;
        }
        assert_eq!(import(&text), Ok(Start::Exact));
        for (k, v) in &saved[1..] {
            let want = (!k.contains("-v2-")).then_some(v.as_str());
            assert_eq!(crate::persist::read(k).as_deref(), want, "{k}");
        }
        let k: Value = serde_json::from_str(&crate::persist::read(&saved[0].0).unwrap()).unwrap();
        assert_eq!((k["picks"][0][1].as_u64(), k["loss"].as_f64(), k["from"].as_str()), (Some(1), Some(0.012), Some(EXACT)));
        assert_eq!(import(&text), Ok(Start::Own));
        let _ = std::fs::remove_file(&file);
    }

    /// One file, three kinds of machine — an x86 desktop, an Apple
    /// Silicon Mac, an Android phone — exported as text, validated
    /// without importing, and taken up on each: exact on its own
    /// hardware, similar on a near phone, nothing on a foreign kind.
    /// (Simulated hardware: the same file on real Mac and Android
    /// hardware is the gated leg of the roadmap item, 2026-12-30.)
    #[test]
    fn a_file_for_desktop_mac_and_android_round_trips() {
        let desktop = Hardware {
            arch: "x86_64".into(),
            core_types: vec!["GenuineIntel 6/183".into()],
            processors: vec!["Intel(R) Core(TM) i7".into()],
            cores: 16,
            fastest_first: (0..16).rev().collect(),
            instruction_sets: vec!["avx2".into(), "avx512f".into()],
            gpus: vec!["NVIDIA GeForce RTX 4070".into()],
        };
        let mac = Hardware {
            arch: "aarch64".into(),
            core_types: vec!["apple/m3".into()],
            processors: vec!["Apple M3".into()],
            cores: 8,
            fastest_first: (0..8).rev().collect(),
            instruction_sets: vec!["dotprod".into(), "fp16".into(), "i8mm".into()],
            gpus: vec!["Apple M3".into()],
        };
        let phone = machine(8, "Mali G715");
        let id = "00000000000000e1";
        let text = bundle(id, vec![entry(id, desktop.clone(), &[]), entry(id, mac.clone(), &[]), entry(id, phone.clone(), &[])]).text();
        assert_eq!(validate(&text), Ok(3), "all three entries whole");
        assert!(!text.contains(&*std::env::temp_dir().to_string_lossy()), "hardware only, no paths of whose machine it was");
        let parsed = Bundle::parse(&text).expect("round trip parses");
        assert_eq!((parsed.weights.as_str(), parsed.machines.len()), (id, 3));
        assert_eq!(here(desktop).take(&parsed), Start::Exact, "desktop");
        assert_eq!(here(mac).take(&parsed), Start::Exact, "Mac");
        assert_eq!(here(phone).take(&parsed), Start::Exact, "Android");
        assert_eq!(here(machine(9, "Mali G715")).take(&parsed), Start::Similar, "a near phone races from these settings");
        // A damaged entry is left out of the count, not taken up.
        assert_eq!(validate(&text.replacen("0.01", "0.00", 1)), Ok(2));
        // A foreign kind of machine gets nothing from the same file.
        let foreign_id = "00000000000000e2";
        let foreign = bundle(foreign_id, vec![entry(foreign_id, machine(8, "Mali G715"), &[])]);
        let mut riscv = machine(8, "x");
        riscv.arch = "riscv64".into();
        riscv.core_types = vec!["riscv/u74".into()];
        assert_eq!(here(riscv).take(&foreign), Start::Nothing);
    }

    /// Beside a model that is not in Mummu's folder a file is read, never
    /// written; [`export`] is for whoever wants one there.
    #[test]
    fn nothing_is_left_in_other_programs_folders() {
        let root = std::env::temp_dir().join(format!("mummu-places-{}", std::process::id()));
        let (models, theirs, cache) = (root.join("models"), root.join("ollama"), root.join("cache"));
        for d in [&models.join("m"), &theirs, &cache] {
            std::fs::create_dir_all(d).unwrap();
        }
        let id = "00000000000000d1";
        let files = |d: &Path| std::fs::read_dir(d).unwrap().count();
        let at = |p: PathBuf| {
            std::fs::write(&p, b"weights").unwrap();
            Places::among(&p, cache.join("tunes.json"), &models)
        };
        let known = |cores| bundle(id, vec![entry(id, machine(cores, "x"), &[])]).text();

        let ours = at(models.join("m/a.gguf"));
        ours.put(&known(8));
        assert!(models.join("m/a.gguf.tunes.json").is_file() && files(&cache) == 0);

        let foreign = at(theirs.join("a.gguf"));
        foreign.put(&known(8));
        assert_eq!((files(&theirs), files(&cache)), (1, 1), "only the weights there");
        // By another way in, and by a name that leads out of our folder.
        let detour = Places::among(&models.join("m/../../ollama/a.gguf"), cache.join("tunes.json"), &models);
        assert_eq!(detour.write, foreign.write);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&theirs, models.join("link")).unwrap();
            assert_eq!(Places::among(&models.join("link/a.gguf"), cache.join("tunes.json"), &models).write, foreign.write);
        }
        // Somebody put one there: it counts, after what is known here.
        std::fs::write(theirs.join("a.gguf.tunes.json"), known(6)).unwrap();
        assert_eq!(foreign.gather(id).machines.iter().map(|e| e.hardware.cores).collect::<Vec<_>>(), [8, 6]);
        let before = std::fs::read(theirs.join("a.gguf.tunes.json")).unwrap();
        foreign.put(&foreign.gather(id).text());
        assert_eq!(std::fs::read(theirs.join("a.gguf.tunes.json")).unwrap(), before, "as it was put there");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A system that does not say what its processor is (Windows): its
    /// own tunes serve, nobody else's do, as before there was this file.
    #[test]
    fn a_processor_without_a_name_borrows_nothing() {
        let id = "00000000000000d2";
        let mut unnamed = machine(8, "x");
        unnamed.core_types.clear();
        let b = bundle(id, vec![entry(id, unnamed.clone(), &[])]);
        assert_eq!(here(unnamed).take(&b), Start::Nothing);
    }

    #[test]
    fn linux_and_macos_say_what_the_processor_is() {
        let me = Hardware::mine();
        eprintln!("{me:?}");
        if cfg!(any(target_os = "linux", target_vendor = "apple")) {
            assert!(!me.core_types.is_empty() && !me.processors.is_empty() && me.cores > 0);
        }
    }

    #[test]
    fn kernel_lists_of_cpus() {
        assert_eq!(cpu_list("0-3,8\n"), [0, 1, 2, 3, 8]);
        assert_eq!(cpu_list(""), Vec::<usize>::new());
        let phone = "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd80\n\nprocessor\t: 7\nCPU implementer\t: 0x41\nCPU part\t: 0xd81\n\nSerial\t\t: 1234\n";
        let (types, names) = Hardware::cores_of(phone);
        assert_eq!(types, ["0x41/0xd80", "0x41/0xd81"]);
        assert!(names.is_empty());
    }
}
