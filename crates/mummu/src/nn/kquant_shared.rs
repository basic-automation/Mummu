//! A prompt's products on the host, some of their rows on a GPU that computes
//! in the host's own memory (an integrated one).
//!
//! Such a GPU is no place for weights to go: it reads the memory the host
//! reads, at the speed the host does, so for one token's products, which wait
//! for nothing but memory, it takes from the host what it gives (Ryzen 9
//! 7950X3D and its Radeon: either alone streams 45 GB/s, both together 49).
//! A prompt's products read a weight once for many rows of activations and
//! wait for arithmetic instead, and there the two add. So the host's panel
//! GEMM ([`super::panel`]) can leave the last output rows of a weight to it:
//! both start on the same quantized activations and the product waits for the
//! slower.
//!
//! Whether a model does this at all is auto's to say, by timing the model with
//! and without it ([`crate::flex::switches::gpu_share_knob`]); off until then.
//! How many rows, none included, is raced per shape on the machine
//! ([`crate::nn::launch`]). No device is named here. The arithmetic is the panel GEMM's (integer
//! sums, then the same floats in the same order), so the quality judge's word
//! on that one covers this one.
//!
//! The rows it computes are a copy in memory it can read: file pages cannot
//! be handed to it, and memory of ours that can (imported) is walked page by
//! page by the driver at every submission (2 ms for 512 MiB, 40 µs without).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::panel::BlockActs;
use super::{KQuantWeight, Kind};
use crate::nn::launch::{self, Config, Later, Shape, Timer};

/// Activation rows an invocation multiplies at once: their loads are shared
/// by every output row of a workgroup.
const ROWS: usize = 8;

/// Output rows a workgroup computes; what is left to the GPU is whole ones.
const GROUP: usize = 64;

/// A weight's share is offered in this many parts of its rows.
const PARTS: usize = 16;

/// `y[m, n] = x[m, in] · wᵀ` over the file's blocks and [`BlockActs`]' layout.
fn shader(kind: Kind) -> String {
    let mut s = String::from(
        "struct P { row: u32, nb: u32, out: u32, m: u32, first: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> xq: array<u32>;
@group(0) @binding(2) var<storage, read> xs: array<i32>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.x * 64u + l.x;
  if (row >= p.out) { return; }
",
    );
    let pairs = if kind == Kind::Q6K { 8 } else { 4 };
    for k in 0..ROWS {
        let _ = writeln!(s, "  var a{k} = 0.0; let r{k} = min(g.y * {ROWS}u + {k}u, p.m - 1u);");
    }
    s += "  for (var b = 0u; b < p.nb; b++) {\n";
    for k in 0..ROWS {
        let _ = writeln!(s, "    let e{k} = b * p.m + r{k}; let x{k} = e{k} * 64u;");
        for i in 0..pairs {
            let _ = writeln!(s, "    let b{k}_{i} = xs[e{k} * {pairs}u + {i}u];");
        }
    }
    // Block sum `i` of row `k`: two to a word.
    let sum = |k: usize, i: usize| format!("extractBits(b{k}_{}, {}u, 16u)", i / 2, i % 2 * 16);
    // `s{name}_{row}`: the dot products of `(weight word, activation word)`s.
    let dots = |s: &mut String, name: usize, of: &[(String, usize)]| {
        for k in 0..ROWS {
            let e: Vec<String> = of.iter().map(|(q, x)| format!("dot4I8Packed({q}, xq[x{k} + {x}u])")).collect();
            let _ = writeln!(s, "    let s{name}_{k} = {};", e.join(" + "));
        }
    };
    if kind == Kind::Q6K {
        // 210 bytes a block, so every other one starts inside a word.
        s += "    let at = (p.first + row) * p.row + b * 210u; let o = at >> 2u; let sh = (at & 2u) * 8u;\n";
        for i in 0..54 {
            let _ = writeln!(s, "    let u{i} = w[o + {i}u];");
        }
        for i in 0..53 {
            let _ = writeln!(s, "    let v{i} = (u{i} >> sh) | ((u{} << (16u - sh)) << 16u);", i + 1);
        }
        s += "    let d = unpack2x16float(v52).x;\n";
        for n in 0..2 {
            for half in 0..2 {
                for q in 0..4 {
                    let of: Vec<(String, usize)> = (0..4)
                        .map(|u| {
                            let ql = format!("v{}", n * 16 + half * 4 + u + (q % 2) * 8);
                            let qh = format!("v{}", 32 + n * 8 + half * 4 + u);
                            let lo = if q < 2 { format!("({ql} & 0x0f0f0f0fu)") } else { format!("(({ql} >> 4u) & 0x0f0f0f0fu)") };
                            (format!("({lo} | ((({qh} >> {}u) & 0x03030303u) << 4u))", 2 * q), 32 * n + 8 * q + half * 4 + u)
                        })
                        .collect();
                    let g = 8 * n + 2 * q + half;
                    dots(&mut s, g, &of);
                    let _ = writeln!(s, "    let c{g} = extractBits(bitcast<i32>(v{}), {}u, 8u);", 48 + g / 4, g % 4 * 8);
                }
            }
        }
        for k in 0..ROWS {
            let e: Vec<String> = (0..16).map(|g| format!("c{g} * (s{g}_{k} - 32 * {})", sum(k, g))).collect();
            let _ = writeln!(s, "    a{k} += xd[e{k}] * d * f32({});", e.join(" + "));
        }
    } else {
        let five = kind == Kind::Q5K;
        let _ = writeln!(s, "    let o = ((p.first + row) * p.row + b * {}u) >> 2u;", kind.block_bytes());
        s += "    let dd = unpack2x16float(w[o]);
    let s0 = w[o + 1u]; let s1 = w[o + 2u]; let s2 = w[o + 3u];
    let sc0 = s0 & 0x3f3f3f3fu; let sc1 = (s2 & 0x0f0f0f0fu) | ((s0 >> 2u) & 0x30303030u);
    let mn0 = s1 & 0x3f3f3f3fu; let mn1 = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 >> 2u) & 0x30303030u);\n";
        for i in 0..32 {
            let _ = writeln!(s, "    let q{i} = w[o + {}u];", if five { 12 } else { 4 } + i);
        }
        if five {
            for i in 0..8 {
                let _ = writeln!(s, "    let h{i} = w[o + {}u];", 4 + i);
            }
        }
        for j in 0..8 {
            let of: Vec<(String, usize)> = (0..8)
                .map(|i| {
                    let q = format!("q{}", j / 2 * 8 + i);
                    let lo = if j % 2 == 0 { format!("({q} & 0x0f0f0f0fu)") } else { format!("(({q} >> 4u) & 0x0f0f0f0fu)") };
                    (if five { format!("({lo} | (((h{i} >> {j}u) & 0x01010101u) << 4u))") } else { lo }, j * 8 + i)
                })
                .collect();
            dots(&mut s, j, &of);
        }
        let byte = |v: &str, j: usize| format!("i32(extractBits({v}{}, {}u, 8u))", j / 4, j % 4 * 8);
        for k in 0..ROWS {
            let plus: Vec<String> = (0..8).map(|j| format!("{} * s{j}_{k}", byte("sc", j))).collect();
            let minus: Vec<String> = (0..8).map(|j| format!("{} * {}", byte("mn", j), sum(k, j))).collect();
            let _ = writeln!(s, "    a{k} += xd[e{k}] * (dd.x * f32({}) - dd.y * f32({}));", plus.join(" + "), minus.join(" + "));
        }
    }
    s += "  }\n";
    for k in 0..ROWS {
        let _ = writeln!(s, "  if (g.y * {ROWS}u + {k}u < p.m) {{ y[r{k} * p.out + row] = a{k}; }}");
    }
    s + "}\n"
}

/// The GPU that shares the host's memory.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Mutex<HashMap<Kind, wgpu::ComputePipeline>>,
    /// What a product reads and writes beside its weight, kept from one to
    /// the next.
    work: Mutex<Work>,
}

#[derive(Default)]
struct Work {
    /// Activations, their block sums and scales, the parameters, the answer.
    buffers: [Option<wgpu::Buffer>; 5],
}

/// Its name, when the machine has one ([`crate::backend::inventory`]).
fn name() -> Option<&'static str> {
    crate::backend::inventory().gpus.iter().find(|g| g.device_type == wgpu::DeviceType::IntegratedGpu).map(|g| g.name.as_str())
}

/// The device, made at the first call that needs it. `None`: there is none,
/// or its answers cannot be read where they are written.
fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        name()?;
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY)).into_iter().find(|a| {
            a.get_info().device_type == wgpu::DeviceType::IntegratedGpu && a.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        })?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .ok()?;
        // Its failures are answered by the host doing the rows ([`Sent::finish`]).
        device.on_uncaptured_error(Arc::new(|e| eprintln!("[mummu] the GPU beside the host failed: {e}")));
        Some(Gpu { device, queue, pipes: Mutex::default(), work: Mutex::default() })
    })
    .as_ref()
}

impl Gpu {
    fn pipe(&self, kind: Kind) -> wgpu::ComputePipeline {
        if let Some(p) = self.pipes.lock().unwrap_or_else(PoisonError::into_inner).get(&kind) {
            return p.clone();
        }
        // Compiled outside the lock: a product task that finds it held
        // waits instead of working, and the compiler may want threads of
        // its own. Two that compile at once waste the work, no more.
        let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(shader(kind).into()) };
        // SAFETY: every index is below what [`Held::start`] binds:
        // rows below `out`, blocks below `nb`, activation rows at
        // most `m - 1`; the one word read past an unaligned block is
        // covered by the spare word [`Held::new`] adds.
        let module = unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        self.pipes.lock().unwrap_or_else(PoisonError::into_inner).entry(kind).or_insert(pipe).clone()
    }
}

/// The last `rows` output rows of a weight, where the GPU reads them.
pub(super) struct Held {
    gpu: &'static Gpu,
    weight: wgpu::Buffer,
    kind: Kind,
    nb: usize,
    row_bytes: usize,
    pub(super) rows: usize,
}

impl Held {
    fn new(w: &KQuantWeight, rows: usize) -> Option<Self> {
        let gpu = gpu()?;
        let row_bytes = w.row_bytes();
        let bytes = &w.bytes[(w.out - rows) * row_bytes..];
        let size = (bytes.len() + 4).next_multiple_of(4) as u64;
        if size > gpu.device.limits().max_storage_buffer_binding_size as u64 {
            return None;
        }
        let failed = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let weight = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: true });
        if pollster::block_on(failed.pop()).is_some() {
            return None;
        }
        weight.slice(..).get_mapped_range_mut().ok()?.slice(..bytes.len()).copy_from_slice(bytes);
        weight.unmap();
        Some(Self { gpu, weight, kind: w.kind, nb: w.inp / w.kind.block(), row_bytes, rows })
    }

    /// Start the last `rows` of its rows (at most all of them) over the
    /// activations `a` of `m` rows. `None`: another product is on the GPU.
    /// Never waits for that one: the caller may be a task the other's owner
    /// is waiting in.
    pub(super) fn start(&self, a: &BlockActs, m: usize, rows: usize) -> Option<Sent<'_>> {
        let first = self.rows.checked_sub(rows)?;
        let mut work = self.gpu.work.try_lock().ok()?;
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let (qs, sums, scales) = a.parts();
        let n = m * rows * 4;
        let mut params = [0u8; 20];
        for (p, v) in params.chunks_exact_mut(4).zip([self.row_bytes, self.nb, rows, m, first]) {
            p.copy_from_slice(&u32::try_from(v).ok()?.to_le_bytes());
        }
        let read = [bytes_of(qs), bytes_of(sums), bytes_of(scales), &params[..]];
        for (i, b) in work.buffers.iter_mut().enumerate() {
            let (len, usage) = match i {
                4 => (n, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ),
                3 => (params.len(), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
                _ => (read[i].len(), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            };
            if b.as_ref().is_none_or(|b| b.size() < len as u64) {
                *b = Some(device.create_buffer(&wgpu::BufferDescriptor { label: None, size: len.next_multiple_of(4) as u64, usage, mapped_at_creation: false }));
            }
        }
        let [q, s, d, p, y] = work.buffers.each_ref().map(|b| b.as_ref().expect("made above"));
        for (b, bytes) in [q, s, d, p].into_iter().zip(read) {
            queue.write_buffer(b, 0, bytes);
        }
        let pipe = self.gpu.pipe(self.kind);
        let entries = [&self.weight, q, s, d, y, p].map(|b| b.as_entire_binding());
        let mut at = 0;
        let entries = entries.map(|resource| {
            at += 1;
            wgpu::BindGroupEntry { binding: at - 1, resource }
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(u32::try_from(rows.div_ceil(GROUP)).ok()?, u32::try_from(m.div_ceil(ROWS)).ok()?, 1);
        }
        let landed = Arc::new(OnceLock::new());
        let on = queue.submit([e.finish()]);
        let l = Arc::clone(&landed);
        y.slice(..n as u64).map_async(wgpu::MapMode::Read, move |r| {
            let _ = l.set(r.is_ok());
        });
        Some(Sent { gpu: self.gpu, work, on, landed, m, rows })
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: called with `i8`, `i32` and `f32`, which have no padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Rows the GPU is computing.
pub(super) struct Sent<'a> {
    gpu: &'static Gpu,
    work: std::sync::MutexGuard<'a, Work>,
    on: wgpu::SubmissionIndex,
    landed: Arc<OnceLock<bool>>,
    m: usize,
    pub(super) rows: usize,
}

impl Sent<'_> {
    /// Wait, then hand each activation row's outputs to `put(row, outputs)`,
    /// on many threads. `false`: it failed and nothing was handed over.
    pub(super) fn finish(self, put: impl Fn(usize, &[u8]) + Sync) -> bool {
        use rayon::prelude::*;
        let y = self.work.buffers[4].as_ref().expect("made by `start`");
        let waited = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(self.on.clone()), timeout: None }).is_ok();
        let ok = waited && self.landed.get() == Some(&true);
        if ok && let Ok(v) = y.slice(..(self.m * self.rows * 4) as u64).get_mapped_range() {
            v.par_chunks(self.rows * 4).enumerate().for_each(|(r, v)| put(r, v));
        }
        y.unmap();
        ok
    }
}

/// A site's part in this: the rows the GPU holds of it, once a race has said
/// it should.
#[derive(Default)]
pub(super) struct Share(Mutex<Copied>);

/// The largest copy asked for so far. Prompts of different lengths want
/// different shares of the same weight: a smaller one is computed from the end
/// of the larger copy, so going from one length to another copies nothing.
#[derive(Default)]
struct Copied {
    held: Option<Arc<Held>>,
    /// The fewest rows there was no room for.
    refused: Option<usize>,
}

impl Copied {
    /// A copy of at least `rows` rows, made by `new` when there is none yet.
    fn at_least(&mut self, rows: usize, new: impl FnOnce() -> Option<Held>) -> Option<Arc<Held>> {
        if self.held.as_ref().is_none_or(|h| h.rows < rows) {
            if self.refused.is_some_and(|r| rows >= r) {
                return None;
            }
            let Some(h) = new() else {
                self.refused = Some(rows);
                return None;
            };
            self.held = Some(Arc::new(h));
        }
        self.held.clone()
    }
}

impl std::fmt::Debug for Share {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Share({} rows)", self.0.lock().map_or(0, |c| c.held.as_ref().map_or(0, |h| h.rows)))
    }
}

/// `part` of `PARTS` of `out` rows, in whole workgroups.
fn rows_of(out: usize, part: u32) -> usize {
    (out * part as usize / PARTS).div_ceil(GROUP) * GROUP
}

impl Share {
    /// `x[m, in] · Wᵀ` by the host and the GPU; `None`: the host alone, which
    /// is what the race says, or what there is until it has run.
    pub(super) fn matmul(&self, w: &KQuantWeight, x: &[f32], m: usize) -> Option<Vec<f32>> {
        if !crate::flex::switches::gpu_share_on() {
            // Auto tried it and left it off: the copies go.
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Copied::default();
            return None;
        }
        // Its kernel reads the k-quants only.
        if w.kind.is_flat() || w.out < 2 * GROUP || !w.has_gemm() || !w.contiguous() {
            return None;
        }
        let threads = rayon::current_num_threads();
        let shape = Shape {
            kernel: "kq_gemm_shared_v2",
            device: name()?.to_string(),
            dims: [w.kind as usize, w.inp, w.out, m.next_power_of_two(), threads, 0, 0, 0],
        };
        let now = |t: &Timer<'_>| race(w, m, t, None);
        let c = if crate::flex::switches::judging() {
            launch::pick_now(&shape, &now)?
        } else {
            let later = || {
                let w = w.clone();
                // It reads host memory only, so it needs no room on a card. Its
                // threads are pinned like a graph's.
                let race = Box::new(move |t: &Timer<'_>| {
                    let cpus: Vec<usize> = crate::backend::cpus_ranked().into_iter().take(threads).collect();
                    let pool = crate::backend::pinned_pool(cpus, threads).ok()?;
                    race(&w, m, t, Some(&pool))
                });
                Later { race, bytes: 0, long: false }
            };
            launch::pick(&shape, || [0; 3], &now, later).0
        };
        let rows = rows_of(w.out, c[0]).min(w.out);
        if rows == 0 {
            return None;
        }
        let held = self.0.lock().unwrap_or_else(PoisonError::into_inner).at_least(rows, || Held::new(w, rows))?;
        super::panel::gemm(w, x, m, Some((&held, rows)))
    }
}

/// Bytes of the largest cache any core has; a large one's where the system does
/// not say.
fn cache_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let size = |cpu: usize, i: usize| {
            let s = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cache/index{i}/size")).ok()?;
            let kib: usize = s.trim().strip_suffix('K')?.parse().ok()?;
            Some(kib << 10)
        };
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        (0..cpus).flat_map(|c| (0..4).filter_map(move |i| size(c, i))).max().unwrap_or(128 << 20)
    })
}

/// The share of `w`'s rows the GPU should compute for `m` activation rows:
/// none unless another one is faster by the margin every choice between equal
/// answers needs. On `pool`, or where it is called.
fn race(w: &KQuantWeight, m: usize, t: &Timer<'_>, pool: Option<&rayon::ThreadPool>) -> Option<(Config, f64)> {
    // Other programs on the cores make the GPU look like help it is not.
    if crate::spec::loaded_now() {
        return None;
    }
    let mut seed = 0x9e37_79b9u32;
    let x: Vec<f32> = (0..m * w.inp)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect();
    // A prompt meets each weight once a pass, so it comes from memory, which
    // the GPU reads too. Timed again and again on one weight, the host reads
    // its cache instead and sharing looks free: few rows then went to the GPU
    // that the host was faster with (qwen2.5, 128 rows: 11% of the prompt).
    let copies = (cache_bytes() * 3 / 2).div_ceil(w.bytes.len()).max(2);
    let far = KQuantWeight::new(w.kind, w.out * copies, w.inp, w.bytes.repeat(copies))?;
    let next = std::cell::Cell::new(0);
    let time = |c: u32, round: u32| {
        let rows = rows_of(w.out, c).min(w.out);
        let held = if rows == 0 { None } else { Held::new(w, rows) };
        if held.is_none() && rows > 0 {
            return Some(f64::INFINITY);
        }
        let run = || {
            let i = next.replace((next.get() + 1) % copies);
            let w = far.split_rows(i * w.out..(i + 1) * w.out);
            let product = || drop(std::hint::black_box(super::panel::gemm(&w, &x, m, held.as_ref().map(|h| (h, rows)))));
            pool.map_or_else(product, |p| p.install(product));
        };
        t.time([c, round, 0], 1, &run, &|| {})
    };
    let alone = time(0, 0)?;
    let mut best = (0, alone);
    // The product takes as long as the slower side, so the time falls to one
    // minimum and rises: stop where it has risen twice in a row.
    let mut worse = 0;
    for c in 1..=PARTS as u32 {
        let ms = time(c, 0)?;
        if ms < best.1 {
            (best, worse) = ((c, ms), 0);
        } else {
            worse += 1;
            if worse == 2 {
                break;
            }
        }
    }
    // The best of several shares is partly the luckiest one, so it has to win
    // again, each time.
    for round in 1..=3 {
        if best.0 == 0 {
            break;
        }
        let (without, with) = (time(0, round)?, time(best.0, round)?);
        if with > without * (1.0 - crate::auto::KNOB_SPEED_MARGIN) {
            best = (0, alone.min(without));
        }
    }
    if crate::auto::trace_on() {
        eprintln!("[mummu] {:?} [{} x {}] m~{m}: the host alone {alone:.3} ms, {}/{PARTS} of it on the GPU in its memory {:.3} ms", w.kind, w.inp, w.out, best.0, best.1);
    }
    Some(([best.0, 0, 0], best.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever its share, the answer is the host's to rounding, and a busy
    /// GPU leaves the host's to the bit.
    #[test]
    fn shared_rows_are_the_hosts_rows() {
        let Some(gpu) = gpu() else { return };
        for (kind, inp) in [(Kind::Q4K, 512), (Kind::Q5K, 768), (Kind::Q6K, 512), (Kind::Q6K, 768)] {
            let out = 200;
            let w = KQuantWeight::new(kind, out, inp, super::super::tests::blocks(kind, out, inp)).expect("blocks");
            for m in [1usize, 9, 64, 77] {
                let x: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0).collect();
                let Some(want) = super::super::panel::gemm(&w, &x, m, None) else { return };
                let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                for rows in [64, 128, 200] {
                    let held = Held::new(&w, rows).expect("host memory");
                    // All of the copy, and shares of its end.
                    for share in [64, 128, 200].into_iter().filter(|s| *s <= rows) {
                        let got = super::super::panel::gemm(&w, &x, m, Some((&held, share))).expect("ran above");
                        let off = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
                        assert!(off <= 1e-5 * peak, "{kind:?} [{out} x {inp}] m={m}, {share} of {rows} rows: {off} of {peak}");
                    }
                    let _busy = gpu.work.lock().unwrap_or_else(PoisonError::into_inner);
                    assert_eq!(super::super::panel::gemm(&w, &x, m, Some((&held, rows))).expect("ran above"), want);
                }
            }
        }
    }

    /// Prompts of changing lengths share one copy: only a larger share than
    /// any before is copied, and one there is no room for is asked for once.
    #[test]
    fn a_smaller_share_copies_nothing() {
        if gpu().is_none() {
            return;
        }
        let w = KQuantWeight::new(Kind::Q4K, 256, 512, super::super::tests::blocks(Kind::Q4K, 256, 512)).expect("blocks");
        let (mut c, mut copies) = (Copied::default(), 0);
        for (rows, held) in [(128, 128), (64, 128), (128, 128), (192, 192), (64, 192), (192, 192)] {
            let got = c.at_least(rows, || {
                copies += 1;
                Held::new(&w, rows)
            });
            assert_eq!(got.expect("host memory").rows, held);
        }
        assert_eq!(copies, 2);
        assert!(c.at_least(256, || None).is_none());
        assert!(c.at_least(256, || unreachable!("refused before")).is_none());
        assert_eq!(c.at_least(64, || unreachable!("held")).expect("the old copy stays").rows, 192);
    }

    #[test]
    fn shares_are_whole_workgroups() {
        assert_eq!(rows_of(1536, 0), 0);
        assert_eq!(rows_of(1536, 1), 128);
        assert_eq!(rows_of(1536, 16), 1536);
        assert!((0..=16).all(|p| rows_of(200, p) % GROUP == 0));
    }
}
