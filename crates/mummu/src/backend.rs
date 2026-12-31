//! Backend selection: one binary compiles BOTH backends and picks at runtime.
//!
//! The model code is generic over `B: Backend`; nothing here forces a device
//! choice on a consumer. What this module owns is the *default* policy proven
//! in laurelane: enumerate GPU adapters once with a cheap `wgpu` probe (no
//! device creation), run on **wgpu (GPU via Vulkan/DX12/Metal — no CUDA
//! toolchain)** when a hardware adapter is present, else **burn-flex (CPU)**.
//! No feature-split builds.
//!
//! The probe also records which adapters advertise `SHADER_F16` — the input
//! the hardware planner (P6) uses to decide whether the f16 element type is
//! viable on this machine.

use once_cell::sync::OnceCell;

/// The default GPU device (wgpu: Vulkan / DX12 / Metal).
///
/// burn 0.22 selects backends at runtime through [`burn::tensor::Device`];
/// with the workspace `fusion` feature, fusion applies to supporting devices
/// automatically.
///
/// When the build carries more than one GPU runtime (wgpu, plus CUDA / ROCm
/// where compiled) and more than one of them reaches the discrete card, the
/// one returned is the faster on a decode-shaped probe ([`gpu_race`]): raced
/// once per machine and driver, persisted, and read back by later
/// processes. A runtime whose driver library is absent (no libcuda) simply
/// is not a candidate.
#[must_use]
pub fn gpu_device() -> burn::tensor::Device {
    configure_runtime();
    gpu_race().winner.clone()
}

/// Settle `CubeCL`'s runtime configuration before any GPU client reads it:
/// the one discovered from `cubecl.toml` / `burn.toml` and the environment,
/// with the compiled-kernel cache on, kernel picks shared by size class, and
/// no bound on a race. Without the cache every process recompiles
/// each kernel it meets (NVRTC / shader compile), and a prompt length whose
/// fused kernels this process has not built yet pays that at its first
/// request: measured 1.5-3 s of time to first token on CUDA for a new
/// length, every process. With it the compile happens once per machine and
/// driver. Keeps an application's own earlier `CubeClRuntimeConfig::set`.
///
/// The cache itself — compiled kernels and autotune picks, one environment
/// database — lives under Mummu's own cache folder
/// ([`crate::persist::dir`]`/cubecl`), not where `CubeCL` would put it by
/// default: under the outermost cargo project above the working directory,
/// else the user's cache folder, so a server started from another folder
/// compiled everything again. Every root that is not an explicit directory
/// is pinned there — `target` (the default), `local` (the working
/// directory) and `global` (the user's cache folder, shared with every
/// other `CubeCL` program) alike — because a cache Mummu cannot find is a
/// cache it cannot clear when a pick turns out to have been timed on a
/// contended machine ([`crate::tune::note_underperformance`]). Only an
/// explicit directory named in the discovered file (the container image
/// pins one beside its models) keeps its say, and test builds keep the
/// shared project cache, since their own cache folder is a per-process
/// temporary one. `CUBECL_AUTOTUNE_CACHE` is honoured as `CubeCL` reads
/// it in `override_from_env`: off means no picks are persisted, and
/// [`crate::tune::autotune_cache_report`] says so.
///
/// The unbounded race left below has a cost on a card that has never seen
/// the model: with no bound there is no short circuit, so every autotune
/// candidate compiles before the first answer (Kokoro's first sentence
/// 133 s, 85 of them compiling losers). CubeCL 0.11.0-pre.3 has no setting
/// to answer with the default candidate and race later; the upstream ask
/// is written up in `docs/upstream-cubecl-autotune.md`.
pub fn configure_runtime() {
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos", target_os = "android"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
            use cubecl_runtime::config::autotune::AutotuneLevel;
            use cubecl_runtime::config::cache::CacheConfig;
            let mut c = CubeClRuntimeConfig::from_current_dir().override_from_env();
            c.compilation.cache = true;
            if let Some(root) = kernel_cache_root(&c.environment.path, &crate::persist::dir(), crate::persist::isolated()) {
                c.environment.path = CacheConfig::Directory(root);
            }
            // At `Balanced` the tuner files its picks by size class (powers
            // of two), so a new sentence or prompt length reuses the pick of
            // its class. It also bounds each race by the device's peak rate,
            // and computing that bound allocates two 512 MiB buffers at EVERY
            // tune, its cached value notwithstanding (cubecl-std
            // `MemoryProbe`). A model that fills the card has no such room,
            // and the failed allocation is an error on the device thread
            // (Qwen4-35B-A3B on 16 GB: 20 of them in one short run). `Full`
            // has no bound, but files every exact length by itself and races
            // all kernels again for each. CubeCL reads the level for the
            // classes once and for the bound at each use: let it read
            // `Balanced` for the first, then leave `Full` for the second.
            // Only the default is replaced: a level named in the environment
            // or another one in the user's file keeps its say.
            let split = matches!(c.autotune.level, AutotuneLevel::Balanced)
                && std::env::var_os("CUBECL_AUTOTUNE_LEVEL").is_none();
            let mut unbounded = c.clone();
            if CubeClRuntimeConfig::try_set(c) && split {
                cubecl_runtime::tune::anchor(1, None, None, None);
                unbounded.autotune.level = AutotuneLevel::Full;
                *CubeClRuntimeConfig::storage().lock() = Some(unbounded.into());
            }
            // Before any GPU client opens the environment database: a
            // re-tune an earlier process asked for when its persisted pick
            // underperformed ([`crate::tune::note_underperformance`]) is
            // taken now, while clearing the database still means this
            // process races afresh instead of believing the pick again.
            // Abandoned partial tunes go with it ([`crate::persist`]).
            crate::tune::consume_retune_pending();
            crate::persist::sweep_stale_cache_files();
        });
    }
}

/// Where the compiled kernels and autotune picks go instead of `CubeCL`'s
/// root, or `None` to leave the configured path alone: every root that is
/// not an explicit directory (`target`, `local`, `global`) is pinned to
/// `cubecl` under Mummu's cache folder, and never in a test build, whose
/// cache folder is temporary. The root is made absolute, so a cache folder
/// named relative to one working directory does not move with the next.
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos", target_os = "android"))]
fn kernel_cache_root(configured: &cubecl_runtime::config::cache::CacheConfig, cache: &std::path::Path, isolated: bool) -> Option<std::path::PathBuf> {
    use cubecl_runtime::config::cache::CacheConfig;
    if isolated || matches!(configured, CacheConfig::Directory(_)) {
        return None;
    }
    let root = cache.join("cubecl");
    Some(if root.is_absolute() { root.clone() } else { std::path::absolute(&root).unwrap_or(root) })
}

/// The wgpu (Vulkan / DX12 / Metal) device — every GPU vendor and platform.
#[must_use]
pub fn wgpu_device() -> burn::tensor::Device {
    configure_runtime();
    burn::tensor::Device::wgpu(burn::tensor::DeviceKind::default())
}

/// One GPU runtime that can reach the card.
#[derive(Debug, Clone)]
pub struct GpuCandidate {
    /// Stable name (`"wgpu"`, `"cuda"`, `"rocm"`), the persisted key.
    pub name: &'static str,
    /// Its device.
    pub device: burn::tensor::Device,
}

/// The GPU runtimes compiled in, in preference order for a tie (vendor
/// runtimes first, then the portable one). Whether each actually works on
/// this machine is [`gpu_race`]'s question.
#[must_use]
pub fn gpu_candidates() -> Vec<GpuCandidate> {
    gpu_candidates_with(vendor_driver_present)
}

/// Like [`gpu_candidates`] but with an injectable vendor-presence predicate
/// (`#[cfg(test)]` seam: tests pass a mock to simulate a GPU-less machine
/// without removing hardware).
fn gpu_candidates_with(vendor_ok: fn(&str) -> bool) -> Vec<GpuCandidate> {
    let mut v = Vec::new();
    #[cfg(feature = "cuda")]
    if vendor_ok("cuda") {
        v.push(GpuCandidate {
            name: "cuda",
            device: cuda_device(),
        });
    }
    #[cfg(feature = "rocm")]
    if vendor_ok("rocm") {
        v.push(GpuCandidate {
            name: "rocm",
            device: rocm_device(),
        });
    }
    if inventory().has_gpu() {
        v.push(GpuCandidate {
            name: "wgpu",
            device: wgpu_device(),
        });
    }
    v
}

/// The runtime `device` belongs to ([`GpuCandidate::name`]), for whatever is
/// saved per runtime. Asked of a device in use, so nothing is raced for it:
/// [`gpu_race`] took most of a model's first load (6 s of 9) to name the
/// device the caller had chosen.
#[must_use]
pub fn runtime_name(device: &burn::tensor::Device) -> &'static str {
    if is_flex(device) {
        return "host";
    }
    gpu_candidates().into_iter().find(|c| c.device == *device).map_or("gpu", |c| c.name)
}

/// Is the vendor's kernel driver module loaded on this machine?
///
/// - `"cuda"`: checks `/sys/module/nvidia/version`
/// - `"rocm"`: checks `/sys/module/amdgpu/version`
///
/// Returns `true` for any unknown name (future-proofing). Returns `false`
/// when the version file is missing or unreadable, which omits that vendor's
/// candidate: conservative by design — an unusable vendor handle would only
/// be caught later at race/probe time, so we prefer racing on what remains.
fn vendor_driver_present(name: &str) -> bool {
    let path = match name {
        "cuda" => "/sys/module/nvidia/version",
        "rocm" => "/sys/module/amdgpu/version",
        _ => return true,
    };
    std::fs::metadata(path).is_ok()
}

/// The outcome of the runtime race.
#[derive(Debug, Clone)]
pub struct GpuRace {
    /// The device [`gpu_device`] hands out.
    pub winner: burn::tensor::Device,
    /// Its name ([`GpuCandidate::name`]).
    pub name: &'static str,
    /// Milliseconds per probe for each runtime that ran (empty when the
    /// decision came from the persisted cache or there was one candidate).
    pub times: Vec<(&'static str, f64)>,
}

/// The decode-shaped probe: a chain of layers of `[1, d]` activations
/// through `[d, d]` weights with the small elementwise ops between them —
/// what one token of a transformer asks of a runtime (launch overhead and
/// weight bandwidth both), read back once at the end. `None` when the
/// runtime cannot run it (missing driver library, failed compile).
fn race_probe(device: &burn::tensor::Device) -> Option<f64> {
    use burn::tensor::{Distribution, Tensor};
    let device = device.clone();
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        // Eight distinct 3072² weights (~80 MB packed): past any card's L2,
        // so the probe pays weight bandwidth as a model does.
        let d = 3072;
        let layers = 24;
        let ctx = 256;
        let dtype = float_dtype(&device);
        // Block-quantized, as a quantized checkpoint's linears sit on a GPU
        // (onboard::weights), and projected through the same op.
        let ws: Vec<Tensor<2>> = (0..8)
            .map(|_| {
                let w = Tensor::<2>::random(
                    [d, d],
                    Distribution::Uniform(-0.02, 0.02),
                    (&device, dtype),
                );
                crate::quant::quantize_weight(crate::quant::QuantPolicy::Q8, w)
            })
            .collect();
        let x0 = Tensor::<2>::random([1, d], Distribution::Uniform(-1.0, 1.0), (&device, dtype));
        // An attention read: one query row against a cached context.
        let kv = Tensor::<2>::random([ctx, d], Distribution::Uniform(-1.0, 1.0), (&device, dtype));
        let step = || {
            let mut x = x0.clone();
            for l in 0..layers {
                let n = x
                    .clone()
                    .powf_scalar(2.0)
                    .mean_dim(1)
                    .add_scalar(1e-6)
                    .sqrt();
                let h = crate::nn::project_for_race(x.clone() / n, ws[l % 8].clone());
                let a = burn::tensor::activation::softmax(
                    h.clone().matmul(kv.clone().transpose()).mul_scalar(0.02),
                    1,
                )
                .matmul(kv.clone());
                x = x + burn::tensor::activation::silu(h.clone()) * h + a.mul_scalar(0.01);
            }
            let _ = x.into_data();
        };
        step();
        step();
        let mut best = f64::INFINITY;
        for _ in 0..9 {
            let t = std::time::Instant::now();
            step();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        best
    }));
    run.ok().filter(|t| t.is_finite())
}

/// The persisted race winner without racing (`None` when never raced).
fn gpu_race_cached() -> Option<burn::tensor::Device> {
    let cands = gpu_candidates();
    let names: Vec<&str> = cands.iter().map(|c| c.name).collect();
    let adapter = inventory()
        .gpus
        .first()
        .map(|g| format!("{}-{:?}", g.name, g.backend))
        .unwrap_or_default();
    let key = race_key(&names, &adapter);
    let name = crate::persist::read(&key)?;
    cands
        .into_iter()
        .find(|c| c.name == name.trim())
        .map(|c| c.device)
}

/// Read the version of the first NVIDIA kernel module found
/// (`/sys/module/nvidia/version`). Returns `None` when the module is not
/// loaded or the file is unreadable — the key then falls back to the
/// driver-agnostic form (a driver update after a cached race will re-race).
fn nvidia_driver_version() -> Option<String> {
    let v = std::fs::read_to_string("/sys/module/nvidia/version").ok()?;
    let v = v.trim().to_string();
    if v.is_empty() { None } else { Some(v) }
}

/// Stable key for the GPU race, scoped to candidate names, adapter identity
/// *and* driver version (so a driver update invalidates the cached winner).
fn race_key(names: &[&str], adapter: &str) -> String {
    let driver = nvidia_driver_version()
        .or_else(|| {
            std::fs::read_to_string("/sys/module/amdgpu/version")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default();
    format!("gpu-race-v4-{}-{}-{}", names.join("+"), adapter, driver)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Race the compiled GPU runtimes once (per machine + adapter + driver,
/// persisted) and keep the fastest.
pub fn gpu_race() -> &'static GpuRace {
    configure_runtime();
    static RACE: OnceCell<GpuRace> = OnceCell::new();
    RACE.get_or_init(|| {
        let cands = gpu_candidates();
        let fallback = || GpuRace {
            winner: wgpu_device(),
            name: "wgpu",
            times: Vec::new(),
        };
        if cands.len() <= 1 {
            return cands.into_iter().next().map_or_else(fallback, |c| GpuRace {
                winner: c.device,
                name: c.name,
                times: Vec::new(),
            });
        }
        let names: Vec<&str> = cands.iter().map(|c| c.name).collect();
        let adapter = inventory()
            .gpus
            .first()
            .map(|g| format!("{}-{:?}", g.name, g.backend))
            .unwrap_or_default();
        let key = race_key(&names, &adapter);
        if let Some(name) = crate::persist::read(&key)
            && let Some(c) = cands.iter().find(|c| c.name == name.trim())
        {
            return GpuRace {
                winner: c.device.clone(),
                name: c.name,
                times: Vec::new(),
            };
        }
        let times: Vec<(&'static str, f64)> = cands
            .iter()
            .filter_map(|c| race_probe(&c.device).map(|t| (c.name, t)))
            .collect();
        let Some(&(name, _)) = times.iter().min_by(|a, b| a.1.total_cmp(&b.1)) else {
            return fallback();
        };
        crate::persist::write(&key, name);
        let winner = cands
            .iter()
            .find(|c| c.name == name)
            .map_or_else(wgpu_device, |c| c.device.clone());
        GpuRace {
            winner,
            name,
            times,
        }
    })
}

/// Raise every cubecl device-server thread ("DSD-*") above the compute
/// pools.
///
/// Those threads encode command buffers, submit to the driver, and
/// signal readback-map completions — microseconds of CPU each — but at
/// normal priority they starve behind the trunk's spinning gemm workers:
/// measured, a remote FFN group whose kernels total well under 1 ms still
/// held its caller ~26 ms at the fence, and the wait tracked scheduler
/// quanta, not GPU time. Call after model load (the servers spawn on first
/// device use); repeat calls are cheap and idempotent.
pub const fn boost_device_server_threads() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
        unsafe extern "system" {
            fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> isize;
            fn Thread32First(snap: isize, entry: *mut ThreadEntry32) -> i32;
            fn Thread32Next(snap: isize, entry: *mut ThreadEntry32) -> i32;
            fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
            fn GetThreadDescription(handle: isize, desc: *mut *mut u16) -> i32;
            fn SetThreadPriority(handle: isize, priority: i32) -> i32;
            fn CloseHandle(handle: isize) -> i32;
            fn GetCurrentProcessId() -> u32;
            fn LocalFree(mem: isize) -> isize;
        }
        #[repr(C)]
        struct ThreadEntry32 {
            size: u32,
            usage: u32,
            thread_id: u32,
            owner_pid: u32,
            base_pri: i32,
            delta_pri: i32,
            flags: u32,
        }
        const TH32CS_SNAPTHREAD: u32 = 0x4;
        const THREAD_SET_INFORMATION: u32 = 0x20;
        const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x800;
        const ABOVE_NORMAL: i32 = 1;

        let pid = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == -1 || snap == 0 {
            return;
        }
        let mut entry = ThreadEntry32 {
            size: size_of::<ThreadEntry32>() as u32,
            usage: 0,
            thread_id: 0,
            owner_pid: 0,
            base_pri: 0,
            delta_pri: 0,
            flags: 0,
        };
        let mut boosted = 0u32;
        let mut ok = Thread32First(snap, &raw mut entry);
        while ok != 0 {
            if entry.owner_pid == pid {
                let h = OpenThread(
                    THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
                    0,
                    entry.thread_id,
                );
                if h != 0 {
                    let mut desc: *mut u16 = std::ptr::null_mut();
                    if GetThreadDescription(h, &raw mut desc) >= 0 && !desc.is_null() {
                        let mut len = 0usize;
                        while *desc.add(len) != 0 {
                            len += 1;
                        }
                        let name = String::from_utf16_lossy(std::slice::from_raw_parts(desc, len));
                        if name.starts_with("DSD") {
                            SetThreadPriority(h, ABOVE_NORMAL);
                            boosted += 1;
                        }
                        LocalFree(desc as isize);
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &raw mut entry);
        }
        CloseHandle(snap);
        if boosted > 0 {
            eprintln!("[mummu] raised {boosted} device-server thread(s) above the compute pools");
        }
    }
}

/// Move a tensor to `device`, staging through host memory when both ends are
/// GPUs.
///
/// cubecl does not implement peer-to-peer transfer for wgpu: `comm_init` and
/// `send` on its server trait are `unimplemented!()`, so a direct
/// discrete-GPU -> integrated-GPU move panics with a bare "not implemented"
/// (cubecl-runtime `server/base.rs`). Staging through the host is the only
/// portable path, and it is what makes a placement spanning two GPUs work at
/// all.
///
/// A same-device move is a no-op, and a move with the host at either end is a
/// single transfer, so this costs nothing on the common paths.
#[must_use]
pub fn move_to<const D: usize>(
    tensor: burn::tensor::Tensor<D>,
    device: &burn::tensor::Device,
) -> burn::tensor::Tensor<D> {
    let from = tensor.device();
    if from == *device {
        return tensor;
    }
    if is_accelerator(&from) && is_accelerator(device) {
        return tensor.to_device(&cpu_device()).to_device(device);
    }
    tensor.to_device(device)
}

/// Is this an accelerator (as opposed to the host)? burn 0.22 selects
/// backends by runtime `Device` value and exposes no kind accessor, so the
/// debug form is the handle available.
fn is_accelerator(device: &burn::tensor::Device) -> bool {
    let name = format!("{device:?}");
    name.contains("Wgpu") || name.contains("Cuda") || name.contains("Rocm") || name.contains("Hip")
}

/// The integrated GPU, when one exists.
///
/// Addressed explicitly because [`gpu_device`] resolves to wgpu's default,
/// which is the *discrete* card on any machine that has one — so the
/// integrated adapter is invisible to a placement that only ever asks for
/// "the GPU", however much idle capacity it has.
#[must_use]
pub fn integrated_gpu_device() -> burn::tensor::Device {
    configure_runtime();
    burn::tensor::Device::wgpu(burn::tensor::DeviceKind::IntegratedGpu(0))
}

/// Does this machine expose an integrated GPU distinct from the discrete one?
#[must_use]
pub fn has_integrated_gpu() -> bool {
    inventory()
        .gpus
        .iter()
        .any(|g| g.device_type == wgpu::DeviceType::IntegratedGpu)
}

/// The CPU device (burn-flex: pure-Rust SIMD + gemm).
#[must_use]
pub fn cpu_device() -> burn::tensor::Device {
    burn::tensor::Device::flex()
}

/// Build rayon's global pool with `threads` workers pinned to the fastest
/// CPUs (highest `cpuinfo_max_freq`), and pin the calling thread there too.
/// On big.LITTLE phones the default pool lets work land on the little cores,
/// which makes CPU stages slow and their timings noisy.
///
/// Call once, before any parallel work. Returns the CPUs used; empty where
/// the frequencies can't be read (then nothing is pinned, the pool still
/// gets `threads` workers).
///
/// # Errors
/// The global pool was already built.
pub fn use_fast_cores(threads: usize) -> Result<Vec<usize>, rayon::ThreadPoolBuildError> {
    let cpus = fast_cpus(threads);
    let pin = {
        let cpus = cpus.clone();
        move || pin_to(&cpus)
    };
    pin();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(move |_| pin())
        .build_global()?;
    Ok(cpus)
}

/// A rayon pool of `threads` workers pinned to the slowest CPUs (the
/// complement of [`use_fast_cores`]'s set where frequencies are readable),
/// for work that can overlap the main pool's, such as the next sentence's
/// front end while the vocoder runs.
///
/// # Errors
/// The pool can't be built.
pub fn slow_pool(threads: usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    let mut all = fast_cpus(usize::MAX);
    all.reverse();
    let cpus: Vec<usize> = all.into_iter().take(threads).collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(move |_| pin_to(&cpus))
        .build()
}

#[allow(unused_variables)]
fn pin_to(cpus: &[usize]) {
    // macOS has no hard affinity: the user-interactive QoS class is the
    // hint that keeps compute workers on the P-cores.
    #[cfg(target_vendor = "apple")]
    // SAFETY: a plain call on the calling thread.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if !cpus.is_empty() {
        // SAFETY: a zeroed cpu_set_t is valid; the set lives on the stack
        // for the duration of the call.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

/// The CPUs this process may use now (its main thread's affinity: a pool's
/// threads are pinned to fewer). Empty where unknown.
#[must_use]
pub(crate) fn process_cpus() -> Vec<usize> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: a zeroed cpu_set_t is valid; the syscall writes at most its size.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(libc::getpid(), std::mem::size_of::<libc::cpu_set_t>(), &raw mut set) == 0 {
            return (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect();
        }
    }
    Vec::new()
}

/// The CPUs this process may use, fastest first ([`all_cpus_ranked`]): an app
/// in the background has fewer, and a thread cannot be pinned to the others.
#[must_use]
pub fn cpus_ranked() -> Vec<usize> {
    let (all, mine) = (all_cpus_ranked(), process_cpus());
    let usable: Vec<usize> = all.iter().copied().filter(|c| mine.contains(c)).collect();
    if usable.is_empty() { all } else { usable }
}

/// The machine's CPUs fastest first: by max frequency, then by last-level
/// cache size (a V-cache CCD beats its twin), then by index. Empty where
/// unreadable.
#[must_use]
pub(crate) fn all_cpus_ranked() -> Vec<usize> {
    let rd = |p: String| std::fs::read_to_string(p).ok();
    let llc = |c: usize| -> u64 {
        (0..8)
            .rev()
            .find_map(|i| {
                rd(format!(
                    "/sys/devices/system/cpu/cpu{c}/cache/index{i}/size"
                ))
            })
            .and_then(|s| s.trim().trim_end_matches('K').parse().ok())
            .unwrap_or(0)
    };
    let mut f: Vec<(u64, u64, usize)> = (0..1024)
        .map_while(|c| {
            rd(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            ))
            .and_then(|s| s.trim().parse().ok())
            .map(|hz: u64| (hz, llc(c), c))
        })
        .collect();
    f.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    f.into_iter().map(|(_, _, c)| c).collect()
}

/// A rayon pool with one worker pinned to each of `cpus` (unpinned with
/// `threads` workers where `cpus` is empty).
///
/// # Errors
/// The pool can't be built.
pub fn pinned_pool(
    cpus: Vec<usize>,
    threads: usize,
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    pinned_pool_with(cpus, threads, false)
}

/// [`pinned_pool`], its workers optionally demoted
/// ([`demote_current_thread`]): auto races both priorities for a graph's
/// pool and keeps the demoted one unless normal is measurably faster.
///
/// # Errors
/// The pool cannot be built.
pub fn pinned_pool_with(
    cpus: Vec<usize>,
    threads: usize,
    demote: bool,
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    let n = if cpus.is_empty() { threads } else { cpus.len() };
    pool_on(cpus, n, demote)
}

/// A rayon pool of `threads` workers that share `cpus` (any CPU: empty),
/// demoted or not ([`pinned_pool_with`]).
///
/// # Errors
/// The pool cannot be built.
pub(crate) fn pool_on(cpus: Vec<usize>, threads: usize, demote: bool) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .start_handler(move |_| {
            pin_to(&cpus);
            if demote {
                let _ = demote_current_thread();
            }
        })
        // Its heap is kept for the next thread, with all its pages.
        .exit_handler(|_| crate::flex::empty_heap())
        .build()
}

/// Put the calling thread in the scheduler's idle class (Linux / Android:
/// it runs only on cycles nothing else wants), `BELOW_NORMAL` on Windows,
/// nothing elsewhere. Lowering one's own priority needs no privilege.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[must_use]
pub fn demote_current_thread() -> bool {
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: pid 0 is the calling thread; `param` is a valid stack local.
    unsafe { libc::sched_setscheduler(0, libc::SCHED_IDLE, &raw const param) == 0 }
}

/// Is the calling thread in the idle class ([`demote_current_thread`])?
#[must_use]
pub(crate) fn demoted() -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: a plain query about the calling thread.
    unsafe {
        libc::sched_getscheduler(0) == libc::SCHED_IDLE
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    false
}

/// Windows: `BELOW_NORMAL`.
#[cfg(windows)]
#[must_use]
pub fn demote_current_thread() -> bool {
    #[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(handle: isize, priority: i32) -> i32;
    }
    // SAFETY: kernel32 calls on the current thread's pseudo handle;
    // -1 = THREAD_PRIORITY_BELOW_NORMAL.
    unsafe { SetThreadPriority(GetCurrentThread(), -1) != 0 }
}

/// Elsewhere: nothing to do.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
#[must_use]
pub const fn demote_current_thread() -> bool {
    false
}

/// Sizes of the CPU performance tiers, fastest first: frequency clusters
/// where sysfs says (big / mid / little on Android, one per CCD only when
/// their clocks differ), the P / E levels on macOS, else one tier of every
/// CPU. A thread-count race tries each cumulative boundary.
#[must_use]
pub fn core_tiers() -> Vec<usize> {
    #[cfg(target_vendor = "apple")]
    {
        let level = |i: u32| -> Option<usize> {
            let name = std::ffi::CString::new(format!("hw.perflevel{i}.logicalcpu")).ok()?;
            let mut v: libc::c_int = 0;
            let mut len = std::mem::size_of::<libc::c_int>();
            // SAFETY: `v` and `len` are valid for the call.
            let r = unsafe { libc::sysctlbyname(name.as_ptr(), (&raw mut v).cast(), &raw mut len, std::ptr::null_mut(), 0) };
            (r == 0 && v > 0).then(|| v as usize)
        };
        let t: Vec<usize> = (0..4).map_while(level).collect();
        if !t.is_empty() {
            return t;
        }
    }
    let freq = |c: usize| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).unwrap_or_default()
    };
    let ranked = cpus_ranked();
    let mut tiers: Vec<usize> = Vec::new();
    for (i, &c) in ranked.iter().enumerate() {
        if i == 0 || freq(c) != freq(ranked[i - 1]) {
            tiers.push(0);
        }
        *tiers.last_mut().expect("pushed") += 1;
    }
    if tiers.is_empty() {
        tiers.push(std::thread::available_parallelism().map_or(4, std::num::NonZero::get));
    }
    tiers
}

/// The `n` CPUs with the highest max frequency (ties by index).
fn fast_cpus(n: usize) -> Vec<usize> {
    let mut f: Vec<(u64, usize)> = (0..1024)
        .map_while(|c| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .map(|hz: u64| (hz, c))
        })
        .collect();
    f.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    f.into_iter().take(n).map(|(_, c)| c).collect()
}

/// Is `device` the burn-flex host? The host-only fast paths (fused GDN
/// step, packed GEMM) gate on this so accelerator tensors never take a
/// route whose extension impl exists only for `Flex`.
#[must_use]
pub fn is_flex(device: &burn::tensor::Device) -> bool {
    *device == cpu_device()
}

/// The CUDA device (feature `cuda`). NVRTC compiles kernels at runtime — the
/// WSL2-container GPU path where no correct Vulkan reaches the process.
#[cfg(feature = "cuda")]
#[must_use]
pub fn cuda_device() -> burn::tensor::Device {
    configure_runtime();
    burn::tensor::Device::cuda(0)
}

/// The ROCm/HIP device (feature `rocm`): AMD's vendor runtime, raced
/// against wgpu exactly as CUDA is on NVIDIA.
#[cfg(feature = "rocm")]
#[must_use]
pub fn rocm_device() -> burn::tensor::Device {
    configure_runtime();
    burn::tensor::Device::rocm(0)
}

/// The float dtype mummu creates tensors with **on `device`**.
///
/// burn 0.22 moved the element type off the backend type and onto the device
/// as a runtime setting ([`burn::tensor::Device::configure`]), so the precision
/// a model runs in is a property of the device it was handed - not of a type
/// alias, and not of a process-wide constant. Reading it back here is what lets
/// one process hold an f16 GPU device beside an f32 host device, which the 0.21
/// `Gpu`/`GpuF16` alias split could not express at all.
///
/// Tensor-creation sites still name a dtype **explicitly** - the 0.21 rationale
/// is unchanged. What changed is where the answer comes from.
#[must_use]
pub fn float_dtype(device: &burn::tensor::Device) -> burn::tensor::DType {
    let dtype: burn::tensor::DType = device.settings().float_dtype.into();
    debug_assert!(
        dtype.is_float(),
        "a device's float setting must be a float dtype, got {dtype:?}"
    );
    dtype
}

/// Int dtype counterpart of [`float_dtype`], read from the same device.
#[must_use]
pub fn int_dtype(device: &burn::tensor::Device) -> burn::tensor::DType {
    let dtype: burn::tensor::DType = device.settings().int_dtype.into();
    debug_assert!(
        dtype.is_int(),
        "a device's int setting must be an int dtype, got {dtype:?}"
    );
    dtype
}

/// A GPU device configured to compute in **f16**.
///
/// The 0.22 replacement for the `GpuF16` type alias. Device settings lock on
/// first use and cannot be changed afterwards, so this must run before any
/// tensor exists on the discrete GPU - which is why every f16 gate lives in its
/// own test binary, exactly as it did under the one-alias-per-process rule.
///
/// # Errors
///
/// `AlreadyInitialized` when the device has already computed something, and an
/// unsupported-dtype error when the adapter cannot do f16 at all (check
/// [`DeviceInventory::any_shader_f16`] first).
///
/// # Panics
///
/// Only on an internal invariant that cannot fail: the device handed back
/// is asserted to be f16, and both branches above return early otherwise.
pub fn gpu_device_f16() -> Result<burn::tensor::Device, burn::tensor::DeviceError> {
    configure_runtime();
    // Not `gpu_device()`: an unraced process would lock the winner at f32
    // while racing. The persisted winner when there is one, else wgpu.
    let mut device = gpu_race_cached().unwrap_or_else(wgpu_device);
    match device.configure((burn::tensor::FloatDType::F16, burn::tensor::IntDType::I32)) {
        Ok(()) => {}
        // Idempotent on purpose: several f16 gates share one process, and the
        // second caller must get the same device rather than an error - but
        // ONLY when the lock actually landed on f16. An f32-locked device is
        // reported, never handed back wearing an f16 label (the 2026-07-11
        // mislabelling bug is exactly this branch going the other way).
        Err(e) => {
            if float_dtype(&device) != burn::tensor::DType::F16 {
                return Err(e);
            }
        }
    }
    assert_eq!(
        float_dtype(&device),
        burn::tensor::DType::F16,
        "gpu_device_f16 must return an f16 device or an error, never an f32 device"
    );
    Ok(device)
}

/// One enumerated GPU adapter, as reported by wgpu.
#[derive(Debug, Clone)]
pub struct GpuAdapter {
    /// Driver-reported adapter name, e.g. `"NVIDIA GeForce RTX 4070 Ti SUPER"`.
    pub name: String,
    /// Graphics API carrying this adapter (`Vulkan`, `Dx12`, `Metal`, ...).
    pub backend: wgpu::Backend,
    /// Discrete / integrated / virtual — never [`wgpu::DeviceType::Cpu`]
    /// (software rasterizers are filtered out of the inventory).
    pub device_type: wgpu::DeviceType,
    /// Does this adapter advertise `SHADER_F16` (native f16 shader arithmetic)?
    pub shader_f16: bool,
    /// Largest single buffer this adapter permits — a hard bound the placement
    /// planner respects per tensor/shard. (True VRAM capacity is NOT exposed
    /// portably by wgpu; querying it per-API via wgpu-hal is a P6 follow-up.)
    pub max_buffer_bytes: u64,
    /// Dedicated video memory (true VRAM capacity) — the P6 planner's fit
    /// budget. wgpu exposes no portable query (gfx-rs/wgpu#2447), so this is
    /// filled per-OS and matched to the wgpu adapter by name, covering
    /// every API's view of the same card: DXGI `DedicatedVideoMemory` on
    /// Windows, Vulkan device-local memory heaps on Linux, Metal's
    /// recommended working set for a discrete GPU on macOS. `None` where
    /// no query exists or the memory is unified/shared.
    /// Integrated GPUs legitimately report small values here — their real
    /// budget is shared system RAM ([`CpuInfo::total_ram_bytes`]).
    pub vram_bytes: Option<u64>,
}

/// The host CPU as a compute device (the `burn-flex` target and the P6
/// offload pool).
#[derive(Debug, Clone)]
pub struct CpuInfo {
    /// Logical cores (SMT threads) available to this process; at least 1.
    pub logical_cores: usize,
    /// Total physical RAM; `None` where no query is implemented yet.
    pub total_ram_bytes: Option<u64>,
}

impl Default for CpuInfo {
    fn default() -> Self {
        Self {
            logical_cores: 1,
            total_ram_bytes: None,
        }
    }
}

/// Every hardware GPU visible to wgpu plus the host CPU, enumerated once per
/// process — the device set the P6 hardware planner (and app settings UIs)
/// read.
#[derive(Debug, Clone, Default)]
pub struct DeviceInventory {
    /// Hardware adapters across the primary graphics APIs. The same physical
    /// card appears once per API that exposes it (e.g. Vulkan AND DX12) —
    /// deliberate, because features like `SHADER_F16` differ per API.
    pub gpus: Vec<GpuAdapter>,
    /// The host CPU (cores + RAM).
    pub cpu: CpuInfo,
}

impl DeviceInventory {
    /// Is at least one hardware GPU present (on any API)?
    #[must_use]
    pub const fn has_gpu(&self) -> bool {
        !self.gpus.is_empty()
    }

    /// Does any adapter advertise `SHADER_F16`? Gates [`gpu_device_f16`].
    #[must_use]
    pub fn any_shader_f16(&self) -> bool {
        self.gpus.iter().any(|g| g.shader_f16)
    }
}

/// Enumerate hardware adapters on `backends`. Cheap: adapter listing only, no
/// device creation. wgpu 29's enumeration is async, so block on it here.
fn enumerate(instance: &wgpu::Instance, backends: wgpu::Backends) -> Vec<GpuAdapter> {
    let vram = vram_by_adapter_name();
    pollster::block_on(instance.enumerate_adapters(backends))
        .into_iter()
        .filter_map(|adapter| {
            let info = adapter.get_info();
            if matches!(info.device_type, wgpu::DeviceType::Cpu) {
                return None; // software rasterizer, not a hardware GPU
            }
            let shader_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
            let vram_bytes = lookup_vram(&vram, &info.name);
            Some(GpuAdapter {
                name: info.name,
                backend: info.backend,
                device_type: info.device_type,
                shader_f16,
                max_buffer_bytes: adapter.limits().max_buffer_size,
                vram_bytes,
            })
        })
        .collect()
}

/// Find `name`'s dedicated VRAM in the per-OS `(adapter name, bytes)` table.
/// Driver stacks decorate the same card's name slightly differently per API
/// (e.g. a `(TM)` suffix), so fall back to a case-insensitive prefix match in
/// either direction when the exact name misses.
fn lookup_vram(table: &[(String, u64)], name: &str) -> Option<u64> {
    debug_assert!(!name.is_empty(), "wgpu adapters always carry a name");
    if let Some(&(_, bytes)) = table.iter().find(|(n, _)| n == name) {
        return Some(bytes);
    }
    let lower = name.to_lowercase();
    table
        .iter()
        .find(|(n, _)| {
            let n = n.to_lowercase();
            n.starts_with(&lower) || lower.starts_with(&n)
        })
        .map(|&(_, bytes)| bytes)
}

/// The last-level cache a weight on `adapter_name` can stay resident in,
/// bytes, or `None` when nothing will say.
///
/// CubeCL's device properties carry no cache size, so this asks the driver
/// where one will answer — the CUDA driver reports `L2_CACHE_SIZE` per
/// device, matched to the adapter by name, which covers NVIDIA cards under
/// every runtime — and otherwise falls back to a small table of parts whose
/// cache is a published, fixed number ([`l2_by_name`]). AMD's Infinity
/// Cache counts: it is the level a streamed weight would stay in, which is
/// the question the caller (the packed kernels' split prior) is asking.
/// `None` is honest, not a failure: the prior degrades to trying every
/// split and letting the race decide.
#[must_use]
pub fn l2_cache_bytes(adapter_name: &str) -> Option<u64> {
    lookup_vram(cuda_l2_by_name(), adapter_name).or_else(|| l2_by_name(adapter_name))
}

/// [`l2_cache_bytes`] from the part's name alone. Substring-matched,
/// most specific first (`4070 ti super` before `4070`), case-insensitively;
/// only parts whose cache size is fixed across every board carrying the
/// name are listed — a wrong-but-large answer would narrow the split race
/// past its winner, where `None` merely widens it.
fn l2_by_name(name: &str) -> Option<u64> {
    const MIB: u64 = 1 << 20;
    // (name fragment, MiB of last-level cache)
    const PARTS: &[(&str, u64)] = &[
        ("rtx 5090", 96), ("rtx 5080", 64), ("rtx 5070 ti", 48), ("rtx 5070", 48),
        ("rtx 4090", 72), ("rtx 4080", 64), ("rtx 4070 ti super", 48), ("rtx 4070 ti", 48),
        ("rtx 4070 super", 48), ("rtx 4070", 36), ("rtx 4060 ti", 32), ("rtx 4060", 24),
        ("rtx 3090", 6), ("rtx 3080", 5), ("rtx 3070", 4), ("rtx 3060", 3),
        ("h100", 50), ("a100", 40),
        ("rx 7900 xtx", 96), ("rx 7900 xt", 84), ("rx 7900 gre", 64), ("rx 7800 xt", 64),
        ("rx 7700 xt", 48), ("rx 7600", 32),
        ("rx 6950", 128), ("rx 6900", 128), ("rx 6800", 128), ("rx 6700", 96),
        ("rx 6650", 32), ("rx 6600", 32), ("rx 6500", 16),
        ("arc a770", 16), ("arc a750", 16), ("arc a380", 8), ("arc b580", 18),
    ];
    let lower = name.to_lowercase().replace("(tm)", "").replace("(r)", "");
    PARTS.iter().find(|(part, _)| lower.contains(part)).map(|&(_, mib)| mib * MIB)
}

/// The processor's L2 cache, bytes, read from the system: sysfs cache
/// topology on Linux/Android, `hw.l2cachesize` on Apple platforms. `None`
/// elsewhere (Windows has no one-call query worth hand-binding for a
/// prior).
#[must_use]
pub fn cpu_l2_cache_bytes() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        (0..8).find_map(|i| {
            let base = format!("/sys/devices/system/cpu/cpu0/cache/index{i}");
            let level: u32 = std::fs::read_to_string(format!("{base}/level")).ok()?.trim().parse().ok()?;
            if level != 2 {
                return None;
            }
            parse_cache_size(&std::fs::read_to_string(format!("{base}/size")).ok()?)
        })
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `v` and `len` are valid for the call; the name is a
        // NUL-terminated literal.
        let r = unsafe {
            libc::sysctlbyname(c"hw.l2cachesize".as_ptr(), (&raw mut v).cast(), &raw mut len, std::ptr::null_mut(), 0)
        };
        (r == 0 && v > 0).then_some(v)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    None
}

/// A sysfs cache size (`"1024K"`, `"32M"`) in bytes.
fn parse_cache_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (digits, scale) = match s.strip_suffix('K') {
        Some(d) => (d, 1 << 10),
        None => match s.strip_suffix('M') {
            Some(d) => (d, 1 << 20),
            None => (s, 1),
        },
    };
    digits.trim().parse::<u64>().ok().map(|n| n * scale).filter(|&b| b > 0)
}

/// Every CUDA device's `(name, L2 bytes)`, asked of the driver once.
/// Empty where the driver library is absent — the same degrade-to-nothing
/// contract as NVML in [`crate::vram`].
fn cuda_l2_by_name() -> &'static [(String, u64)] {
    static TABLE: OnceCell<Vec<(String, u64)>> = OnceCell::new();
    TABLE.get_or_init(cuda_driver::l2_by_name)
}

/// The CUDA driver, loaded by hand for one attribute query: NVML does not
/// report L2 size, `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)`
/// does. Loaded at runtime like NVML so a machine without an NVIDIA driver
/// degrades to an empty table, never a failed process start.
mod cuda_driver {
    /// `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`.
    const L2_CACHE_SIZE: i32 = 37;

    type CuInit = unsafe extern "C" fn(u32) -> i32;
    type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;
    type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
    type CuDeviceGetName = unsafe extern "C" fn(*mut core::ffi::c_char, i32, i32) -> i32;
    type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;

    /// Walk the driver's devices through `symbol`, its one lookup door.
    /// Any failure along the way empties the table rather than guessing.
    fn walk(symbol: &dyn Fn(&core::ffi::CStr) -> Option<*mut core::ffi::c_void>) -> Vec<(String, u64)> {
        // SAFETY: each symbol is transmuted to the driver ABI's signature
        // for that name; a missing symbol stops the walk before any call.
        unsafe {
            let Some(init) = symbol(c"cuInit") else { return Vec::new() };
            let init: CuInit = core::mem::transmute(init);
            if init(0) != 0 {
                return Vec::new();
            }
            let (Some(count), Some(get), Some(name_of), Some(attr)) = (
                symbol(c"cuDeviceGetCount"),
                symbol(c"cuDeviceGet"),
                symbol(c"cuDeviceGetName"),
                symbol(c"cuDeviceGetAttribute"),
            ) else {
                return Vec::new();
            };
            let count: CuDeviceGetCount = core::mem::transmute(count);
            let get: CuDeviceGet = core::mem::transmute(get);
            let name_of: CuDeviceGetName = core::mem::transmute(name_of);
            let attr: CuDeviceGetAttribute = core::mem::transmute(attr);
            let mut n = 0i32;
            if count(&raw mut n) != 0 || n <= 0 {
                return Vec::new();
            }
            (0..n)
                .filter_map(|i| {
                    let mut dev = 0i32;
                    if get(&raw mut dev, i) != 0 {
                        return None;
                    }
                    let mut buf = [0u8; 256];
                    if name_of(buf.as_mut_ptr().cast(), buf.len() as i32, dev) != 0 {
                        return None;
                    }
                    let name = core::ffi::CStr::from_bytes_until_nul(&buf).ok()?.to_str().ok()?.to_owned();
                    let mut l2 = 0i32;
                    if attr(&raw mut l2, L2_CACHE_SIZE, dev) != 0 || l2 <= 0 {
                        return None;
                    }
                    Some((name, l2 as u64))
                })
                .collect()
        }
    }

    #[cfg(windows)]
    pub fn l2_by_name() -> Vec<(String, u64)> {
        #[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
        unsafe extern "system" {
            fn LoadLibraryA(name: *const core::ffi::c_char) -> *mut core::ffi::c_void;
            fn GetProcAddress(module: *mut core::ffi::c_void, name: *const core::ffi::c_char) -> *mut core::ffi::c_void;
        }
        // SAFETY: plain library load + symbol lookup by NUL-terminated name.
        unsafe {
            let module = LoadLibraryA(c"nvcuda.dll".as_ptr());
            if module.is_null() {
                return Vec::new();
            }
            walk(&|name| {
                let p = GetProcAddress(module, name.as_ptr());
                (!p.is_null()).then_some(p)
            })
        }
    }

    #[cfg(unix)]
    pub fn l2_by_name() -> Vec<(String, u64)> {
        // `dlopen`/`dlsym` declared by hand, as in `crate::vram`.
        unsafe extern "C" {
            fn dlopen(filename: *const core::ffi::c_char, flags: i32) -> *mut core::ffi::c_void;
            fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
        }
        const RTLD_LAZY: i32 = 1;
        // SAFETY: plain library load + symbol lookup by NUL-terminated name;
        // a missing library returns null and the walk never starts.
        unsafe {
            let module = dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY);
            if module.is_null() {
                return Vec::new();
            }
            walk(&|name| {
                let p = dlsym(module, name.as_ptr());
                (!p.is_null()).then_some(p)
            })
        }
    }

    #[cfg(not(any(windows, unix)))]
    pub fn l2_by_name() -> Vec<(String, u64)> {
        Vec::new()
    }
}

/// Minimal hand-bound slice of the DXGI 1.1 COM ABI — the one Windows API
/// that reports true VRAM capacity for every GPU regardless of which graphics
/// API wgpu reached it through. Bound by hand because `windows-sys` 0.60+
/// dropped COM interface bindings and the full `windows` crate is a heavy
/// dependency for two vtable calls. The ABI is frozen (shipped with Windows 7,
/// 2009): vtables are declared slot-exact below and the dev-box unit test
/// (`windows_discrete_adapters_report_plausible_vram`) cross-checks the
/// numbers against reality.
#[cfg(windows)]
mod dxgi {
    use core::ffi::c_void;

    #[repr(C)]
    pub struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    /// `IID_IDXGIFactory1` = `{770aae78-f26f-4dba-a829-253c83d1b387}`.
    pub const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    pub const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002_u32 as i32;

    /// `IID_IDXGIAdapter3` = `{645967a4-1392-4310-a798-8053ce3e93fd}`. The
    /// interface that reports the OS's *current* video-memory budget for
    /// this process, which is what shrinks when another process takes VRAM.
    pub const IID_IDXGI_ADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    /// `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` — the adapter's own VRAM, as
    /// opposed to system memory it may spill into.
    pub const MEMORY_SEGMENT_LOCAL: u32 = 0;

    /// `DXGI_QUERY_VIDEO_MEMORY_INFO`, verbatim layout.
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub struct QueryVideoMemoryInfo {
        /// Bytes the OS is currently willing to let this process use.
        pub budget: u64,
        /// Bytes this process currently has resident.
        pub current_usage: u64,
        pub available_for_reservation: u64,
        pub current_reservation: u64,
    }

    /// `IDXGIAdapter3`'s vtable. Slot arithmetic, in order: IUnknown (3),
    /// IDXGIObject (4), IDXGIAdapter (3), IDXGIAdapter1 (1: GetDesc1),
    /// IDXGIAdapter2 (1: GetDesc2), then IDXGIAdapter3's own six — of which
    /// `QueryVideoMemoryInfo` is the third. Getting this count wrong calls
    /// the wrong function pointer, so it is spelled out rather than padded.
    #[repr(C)]
    pub struct Adapter3Vtbl {
        _query_interface: usize,
        _add_ref: usize,
        pub release: unsafe extern "system" fn(*mut c_void) -> u32,
        _idxgi_object: [usize; 4],
        _idxgi_adapter: [usize; 3],
        _get_desc1: usize,
        _get_desc2: usize,
        _register_teardown: usize,
        _unregister_teardown: usize,
        pub query_video_memory_info:
            unsafe extern "system" fn(*mut c_void, u32, u32, *mut QueryVideoMemoryInfo) -> i32,
        _set_video_memory_reservation: usize,
        _register_budget_change: usize,
        _unregister_budget_change: usize,
    }

    /// `DXGI_ADAPTER_DESC1`, verbatim layout.
    #[repr(C)]
    pub struct AdapterDesc1 {
        pub description: [u16; 128],
        pub vendor_id: u32,
        pub device_id: u32,
        pub sub_sys_id: u32,
        pub revision: u32,
        pub dedicated_video_memory: usize,
        pub dedicated_system_memory: usize,
        pub shared_system_memory: usize,
        pub adapter_luid: [u32; 2],
        pub flags: u32,
    }

    /// `IDXGIFactory1`'s vtable: IUnknown (3 slots) + IDXGIObject (4) +
    /// IDXGIFactory (5) + IDXGIFactory1 (2). Uncalled slots are opaque.
    #[repr(C)]
    pub struct Factory1Vtbl {
        _query_interface: usize,
        _add_ref: usize,
        pub release: unsafe extern "system" fn(*mut c_void) -> u32,
        _idxgi_object: [usize; 4],
        _idxgi_factory: [usize; 5],
        pub enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
        _is_current: usize,
    }

    /// `IDXGIAdapter1`'s vtable: IUnknown (3) + IDXGIObject (4) +
    /// IDXGIAdapter (3) + IDXGIAdapter1 (1: GetDesc1).
    #[repr(C)]
    pub struct Adapter1Vtbl {
        pub query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        _add_ref: usize,
        pub release: unsafe extern "system" fn(*mut c_void) -> u32,
        _idxgi_object: [usize; 4],
        _idxgi_adapter: [usize; 3],
        pub get_desc1: unsafe extern "system" fn(*mut c_void, *mut AdapterDesc1) -> i32,
    }

    // raw-dylib: rustc generates the import stubs itself, so linking needs
    // no Windows SDK .lib at all — the same mechanism windows-sys uses.
    #[link(name = "dxgi.dll", kind = "raw-dylib", modifiers = "+verbatim")]
    unsafe extern "system" {
        pub fn CreateDXGIFactory1(riid: *const Guid, factory: *mut *mut c_void) -> i32;
    }

    /// The vtable pointer every COM object starts with.
    #[inline]
    pub unsafe fn vtbl<T>(object: *mut c_void) -> *const T {
        debug_assert!(!object.is_null(), "COM object must be live");
        // SAFETY: caller guarantees `object` is a live COM interface pointer;
        // its first field is the vtable pointer.
        unsafe { *object.cast::<*const T>() }
    }
}

/// Every adapter's `(name, dedicated video memory)` as DXGI reports it: one
/// factory, a bounded adapter walk, everything released before returning.
/// Failures degrade to an empty table (VRAM stays `None`), never to a panic —
/// this runs once at inventory time.
#[cfg(windows)]
fn vram_by_adapter_name() -> Vec<(String, u64)> {
    use dxgi::{Adapter1Vtbl, Factory1Vtbl};

    /// More adapters than any real machine exposes; bounds the walk.
    const MAX_ADAPTERS: u32 = 64;

    let mut factory: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: CreateDXGIFactory1 writes a factory pointer on success; checked
    // via the HRESULT before use.
    let hr = unsafe { dxgi::CreateDXGIFactory1(&dxgi::IID_IDXGI_FACTORY1, &mut factory) };
    if hr < 0 || factory.is_null() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for index in 0..MAX_ADAPTERS {
        let mut adapter: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: factory is the live IDXGIFactory1 created above;
        // EnumAdapters1 writes an adapter or returns DXGI_ERROR_NOT_FOUND.
        let hr = unsafe {
            ((*dxgi::vtbl::<Factory1Vtbl>(factory)).enum_adapters1)(factory, index, &mut adapter)
        };
        if hr == dxgi::DXGI_ERROR_NOT_FOUND {
            break;
        }
        if hr < 0 || adapter.is_null() {
            continue;
        }
        // SAFETY: adapter is the live IDXGIAdapter1 just handed out; GetDesc1
        // fills the struct; Release balances EnumAdapters1's reference.
        let (hr, desc) = unsafe {
            let mut desc = core::mem::zeroed::<dxgi::AdapterDesc1>();
            let hr = ((*dxgi::vtbl::<Adapter1Vtbl>(adapter)).get_desc1)(adapter, &mut desc);
            ((*dxgi::vtbl::<Adapter1Vtbl>(adapter)).release)(adapter);
            (hr, desc)
        };
        if hr < 0 {
            continue;
        }
        let len = desc
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.description.len());
        let name = String::from_utf16_lossy(&desc.description[..len]);
        let dedicated = desc.dedicated_video_memory as u64;
        // Negative space: skip software adapters (they report ~0 dedicated
        // VRAM; the "Microsoft Basic Render Driver") rather than risk mapping
        // a real card's lookup onto them.
        if !name.is_empty() && dedicated > 0 {
            out.push((name, dedicated));
        }
    }
    // SAFETY: Release on the factory created above.
    unsafe { ((*dxgi::vtbl::<Factory1Vtbl>(factory)).release)(factory) };
    debug_assert!(
        out.iter().all(|&(_, b)| b < 1u64 << 42),
        "implausible VRAM in the DXGI table: {out:?}"
    );
    out
}

/// Dedicated VRAM from Vulkan memory heaps `(size, flags)`: the sum of
/// `DEVICE_LOCAL` heaps the host cannot map. A discrete card's VRAM heap is
/// exactly that; its host-visible system heap and any small resizable-BAR
/// window are excluded. An integrated GPU's only device-local heap is
/// host-visible shared RAM, so it sums to zero and reports `None` — its real
/// budget is system RAM, as [`GpuAdapter::vram_bytes`] documents.
#[cfg(any(target_os = "linux", test))]
fn heap_vram(heaps: &[(u64, u32)]) -> Option<u64> {
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`. Host visibility is a memory
    /// *type* property, not a heap flag, so the caller passes only heaps
    /// no host-visible type points at; this stays the pure sum.
    const DEVICE_LOCAL: u32 = 0x1;
    let total: u64 = heaps.iter().filter(|&&(_, f)| f & DEVICE_LOCAL != 0).map(|&(s, _)| s).sum();
    (total > 0).then_some(total)
}

/// Linux VRAM from Vulkan memory heaps, hand-bound through `dlopen` the
/// same way `vram.rs` binds NVML: no new dependency, and a machine without
/// a Vulkan loader (or with only integrated graphics) degrades to an empty
/// table, never a panic. This runs once at inventory time.
#[cfg(target_os = "linux")]
fn vram_by_adapter_name() -> Vec<(String, u64)> {
    use core::ffi::{c_char, c_int, c_void};

    // `dlopen`/`dlsym` declared by hand, as in `vram.rs`.
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_LAZY: c_int = 1;

    /// `VkInstanceCreateInfo`, verbatim layout (all counts zero: no layers,
    /// no extensions — enumeration needs neither).
    #[repr(C)]
    #[derive(Default)]
    struct InstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const c_void,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    /// `VkPhysicalDeviceMemoryProperties`, verbatim layout.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MemoryProperties {
        memory_type_count: u32,
        memory_types: [MemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [MemoryHeap; 16],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MemoryType {
        property_flags: u32,
        heap_index: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MemoryHeap {
        size: u64,
        flags: u32,
    }

    type CreateInstance = unsafe extern "C" fn(*const InstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type DestroyInstance = unsafe extern "C" fn(*mut c_void, *const c_void);
    type EnumerateDevices = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    /// `VkPhysicalDeviceProperties` is ~800 bytes of limits after the name;
    /// the driver writes the whole struct, so hand it an oversized buffer
    /// and read `deviceType` (offset 16) and `deviceName` (offset 20).
    type GetProperties = unsafe extern "C" fn(*mut c_void, *mut u8);
    type GetMemoryProperties = unsafe extern "C" fn(*mut c_void, *mut MemoryProperties);

    /// `VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO`.
    const INSTANCE_CREATE_INFO: u32 = 1;
    /// `VK_PHYSICAL_DEVICE_TYPE_CPU` — a software rasterizer, not a GPU.
    const DEVICE_TYPE_CPU: u32 = 4;
    /// `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`.
    const HOST_VISIBLE: u32 = 0x2;
    /// More devices than any real machine exposes; bounds the walk.
    const MAX_DEVICES: u32 = 64;

    // SAFETY: literal NUL-terminated names; every pointer is null-checked
    // before use, every Vulkan result checked before its outputs are read,
    // and the instance is destroyed on every path past creation.
    unsafe {
        let module = dlopen(c"libvulkan.so.1".as_ptr(), RTLD_LAZY);
        if module.is_null() {
            return Vec::new();
        }
        let symbol = |name: &core::ffi::CStr| {
            let p = dlsym(module, name.as_ptr());
            (!p.is_null()).then_some(p)
        };
        let (Some(create), Some(destroy), Some(enumerate), Some(properties), Some(memory)) = (
            symbol(c"vkCreateInstance").map(|p| core::mem::transmute::<*mut c_void, CreateInstance>(p)),
            symbol(c"vkDestroyInstance").map(|p| core::mem::transmute::<*mut c_void, DestroyInstance>(p)),
            symbol(c"vkEnumeratePhysicalDevices").map(|p| core::mem::transmute::<*mut c_void, EnumerateDevices>(p)),
            symbol(c"vkGetPhysicalDeviceProperties").map(|p| core::mem::transmute::<*mut c_void, GetProperties>(p)),
            symbol(c"vkGetPhysicalDeviceMemoryProperties")
                .map(|p| core::mem::transmute::<*mut c_void, GetMemoryProperties>(p)),
        ) else {
            return Vec::new();
        };
        let info = InstanceCreateInfo { s_type: INSTANCE_CREATE_INFO, ..Default::default() };
        let mut instance: *mut c_void = core::ptr::null_mut();
        if create(&info, core::ptr::null(), &raw mut instance) != 0 || instance.is_null() {
            return Vec::new();
        }
        let mut count = 0u32;
        let mut devices = vec![core::ptr::null_mut::<c_void>(); MAX_DEVICES as usize];
        let mut out = Vec::new();
        if enumerate(instance, &raw mut count, core::ptr::null_mut()) == 0 && count > 0 {
            count = count.min(MAX_DEVICES);
            if enumerate(instance, &raw mut count, devices.as_mut_ptr()) == 0 {
                for &device in devices.iter().take(count as usize) {
                    if device.is_null() {
                        continue;
                    }
                    let mut props = [0u8; 1024];
                    properties(device, props.as_mut_ptr());
                    let device_type = u32::from_ne_bytes(props[16..20].try_into().unwrap());
                    if device_type == DEVICE_TYPE_CPU {
                        continue;
                    }
                    let name_bytes = &props[20..276];
                    let len = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
                    let name = String::from_utf8_lossy(&name_bytes[..len]).into_owned();
                    let mut mem: MemoryProperties = core::mem::zeroed();
                    memory(device, &raw mut mem);
                    // Heaps a host-visible type points at are shared RAM or
                    // a BAR window, not dedicated VRAM; the rest go to the
                    // pure sum.
                    let host_visible: Vec<u32> = mem.memory_types[..(mem.memory_type_count as usize).min(32)]
                        .iter()
                        .filter(|t| t.property_flags & HOST_VISIBLE != 0)
                        .map(|t| t.heap_index)
                        .collect();
                    let heaps: Vec<(u64, u32)> = mem.memory_heaps[..(mem.memory_heap_count as usize).min(16)]
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !host_visible.contains(&(*i as u32)))
                        .map(|(_, h)| (h.size, h.flags))
                        .collect();
                    let all_heaps: Vec<(u64, u32)> = mem.memory_heaps[..(mem.memory_heap_count as usize).min(16)]
                        .iter()
                        .map(|h| (h.size, h.flags))
                        .collect();
                    if !name.is_empty() {
                        if let Some(bytes) = heap_vram(&heaps).or_else(|| heap_vram(&all_heaps)) {
                            out.push((name, bytes));
                        }
                    }
                }
            }
        }
        destroy(instance, core::ptr::null());
        debug_assert!(out.iter().all(|&(_, b)| b < 1u64 << 42), "implausible VRAM in the Vulkan table: {out:?}");
        out
    }
}

/// Whether a Metal device's working-set figure is dedicated VRAM worth
/// reporting: only a discrete (non-unified) device has any — unified
/// memory's budget is system RAM, as [`GpuAdapter::vram_bytes`] documents.
#[cfg(any(target_vendor = "apple", test))]
const fn metal_vram(unified: bool, working_set: u64) -> Option<u64> {
    if unified || working_set == 0 { None } else { Some(working_set) }
}

/// macOS VRAM from Metal, hand-bound through `dlopen` + `objc_msgSend`
/// the same way `vram.rs` binds NVML: no new dependency, and any failure
/// degrades to an empty table. Apple Silicon reports nothing here (unified
/// memory — the planner budgets it via RAM); a discrete GPU in an Intel
/// Mac reports its `recommendedMaxWorkingSetSize`.
#[cfg(target_vendor = "apple")]
fn vram_by_adapter_name() -> Vec<(String, u64)> {
    use core::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_LAZY: c_int = 1;

    type CopyAllDevices = unsafe extern "C" fn() -> *mut c_void;
    type MsgSend = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
    type SelRegister = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type MsgSendU64 = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64;
    type MsgSendBool = unsafe extern "C" fn(*mut c_void, *mut c_void) -> bool;
    type MsgSendUsize = unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize;
    type MsgSendAt = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void;

    // SAFETY: literal names; every pointer null-checked before use; the
    // device array from MTLCopyAllDevices is released before returning.
    unsafe {
        let metal = dlopen(c"/System/Library/Frameworks/Metal.framework/Metal".as_ptr(), RTLD_LAZY);
        let objc = dlopen(c"/usr/lib/libobjc.A.dylib".as_ptr(), RTLD_LAZY);
        if metal.is_null() || objc.is_null() {
            return Vec::new();
        }
        let symbol = |module: *mut c_void, name: &core::ffi::CStr| {
            let p = dlsym(module, name.as_ptr());
            (!p.is_null()).then_some(p)
        };
        let (Some(copy_all), Some(msg_send), Some(sel)) = (
            symbol(metal, c"MTLCopyAllDevices").map(|p| core::mem::transmute::<*mut c_void, CopyAllDevices>(p)),
            symbol(objc, c"objc_msgSend").map(|p| core::mem::transmute::<*mut c_void, MsgSend>(p)),
            symbol(objc, c"sel_registerName").map(|p| core::mem::transmute::<*mut c_void, SelRegister>(p)),
        ) else {
            return Vec::new();
        };
        let send_u64: MsgSendU64 = core::mem::transmute(msg_send);
        let send_bool: MsgSendBool = core::mem::transmute(msg_send);
        let send_usize: MsgSendUsize = core::mem::transmute(msg_send);
        let send_at: MsgSendAt = core::mem::transmute(msg_send);
        let devices = copy_all();
        if devices.is_null() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let count = send_usize(devices, sel(c"count".as_ptr())).min(64);
        for i in 0..count {
            let device = send_at(devices, sel(c"objectAtIndex:".as_ptr()), i);
            if device.is_null() {
                continue;
            }
            let unified = send_bool(device, sel(c"hasUnifiedMemory".as_ptr()));
            let working_set = send_u64(device, sel(c"recommendedMaxWorkingSetSize".as_ptr()));
            let Some(bytes) = metal_vram(unified, working_set) else { continue };
            let name_obj = msg_send(device, sel(c"name".as_ptr()));
            if name_obj.is_null() {
                continue;
            }
            let utf8 = msg_send(name_obj, sel(c"UTF8String".as_ptr())).cast::<c_char>();
            if utf8.is_null() {
                continue;
            }
            let name = core::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned();
            if !name.is_empty() {
                out.push((name, bytes));
            }
        }
        msg_send(devices, sel(c"release".as_ptr()));
        debug_assert!(out.iter().all(|&(_, b)| b < 1u64 << 42), "implausible VRAM in the Metal table: {out:?}");
        out
    }
}

#[cfg(not(any(windows, target_os = "linux", target_vendor = "apple")))]
const fn vram_by_adapter_name() -> Vec<(String, u64)> {
    Vec::new() // No per-OS VRAM query on this platform yet.
}

/// How much VRAM the OS is *currently* willing to give this process, and how
/// much of it we already hold.
///
/// This is the external-pressure signal: `budget` is not the card's size, it
/// is the driver's running allocation to this process, and it falls when
/// another process (a game, a second model, a browser compositing video)
/// takes memory. Placement uses it to decide how much of a model can stay
/// resident, and at what precision — see [`crate::mix`].
///
/// Distinct from the total in [`GpuAdapter::vram_bytes`], which never moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoMemory {
    /// Bytes the OS currently allows this process on the local segment.
    pub budget: u64,
    /// Bytes this process currently holds there.
    pub current_usage: u64,
}

impl VideoMemory {
    /// Headroom before the driver starts demoting our allocations. Saturating:
    /// usage legitimately exceeds budget when the OS has just cut it, and that
    /// means *zero* headroom, not a huge negative one.
    #[must_use]
    pub const fn headroom(self) -> u64 {
        self.budget.saturating_sub(self.current_usage)
    }
}

/// Query the discrete GPU's current video-memory budget.
///
/// Two things to know about the numbers. **`current_usage` is this process
/// only** — it reads 0 from a program that has allocated nothing, even while
/// the card is full. Other processes do not appear there; they appear as a
/// *smaller `budget`*, which is exactly the pressure signal we want.
/// **Adapter choice is by dedicated VRAM, not by budget**: an integrated
/// GPU's "local" segment is system RAM, so on this box the iGPU reports a
/// ~101 GiB budget and would win any largest-budget contest.
///
/// `None` when the platform or driver will not say (non-Windows today, or a
/// pre-DXGI-1.4 adapter). Callers must treat `None` as "no information" and
/// hold their current placement rather than assuming either plenty or
/// pressure — guessing in either direction is worse than not adapting.
#[cfg(windows)]
#[must_use]
pub fn video_memory() -> Option<VideoMemory> {
    use dxgi::{Adapter1Vtbl, Adapter3Vtbl, Factory1Vtbl};

    const MAX_ADAPTERS: u32 = 64;
    let mut factory: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: writes a factory pointer on success, checked via the HRESULT.
    let hr = unsafe { dxgi::CreateDXGIFactory1(&dxgi::IID_IDXGI_FACTORY1, &mut factory) };
    if hr < 0 || factory.is_null() {
        return None;
    }

    // (dedicated VRAM, budget) — the largest dedicated wins, see the note above.
    let mut best: Option<(u64, VideoMemory)> = None;
    for index in 0..MAX_ADAPTERS {
        let mut adapter: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: factory is the live IDXGIFactory1 created above.
        let hr = unsafe {
            ((*dxgi::vtbl::<Factory1Vtbl>(factory)).enum_adapters1)(factory, index, &mut adapter)
        };
        if hr == dxgi::DXGI_ERROR_NOT_FOUND {
            break;
        }
        if hr < 0 || adapter.is_null() {
            continue;
        }
        // SAFETY: `adapter` is a live IDXGIAdapter1. QueryInterface either
        // hands back a live IDXGIAdapter3 or leaves the pointer null; both
        // references are released before the loop continues.
        let info = unsafe {
            // The adapter's fixed VRAM, used only to tell discrete from
            // integrated; the budget itself comes from IDXGIAdapter3.
            let mut desc = core::mem::zeroed::<dxgi::AdapterDesc1>();
            let dedicated =
                if ((*dxgi::vtbl::<Adapter1Vtbl>(adapter)).get_desc1)(adapter, &mut desc) >= 0 {
                    desc.dedicated_video_memory as u64
                } else {
                    0
                };
            let mut adapter3: *mut core::ffi::c_void = core::ptr::null_mut();
            let hr = ((*dxgi::vtbl::<Adapter1Vtbl>(adapter)).query_interface)(
                adapter,
                &dxgi::IID_IDXGI_ADAPTER3,
                &mut adapter3,
            );
            let info = if hr >= 0 && !adapter3.is_null() {
                let mut info = dxgi::QueryVideoMemoryInfo::default();
                let vt = dxgi::vtbl::<Adapter3Vtbl>(adapter3);
                let hr = ((*vt).query_video_memory_info)(
                    adapter3,
                    0, // node 0: single-GPU adapters have exactly one
                    dxgi::MEMORY_SEGMENT_LOCAL,
                    &mut info,
                );
                ((*vt).release)(adapter3);
                (hr >= 0).then_some(info)
            } else {
                None
            };
            ((*dxgi::vtbl::<Adapter1Vtbl>(adapter)).release)(adapter);
            info.map(|i| (dedicated, i))
        };

        if let Some((dedicated, info)) = info {
            let seen = VideoMemory {
                budget: info.budget,
                current_usage: info.current_usage,
            };
            if best.is_none_or(|(d, _)| dedicated > d) {
                best = Some((dedicated, seen));
            }
        }
    }
    // SAFETY: `factory` is live and owned here; this balances its creation.
    unsafe { ((*dxgi::vtbl::<Factory1Vtbl>(factory)).release)(factory) };
    best.map(|(_, v)| v)
}

/// No portable budget query off Windows yet — Vulkan's
/// `VK_EXT_memory_budget` is the equivalent and a P6 follow-up.
#[cfg(not(windows))]
#[must_use]
pub const fn video_memory() -> Option<VideoMemory> {
    None
}

/// Total physical RAM, per platform. Kept syscall-thin — this runs once, at
/// inventory time.
#[cfg(windows)]
fn total_ram_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `status` is a live, writable MEMORYSTATUSEX with dwLength set,
    // exactly what the API contract requires.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then_some(status.ullTotalPhys)
}

#[cfg(target_os = "linux")]
fn total_ram_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = meminfo
        .lines()
        .find(|l| l.starts_with("MemTotal:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kib * 1024)
}

#[cfg(target_vendor = "apple")]
fn total_ram_bytes() -> Option<u64> {
    crate::apple::mem_total()
}

#[cfg(not(any(windows, target_os = "linux", target_vendor = "apple")))]
fn total_ram_bytes() -> Option<u64> {
    None
}

/// The host CPU: logical cores + total RAM.
fn cpu_info() -> CpuInfo {
    let logical_cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let total_ram_bytes = total_ram_bytes();
    assert!(
        logical_cores >= 1,
        "a running process has at least one core"
    );
    // Negative space: an answer below 64 MiB is a parse/API bug, not a machine.
    debug_assert!(
        total_ram_bytes.is_none_or(|b| b >= 64 << 20),
        "implausible total RAM: {total_ram_bytes:?}"
    );
    CpuInfo {
        logical_cores,
        total_ram_bytes,
    }
}

/// The process-lifetime device inventory. Enumerated once (first call pays
/// ~tens of milliseconds); every later call is a cache read.
pub fn inventory() -> &'static DeviceInventory {
    static INVENTORY: OnceCell<DeviceInventory> = OnceCell::new();
    INVENTORY.get_or_init(|| {
        let instance = wgpu::Instance::default();
        let gpus = enumerate(&instance, wgpu::Backends::PRIMARY);
        let inv = DeviceInventory {
            gpus,
            cpu: cpu_info(),
        };
        // Positive space: every inventoried adapter is real hardware.
        debug_assert!(
            inv.gpus
                .iter()
                .all(|g| !matches!(g.device_type, wgpu::DeviceType::Cpu)),
            "CPU adapters must be filtered out of the GPU inventory"
        );
        inv
    })
}

/// Default device policy: run on the GPU when a hardware adapter is present.
/// Stable for the process lifetime (backed by [`inventory`]).
#[must_use]
pub fn use_gpu() -> bool {
    let gpu = inventory().has_gpu();
    // Negative space: the decision must agree with the inventory it came from.
    debug_assert_eq!(gpu, !inventory().gpus.is_empty());
    gpu
}

/// Human label for where the default policy will run.
#[must_use]
pub fn device_label() -> &'static str {
    if use_gpu() {
        match gpu_race().name {
            "cuda" => "GPU (cuda)",
            "rocm" => "GPU (rocm)",
            _ => "GPU (wgpu)",
        }
    } else {
        "CPU (flex)"
    }
}

/// Hand what was just dropped back to the driver, not only to the pool.
///
/// The explicit cleanup returns the pool's free slices to wgpu, which frees
/// a buffer only once it next processes completed work — a device sync. In
/// between, the card still holds it: measured on the 2B, the process held
/// 4.3-6.6 GB after each batch shape and 4.0 GB after the sync, and a model
/// load in that window ran the card out of memory.
pub fn return_memory(device: &burn::tensor::Device) {
    device.memory_cleanup();
    let _ = burn::tensor::Device::sync(device);
}

/// Lay out `device`'s transient memory for a card that weights fill.
///
/// cubecl's own layout slices every tensor out of pages that are a fixed
/// share of the card, the last of them 1/16 of it: one 67 MB activation
/// opens a 1 GB page on a 16 GB card, and the rest of that page is memory no
/// weight can have (Qwen4-35B: 5.2 GB reserved for prompts that hold a
/// fraction of it at once). Here tensors of up to 1/256 of the card keep
/// cubecl's slices and a larger one gets exactly its own size, handed back
/// to the driver when others need the room.
///
/// For the calling stream while nothing transient is live on it, and for
/// every stream made later. Called where a model is placed; a no-op on the
/// host, on other runtimes and after the first time on a stream.
pub fn tight_memory(device: &burn::tensor::Device) {
    #[cfg(feature = "cuda")]
    if let Some(client) = cuda_client(device) {
        use cubecl_runtime::config::memory::{MemoryPoolConfig, MemoryPoolsConfig};
        use cubecl_runtime::config::size::MemorySize;
        use cubecl_runtime::memory_management::MemoryPoolKind;
        let Ok(now) = client.memory_report() else { return };
        if now.dynamic.iter().any(|p| matches!(p.kind, MemoryPoolKind::Direct)) {
            return;
        }
        // cubecl's own pools but for its last page size; what they do not
        // take goes to the direct one, which keeps as much for reuse as the
        // largest page that is left (a prompt's layers ask for the same sizes
        // again and again).
        let sliced: Vec<(u64, u64)> = now
            .dynamic
            .iter()
            .filter_map(|p| if let MemoryPoolKind::Sliced { page_size, max_slice_size, .. } = p.kind { Some((page_size, max_slice_size)) } else { None })
            .collect();
        let keep = sliced.len().saturating_sub(1);
        let empty = MemoryPoolConfig::Exclusive { max_alloc_size: MemorySize(0), dealloc_period: None };
        let slices = sliced[..keep].iter().map(|&(page, slice)| MemoryPoolConfig::Sliced {
            page_size: MemorySize(page),
            max_slice_size: Some(MemorySize(slice)),
            max_pool_size: None,
            dealloc_period: None,
        });
        let spare = sliced[..keep].last().map_or(0, |s| s.0);
        let pools = std::iter::once(empty).chain(slices).chain(std::iter::once(MemoryPoolConfig::Direct { reclaim_at: Some(MemorySize(spare)) })).collect();
        client.memory_cleanup();
        if let Err(e) = client.install_memory_pools(&MemoryPoolsConfig::Explicit(pools)) {
            eprintln!("[mummu] the card's memory keeps its layout on this stream: {e:?}");
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = device;
}

/// The largest tensor `device`'s allocator cuts out of pages it keeps
/// ([`tight_memory`]); a larger one is allocated by the driver, which waits
/// for the device. `None`: not known here.
#[must_use]
pub fn largest_slice(device: &burn::tensor::Device) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if let Some(now) = cuda_client(device).and_then(|c| c.memory_report().ok()) {
        use cubecl_runtime::memory_management::MemoryPoolKind;
        return now.dynamic.iter().filter_map(|p| if let MemoryPoolKind::Sliced { max_slice_size, .. } = p.kind { Some(max_slice_size) } else { None }).max();
    }
    let _ = device;
    None
}

/// cubecl's client for `device`, when it is a CUDA one.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_client(device: &burn::tensor::Device) -> Option<cubecl_runtime::client::ComputeClient<cubecl::cuda::CudaRuntime>> {
    use cubecl::Runtime;
    // The one CUDA device this crate hands out ([`cuda_device`]).
    format!("{device:?}").contains("Cuda").then(|| cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)))
}

/// What `device`'s allocator holds for tensors that are not weights, bytes
/// (live or free), and one page of every size it opens for them.
#[must_use]
pub fn transient_memory(device: &burn::tensor::Device) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    if let Some(client) = cuda_client(device) {
        use cubecl_runtime::memory_management::MemoryPoolKind;
        let r = client.memory_report().ok()?;
        let held = r.dynamic.iter().map(|p| p.usage.bytes_reserved).sum();
        let pages = r.dynamic.iter().map(|p| if let MemoryPoolKind::Sliced { page_size, .. } = p.kind { page_size } else { 0 }).sum();
        return Some((held, pages));
    }
    let pools = device.memory_pool_report()?;
    Some((pools.iter().map(|p| p.page_size * p.pages).sum(), pools.iter().map(|p| p.page_size).sum()))
}

/// The part of [`transient_memory`] that live tensors use. `None`: the
/// allocator does not say.
#[must_use]
pub fn transient_in_use(device: &burn::tensor::Device) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if let Some(client) = cuda_client(device) {
        return Some(client.memory_report().ok()?.dynamic.iter().map(|p| p.usage.bytes_in_use).sum());
    }
    let _ = device;
    None
}

/// Bytes `device`'s allocator took from the driver for what is there to stay:
/// weights, and what recordings hold.
#[must_use]
pub fn persistent_memory(device: &burn::tensor::Device) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if let Some(client) = cuda_client(device) {
        return client.memory_report().ok().map(|r| r.persistent.usage.bytes_reserved);
    }
    let _ = device;
    None
}

/// The part of [`persistent_memory`] that live tensors use. `None`: the
/// allocator does not say. A freed persistent allocation stays reserved
/// until a cleanup, so reserved alone cannot tell a leak from a recording
/// that was let go; what is live can.
#[must_use]
pub fn persistent_in_use(device: &burn::tensor::Device) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if let Some(client) = cuda_client(device) {
        return client.memory_report().ok().map(|r| r.persistent.usage.bytes_in_use);
    }
    let _ = device;
    None
}

/// Run `f` with `device`'s allocations persistent: each one exact-size and
/// its own driver allocation, freed only by an explicit cleanup — on the
/// host, as is.
///
/// For long-lived tensors (weights). The dynamic pools slice 1 GiB pages,
/// which weights of a model's awkward sizes leave a quarter empty: on the
/// Bonsai 27B 1.8 GiB of the card was reserved beyond what its 26 layers
/// held (2026-10-04), and moving layers off left holes no cleanup could
/// return. Exact-size allocations leave none, and a layer that leaves the
/// card gives all of its bytes back on the next cleanup.
///
/// # Panics
///
/// Never in practice: the window runs its task exactly once.
pub fn persistent<R: Send>(device: &burn::tensor::Device, f: impl FnOnce() -> R + Send) -> R {
    if is_flex(device) {
        return f();
    }
    let once = std::sync::Mutex::new(Some(f));
    device.memory_persistent_allocations((), |()| {
        let f = once
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .expect("the persistent window runs its task once");
        f()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lengths of one size class share a kernel pick, and no race asks for
    /// the bound that allocates 1 GiB.
    #[test]
    fn lengths_share_a_size_class_and_races_have_no_bound() {
        use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneLevel};
        if std::env::var_os("CUBECL_AUTOTUNE_LEVEL").is_some() {
            return;
        }
        configure_runtime();
        let class = |x| cubecl_runtime::tune::anchor(x, None, None, None);
        assert_eq!((class(33), class(47), class(64)), (64, 64, 64));
        assert!(matches!(CubeClRuntimeConfig::get().autotune.level, AutotuneLevel::Full));
        // The short circuit itself stays enabled: it is the missing bound
        // above that keeps it from firing, not a second switch
        // (`docs/upstream-cubecl-autotune.md`).
        assert!(!CubeClRuntimeConfig::get().autotune.disable_short_circuit);
    }

    /// The kernels live under Mummu's cache folder wherever the process was
    /// started from; a path somebody named, and a test build's temporary
    /// cache, are left alone.
    #[test]
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos", target_os = "android"))]
    fn kernels_live_in_mummus_cache_folder_not_under_the_working_directory() {
        use cubecl_runtime::config::cache::CacheConfig;
        use std::path::Path;
        let cache = std::env::temp_dir().join("mummu-cache-test");
        assert_eq!(kernel_cache_root(&CacheConfig::Target, &cache, false), Some(cache.join("cubecl")));
        // `local` and `global` are pinned too: a cache under the working
        // directory, or shared with other CubeCL programs, is not one
        // Mummu can clear when a pick underperforms.
        assert_eq!(kernel_cache_root(&CacheConfig::Local, &cache, false), Some(cache.join("cubecl")));
        assert_eq!(kernel_cache_root(&CacheConfig::Global, &cache, false), Some(cache.join("cubecl")));
        // An explicit directory named in the discovered file keeps its
        // say: the container's pin beside its models.
        assert_eq!(kernel_cache_root(&CacheConfig::Directory("/models/.cubecl-cache".into()), &cache, false), None);
        // A test build's cache folder is per-process: kernels stay shared.
        assert_eq!(kernel_cache_root(&CacheConfig::Target, &cache, true), None);
        // A relative cache folder is anchored where the process stands, once.
        let relative = kernel_cache_root(&CacheConfig::Target, Path::new("cache"), false).expect("default replaced");
        assert!(relative.is_absolute() && relative.ends_with("cache/cubecl"), "{relative:?}");
    }

    /// The name comes from the device, whichever one a race would pick.
    #[test]
    fn a_device_is_named_without_a_race() {
        assert_eq!(runtime_name(&cpu_device()), "host");
        for c in gpu_candidates() {
            assert_eq!(runtime_name(&c.device), c.name);
        }
    }

    #[test]
    fn inventory_is_cached_and_consistent() {
        let first = inventory();
        let second = inventory();
        // Same allocation: the OnceCell caches, never re-enumerates.
        assert!(std::ptr::eq(first, second));
        assert_eq!(first.has_gpu(), !first.gpus.is_empty());
    }

    /// The L2 table matches the specific part before its family, and an
    /// unlisted part stays unknown rather than inheriting a neighbour's
    /// cache.
    #[test]
    fn l2_table_names_the_part_it_means() {
        const MIB: u64 = 1 << 20;
        assert_eq!(l2_by_name("NVIDIA GeForce RTX 4070 Ti SUPER"), Some(48 * MIB));
        assert_eq!(l2_by_name("NVIDIA GeForce RTX 4070"), Some(36 * MIB));
        assert_eq!(l2_by_name("AMD Radeon RX 7900 XTX"), Some(96 * MIB));
        assert_eq!(l2_by_name("AMD Radeon RX 7900 XT"), Some(84 * MIB));
        assert_eq!(l2_by_name("Intel(R) Arc(TM) A770 Graphics"), Some(16 * MIB));
        assert_eq!(l2_by_name("AMD Radeon 8060S Graphics"), None);
        assert_eq!(l2_by_name("Apple M2"), None);
        assert_eq!(parse_cache_size("1024K\n"), Some(MIB));
        assert_eq!(parse_cache_size("32M"), Some(32 * MIB));
        assert_eq!(parse_cache_size("0K"), None);
        assert_eq!(parse_cache_size("lots"), None);
    }

    /// Where the system will say, the processor's L2 is a real cache size;
    /// where it won't, the answer is `None`, never a guess.
    #[test]
    fn cpu_l2_is_plausible_where_readable() {
        if let Some(l2) = cpu_l2_cache_bytes() {
            assert!((64 << 10..=1 << 30).contains(&l2), "implausible: {l2}");
        }
    }

    #[test]
    fn no_cpu_adapters_in_inventory() {
        assert!(
            inventory()
                .gpus
                .iter()
                .all(|g| !matches!(g.device_type, wgpu::DeviceType::Cpu))
        );
    }

    #[test]
    fn device_label_matches_policy() {
        let label = device_label();
        if use_gpu() {
            // The race winner decides the runtime spelling; mirror the same
            // mapping device_label() applies so this holds on cuda, rocm,
            // wgpu-only and GPU-less machines alike.
            let expected = match gpu_race().name {
                "cuda" => "GPU (cuda)",
                "rocm" => "GPU (rocm)",
                _ => "GPU (wgpu)",
            };
            assert_eq!(label, expected);
        } else {
            assert_eq!(label, "CPU (flex)");
        }
    }

    #[test]
    fn f16_gate_requires_a_gpu() {
        let inv = inventory();
        // Negative space: SHADER_F16 can't be advertised with no GPUs at all.
        if inv.any_shader_f16() {
            assert!(inv.has_gpu());
        }
    }

    #[test]
    fn cpu_inventory_reports_cores_and_plausible_ram() {
        let cpu = &inventory().cpu;
        assert!(cpu.logical_cores >= 1);
        // Windows and Linux have a RAM query; its answer must be a real
        // machine's (1 GiB ..= 64 TiB), not a unit slip.
        if cfg!(any(windows, target_os = "linux", target_vendor = "apple")) {
            let ram = cpu.total_ram_bytes.expect("RAM query exists here");
            assert!((1 << 30..=1u64 << 46).contains(&ram), "implausible: {ram}");
        }
    }

    #[test]
    fn windows_discrete_adapters_report_plausible_vram() {
        // The DXGI walk exists on Windows: every *discrete* adapter must get
        // a dedicated-VRAM figure inside a real card's range (256 MiB..4 TiB).
        // Integrated/virtual adapters may report None (name mismatch) or a
        // small carve-out — both fine, the planner budgets those via RAM.
        for gpu in &inventory().gpus {
            if cfg!(windows) && matches!(gpu.device_type, wgpu::DeviceType::DiscreteGpu) {
                let vram = gpu
                    .vram_bytes
                    .unwrap_or_else(|| panic!("{}: no DXGI VRAM match", gpu.name));
                assert!(
                    (256 << 20..1u64 << 42).contains(&vram),
                    "{}: implausible VRAM {vram}",
                    gpu.name
                );
            }
        }
    }

    #[test]
    fn vram_lookup_matches_exact_then_prefix() {
        let table = vec![
            ("NVIDIA GeForce RTX 4070 Ti SUPER".to_string(), 16 << 30),
            ("AMD Radeon(TM) Graphics".to_string(), 512 << 20),
        ];
        // Exact hit.
        assert_eq!(
            lookup_vram(&table, "NVIDIA GeForce RTX 4070 Ti SUPER"),
            Some(16 << 30)
        );
        // Per-API name decoration: prefix in either direction, any case.
        assert_eq!(
            lookup_vram(&table, "AMD Radeon(TM) Graphics (RADV)"),
            Some(512 << 20)
        );
        assert_eq!(lookup_vram(&table, "amd radeon(tm)"), Some(512 << 20));
        // Negative space: a different card must never borrow a table entry.
        assert_eq!(lookup_vram(&table, "Intel(R) Arc(TM) A770"), None);
    }

    #[test]
    fn heap_vram_sums_device_local_heaps_only() {
        // Discrete card: 16 GiB device-local VRAM heap + host system heap
        // (already filtered out by the caller when host-visible; a stray
        // non-device-local heap must not count either).
        assert_eq!(heap_vram(&[(16 << 30, 0x1), (32 << 30, 0x0)]), Some(16 << 30));
        // Split VRAM heaps sum.
        assert_eq!(heap_vram(&[(8 << 30, 0x1), (8 << 30, 0x1)]), Some(16 << 30));
        // Integrated: no device-local heap survives the caller's filter.
        assert_eq!(heap_vram(&[]), None);
        assert_eq!(heap_vram(&[(16 << 30, 0x0)]), None);
    }

    #[test]
    fn metal_vram_reports_discrete_only() {
        assert_eq!(metal_vram(false, 8 << 30), Some(8 << 30));
        // Unified memory budgets via RAM, never as dedicated VRAM.
        assert_eq!(metal_vram(true, 24 << 30), None);
        assert_eq!(metal_vram(false, 0), None);
    }

    #[test]
    fn linux_discrete_adapters_report_plausible_vram() {
        // The Vulkan heap walk exists on Linux: every *discrete* adapter
        // must get a dedicated-VRAM figure in a real card's range, the
        // same contract the Windows DXGI test pins.
        for gpu in &inventory().gpus {
            if cfg!(target_os = "linux") && matches!(gpu.device_type, wgpu::DeviceType::DiscreteGpu) {
                let vram = gpu.vram_bytes.unwrap_or_else(|| panic!("{}: no Vulkan VRAM match", gpu.name));
                assert!((256 << 20..1u64 << 42).contains(&vram), "{}: implausible VRAM {vram}", gpu.name);
            }
        }
    }

    #[test]
    fn adapters_report_a_usable_buffer_bound() {
        // Every real adapter permits at least the WebGPU floor (256 MiB);
        // a smaller answer means the limits plumbing broke.
        for gpu in &inventory().gpus {
            assert!(
                gpu.max_buffer_bytes >= 256 << 20,
                "{}: max_buffer_bytes {} below the WebGPU floor",
                gpu.name,
                gpu.max_buffer_bytes
            );
        }
    }

    /// Print the inventory so the nightly log records what this machine has.
    #[test]
    fn report_inventory() {
        for gpu in &inventory().gpus {
            eprintln!(
                "[mummu] {:?} / {} ({:?}): SHADER_F16 = {}, max buffer {:.1} GiB, VRAM {}",
                gpu.backend,
                gpu.name,
                gpu.device_type,
                gpu.shader_f16,
                mummu_num::f64_from_u64(gpu.max_buffer_bytes) / f64::from(1u32 << 30),
                gpu.vram_bytes.map_or_else(
                    || "unknown".into(),
                    |b| format!(
                        "{:.1} GiB",
                        mummu_num::f64_from_u64(b) / f64::from(1u32 << 30)
                    )
                ),
            );
        }
        let cpu = &inventory().cpu;
        eprintln!(
            "[mummu] CPU: {} logical cores, RAM {:?} GiB",
            cpu.logical_cores,
            cpu.total_ram_bytes.map(|b| b >> 30),
        );
        eprintln!("[mummu] policy: {}", device_label());
    }

    #[test]
    fn gpu_candidates_with_vendor_absent_omits_cuda() {
        // Simulate a machine where CUDA's kernel module is absent.
        let cands = gpu_candidates_with(|name| name != "cuda");
        // cuda must not appear; wgpu may still be present (this box has a GPU).
        assert!(
            cands.iter().all(|c| c.name != "cuda"),
            "cuda must be absent when vendor_driver_present('cuda') is false"
        );
    }

    #[test]
    fn gpu_candidates_with_all_vendors_absent_leaves_only_wgpu() {
        // Simulate a machine with no vendor GPU driver.
        let cands = gpu_candidates_with(|_| false);
        // Only wgpu can appear, and only when the inventory has a GPU.
        for c in &cands {
            assert_eq!(
                c.name, "wgpu",
                "only wgpu is valid when no vendor driver is present"
            );
        }
        // If the box has a GPU, wgpu must be present.
        if inventory().has_gpu() {
            assert!(cands.iter().any(|c| c.name == "wgpu"));
        }
    }

    #[test]
    fn race_key_version_updated_to_v4() {
        // The key now includes the driver version. Assert the version bump.
        let key = race_key(&["cuda", "wgpu"], "NVIDIA_RTX_4070-Wgpu");
        assert!(
            key.starts_with("gpu-race-v4-"),
            "race_key should produce v4 keys, got: {key}"
        );
    }

    #[test]
    fn race_key_different_adapters_differ() {
        let a = race_key(&["cuda", "wgpu"], "adapter-one");
        let b = race_key(&["cuda", "wgpu"], "adapter-two");
        assert_ne!(a, b, "different adapters must produce different keys");
    }

    #[test]
    fn race_key_different_candidates_differ() {
        let a = race_key(&["cuda"], "adapter");
        let b = race_key(&["wgpu"], "adapter");
        assert_ne!(a, b, "different candidates must produce different keys");
    }

    #[test]
    fn vendor_driver_present_returns_true_for_known_vendor_on_this_box() {
        assert_eq!(vendor_driver_present("cuda"), std::path::Path::new("/sys/module/nvidia").exists());
    }

    #[test]
    fn vendor_driver_present_unknown_name_returns_true() {
        // Unknown names are treated as "present" (future-proofing).
        assert!(vendor_driver_present("future-gpu"));
        assert!(vendor_driver_present(""));
    }

    #[test]
    fn nvidia_driver_version_reads_version_on_nvidia_box() {
        let v = nvidia_driver_version();
        if !std::path::Path::new("/sys/module/nvidia").exists() {
            assert!(v.is_none());
            return;
        }
        assert!(v.is_some(), "nvidia driver version should be readable on this box");
        let v = v.unwrap();
        assert!(!v.is_empty(), "driver version must be non-empty");
        // Must contain a dot (semantic version or similar).
        assert!(
            v.contains('.'),
            "driver version {v:?} looks like a version string"
        );
    }
}

/// A pool on the CPUs slower than the fastest ones (big.LITTLE / P+E
/// machines), where cold experts run beside the hot ones; `None` when every
/// core is alike.
#[must_use]
pub fn slow_cores_pool() -> Option<std::sync::Arc<rayon::ThreadPool>> {
    let freq = |c: usize| {
        std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
    };
    let ranked = cpus_ranked();
    let top = freq(*ranked.first()?)?;
    let slow = ranked
        .iter()
        .filter(|&&c| freq(c).is_some_and(|f| f < top))
        .count();
    (slow > 0)
        .then(|| slow_pool(slow).ok().map(std::sync::Arc::new))
        .flatten()
}
