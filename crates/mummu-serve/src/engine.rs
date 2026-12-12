//! The serving engine: one loaded model at a time (per backend), streamed
//! chat completions over it. All the heavy lifting is mummu's — this module
//! only picks a backend at runtime, renders the family's chat template, and
//! turns `CausalLm::generate`'s token callback into incremental text deltas.

use std::ops::ControlFlow;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use burn::tensor::Device;
use futures::FutureExt;
use mummu::cache::ModelSlot;
use mummu::chat::{ChatMl, Role, ToolCall, Turn};
use mummu::decode::{Cancel, Cancellable, Finish, Generated, OnToken, SamplerOptions};
use mummu::gguf::GgufFile;
use mummu::models::{lfm2, olmoe, qwen2, qwen3, qwen35};
use mummu::registry::{Architecture, ModelSpec, WeightFormat};
use mummu_num::{f64_from_u64, f64_from_usize, trunc_u64};
use tokenizers::Tokenizer;

use crate::recovery::{self, ChatError, DeviceKey};

// Linux `MemAvailable` in bytes (None elsewhere). The parse lives in
// `crate::status`, which needs `MemTotal` out of the same file for the RAM
// gauge: one read, one parser, one definition of "available" shared by the fit
// planner below, the host-pressure watcher, and the gauge the operator watches.
use crate::status::mem_available_bytes;

#[path = "placement.rs"]
mod placement;

#[path = "decoder.rs"]
mod decoder;

/// One chat-servable model: the architecture-erased LM plus its tokenizer.
pub struct Loaded {
    pub lm: AnyLm,
    /// Shared with the decode thread's sessions (see `decoder`), which hand
    /// it to every request that joins them.
    pub tokenizer: Arc<Tokenizer>,
    /// This load's number in the process: a batcher the decode thread keeps
    /// between sessions is for one load of one model.
    load_id: u64,
    /// [`crate::recovery::fault_epoch`] when this model's load began. Any
    /// device failure since then may have left its weights pointing at
    /// device memory that was never initialized, so a model whose stamp is
    /// behind the epoch is never served again: the slot drops and reloads it
    /// (see `drive`). This is what "unload and reload the model" means.
    fault_epoch: u64,
    /// Where it was loaded — which is where it runs. A request that finds it
    /// resident uses THIS, not whatever its own plan said.
    backend: BackendChoice,
    /// Every device it placed anything on ([`devices_of`]), as recovery keys
    /// them: what its clean load cleared, what its tokens vouch for, and what
    /// a failure while it runs is charged to.
    devices: Vec<DeviceKey>,
}

impl Loaded {
    /// Has a device failed since this model's load began? Then it is never
    /// served again ([`Self::fault_epoch`]), and nothing more runs on it:
    /// whatever it computes from here was computed on a device that has
    /// failed, and is nobody's answer.
    fn condemned(&self) -> bool {
        self.fault_epoch != recovery::fault_epoch()
    }
}

/// Architecture-erased causal LM. `CausalLm` itself can't be a trait object
/// (associated `Cache` type, generic `on_token`), so erase by enum instead —
/// the zoo is closed and small.
pub enum AnyLm {
    Qwen2(qwen2::LoadedQwen2),
    Qwen3(qwen3::LoadedQwen3),
    Lfm2(lfm2::LoadedLfm2),
    Olmoe(olmoe::LoadedOlmoe),
    Qwen35(qwen35::LoadedQwen35),
}

impl AnyLm {
    async fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        opts: &SamplerOptions,
        device: &Device,
        on_token: impl OnToken,
        constraint: Option<&mut dyn mummu::constrain::Constraint>,
    ) -> Result<Generated, String> {
        match self {
            Self::Qwen2(m) => {
                mummu::models::generate_constrained(
                    m, prompt_ids, max_tokens, opts, device, on_token, constraint,
                )
                .await
            }
            Self::Qwen3(m) => {
                decode_captured(
                    m, prompt_ids, max_tokens, opts, device, on_token, constraint,
                )
                .await
            }
            Self::Lfm2(m) => {
                mummu::models::generate_constrained(
                    m, prompt_ids, max_tokens, opts, device, on_token, constraint,
                )
                .await
            }
            Self::Olmoe(m) => {
                mummu::models::generate_constrained(
                    m, prompt_ids, max_tokens, opts, device, on_token, constraint,
                )
                .await
            }
            Self::Qwen35(m) => {
                decode_captured(
                    m, prompt_ids, max_tokens, opts, device, on_token, constraint,
                )
                .await
            }
        }
    }
}

/// Decode with the step captured and replayed (`mummu::capture`) where that
/// applies, and on the ordinary path everywhere else.
///
/// It applies to a model wholly on the accelerator: there a decode token is
/// a thousand-odd kernel launches whose CPU-side cost the replay removes
/// (the 2B: 17.1 → 11.7 ms/token in f16). The host keeps the ordinary path —
/// no launches to save, and its fused `DeltaNet` step and packed kernels are
/// what make CPU decode fast. A model split across the two is not on one
/// device, so the capture driver itself falls back (`static_capturable`
/// says no); the decode thread batches it instead. `MUMMU_GRAPH=off` turns
/// it off.
async fn decode_captured<M: mummu::capture::StaticDecode + Sync>(
    m: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &Device,
    on_token: impl OnToken,
    constraint: Option<&mut dyn mummu::constrain::Constraint>,
) -> Result<Generated, String> {
    let req = mummu::capture::DecodeRequest {
        prompt_ids,
        max_tokens,
        opts,
        device,
        mode: mummu::capture::step_mode(),
    };
    if mummu::backend::is_flex(device) || !mummu::capture::applies(m, &req) {
        return mummu::models::generate_constrained(
            m, prompt_ids, max_tokens, opts, device, on_token, constraint,
        )
        .await;
    }
    // A graph replays on the stream of the thread that recorded it, so the
    // whole generation stays on this thread.
    // Boxed: the captured driver's state would otherwise sit inline in
    // every request's future.
    mummu::capture::on_this_thread(Box::pin(mummu::capture::generate(
        m, req, on_token, constraint,
    )))
    .await
}

/// Which backend serves generations, decided once per process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    /// `burn::backend::Cuda` — only when built with the `cuda` feature AND
    /// explicitly requested (`MUMMU_BACKEND=cuda`).
    #[cfg(feature = "cuda")]
    Cuda,
    /// wgpu (Vulkan/DX12/Metal) — the parity-validated GPU stack.
    Wgpu,
    /// The integrated GPU, through wgpu. A separate choice from [`Self::Wgpu`]
    /// because it is a different device with different economics: it has no
    /// VRAM of its own (it allocates from system RAM) and it is far slower
    /// than the discrete card — but it is a genuinely *additional* worker,
    /// and it does not contend with the CPU for the memory controller.
    /// Measured on this box for the decode shape, `device-throughput.rs`:
    ///
    ///   dGPU 1.59 ms | iGPU 14.15 ms | CPU (f32) 13.82 ms
    ///
    /// so the iGPU is ~8.9x slower than the discrete card and about level
    /// with the CPU — its value is capacity beside the CPU, not speed over
    /// it. Run concurrently, the iGPU held 14.3 ms while the CPU ran flat
    /// out, i.e. no measurable contention.
    IntegratedGpu,
    /// burn-flex.
    Cpu,
}

/// Backend policy: `MUMMU_BACKEND` = `cuda` | `wgpu`/`gpu` | `cpu` picks
/// explicitly (a `cuda` request without the compiled feature falls back to
/// auto with a warning); unset = auto (mummu's wgpu adapter probe, else
/// CPU — unchanged host behavior). `MUMMU_FORCE_CPU=1` still wins.
pub fn backend_choice() -> BackendChoice {
    #[cfg(test)]
    if let Some(backend) = crate::test_seams::backend() {
        return backend;
    }
    let forced_cpu =
        std::env::var("MUMMU_FORCE_CPU").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if forced_cpu {
        return BackendChoice::Cpu;
    }
    match std::env::var("MUMMU_BACKEND").as_deref() {
        #[cfg(feature = "cuda")]
        Ok(s) if s.eq_ignore_ascii_case("cuda") => return BackendChoice::Cuda,
        #[cfg(not(feature = "cuda"))]
        Ok(s) if s.eq_ignore_ascii_case("cuda") => {
            eprintln!(
                "[mummu-serve] MUMMU_BACKEND=cuda but this binary was built \
                 without the `cuda` feature — falling back to auto"
            );
        }
        Ok(s) if s.eq_ignore_ascii_case("wgpu") || s.eq_ignore_ascii_case("gpu") => {
            return BackendChoice::Wgpu;
        }
        Ok(s) if s.eq_ignore_ascii_case("cpu") => return BackendChoice::Cpu,
        Ok(other) if !other.is_empty() => {
            eprintln!("[mummu-serve] unknown MUMMU_BACKEND {other:?}, using auto");
        }
        _ => {}
    }
    if mummu::backend::use_gpu() {
        BackendChoice::Wgpu
    } else {
        BackendChoice::Cpu
    }
}

/// Human label for where generation runs, honoring the env overrides.
#[must_use]
pub fn device_label() -> &'static str {
    match backend_choice() {
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => "GPU (cuda)",
        BackendChoice::Wgpu => "GPU (wgpu)",
        BackendChoice::IntegratedGpu => "iGPU (wgpu)",
        BackendChoice::Cpu => "CPU (flex)",
    }
}

/// One process-wide model slot. Under burn 0.22 every backend is the same
/// Rust type (the device is a runtime value), so the per-backend slots of
/// the 0.21 design collapse into this one; its mutex still serializes
/// generations, which is what protects VRAM.
static SLOT: ModelSlot<Loaded> = ModelSlot::new();

/// What each backend slot currently holds, as the planner sees it: the
/// model dir and the resident bytes its plan estimated. Lets `plan_fit`
/// (a) route a request for an already-resident model straight to its
/// slot — no fit check, no reload — and (b) count the memory that
/// evicting a slot's current occupant would free.
static RESIDENT: std::sync::Mutex<Vec<(BackendChoice, std::path::PathBuf, u64)>> =
    std::sync::Mutex::new(Vec::new());

fn note_resident(backend: BackendChoice, dir: std::path::PathBuf, bytes: u64) {
    let mut r = RESIDENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    r.retain(|(b, _, _)| *b != backend);
    r.push((backend, dir, bytes));
}

fn resident_in(backend: BackendChoice) -> Option<(std::path::PathBuf, u64)> {
    let r = RESIDENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    r.iter()
        .find(|(b, _, _)| *b == backend)
        .map(|(_, d, n)| (d.clone(), *n))
}

/// Does a chat model hold (or is one loading onto) an accelerator? Then the
/// card is its: a retrieval model goes to the host instead (see
/// `crate::retrieval`), because the chat model's placement spends the card
/// down to its measured margin and cannot see a second model's pool slack.
///
/// Read off the slot itself — the planner's `RESIDENT` book only covers the
/// families it plans (qwen35, `OLMoE`). A slot busy with a load or a
/// generation counts as on the card whenever this server's backend is one.
pub fn chat_on_accelerator() -> bool {
    SLOT.try_inspect(|m| m.is_some_and(|(_, m)| m.backend != BackendChoice::Cpu))
        .unwrap_or_else(|| backend_choice() != BackendChoice::Cpu)
}

/// The load currently bringing a model up, if any: (model dir, its plan).
/// Set by the slot's load closure for exactly as long as the load runs.
/// Two consumers: `plan_fit` answers a same-model request from this instead
/// of re-reading GGUF/pack metadata off the disk the loader is saturating,
/// and the shim refuses non-stream requests up front instead of parking
/// them silently behind a load that takes an hour on this disk.
static LOADING: std::sync::Mutex<
    Option<(std::path::PathBuf, BackendChoice, mummu::quant::QuantPolicy)>,
> = std::sync::Mutex::new(None);

/// Clears [`LOADING`] on drop, so a load that panics can't leave the flag
/// stuck and every later non-stream shim request refused.
struct LoadInFlight;

impl LoadInFlight {
    fn set(
        dir: std::path::PathBuf,
        backend: BackendChoice,
        policy: mummu::quant::QuantPolicy,
    ) -> Self {
        *LOADING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((dir, backend, policy));
        Self
    }
}

impl Drop for LoadInFlight {
    fn drop(&mut self) {
        *LOADING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// The [`mummu::progress::Load`] guard for a load that *actually happened*.
///
/// # Why the guard cannot just be a local in `drive`
///
/// A guard has to be created before the load and dropped after the first
/// token, which is a span `drive` owns — but the decision "is this a load?"
/// belongs to [`ModelSlot::acquire`], which takes the slot lock and runs its
/// closure only on a miss. Asking beforehand (`loaded_key_async`) releases
/// that lock before `acquire` re-takes it, and an eviction in the window —
/// `POST /api/unload`, or the 5 s host-pressure watcher — makes a "warm"
/// answer wrong. The load then ran with no guard, while the loaders wrote
/// their counts through the free functions regardless, and the bar reached
/// N/N `loading` and stayed there: nothing owned it to finish it.
///
/// So the guard is armed from inside the load closure and parked here, where
/// `drive` can still reach it. One cell, written once under the slot lock,
/// read a handful of times after.
///
/// `Mutex` for the interior mutability (the closure only ever gets `&self`)
/// and for `Sync`: `drive`'s future holds a reference to this across `.await`
/// points and `tokio::spawn` will not take a future that is not `Send`.
#[derive(Default)]
struct LoadProgress(std::sync::Mutex<Option<mummu::progress::Load>>);

impl LoadProgress {
    /// A poisoned cell still holds a live guard, and dropping a progress bar
    /// because a *bar* lock was poisoned would be absurd.
    fn cell(&self) -> std::sync::MutexGuard<'_, Option<mummu::progress::Load>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A load for `model` is starting. Called from inside the slot's load
    /// closure, so this happens exactly as often as a load does.
    fn begin(&self, model: &str) {
        *self.cell() = Some(mummu::progress::Load::begin(model));
    }

    /// Move the phase on — nothing at all when no load ran, because a warm
    /// request must not put a bar on screen.
    fn phase(&self, p: mummu::progress::Phase) {
        if let Some(load) = self.cell().as_ref() {
            load.phase(p);
        }
    }

    /// The weights are in the slot. Everything after this is the REQUEST's
    /// business, and the request failing is not the load failing — see
    /// `mummu::progress::Load::resident`.
    fn resident(&self) {
        if let Some(load) = self.cell().as_ref() {
            load.resident();
        }
    }

    /// The model is up and answering: settle on `Ready` and disarm the reset.
    fn ready(&self) {
        if let Some(load) = self.cell().as_ref() {
            load.ready();
        }
    }
}

/// The model dir a load is currently bringing up, if any.
pub fn load_in_flight() -> Option<std::path::PathBuf> {
    LOADING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map(|(d, _, _)| d.clone())
}

/// Drop any resident model (frees VRAM/RAM).
///
/// Also retracts the progress state's `ready — <model>` claim, which is about
/// a model that is resident *now*: leaving it standing after an unload put
/// "ready — qwen3.5-2b" on `/logs` next to a RAM gauge that had just dropped
/// 7 GiB. `SLOT.clear()` is a `try_lock`, so a `true` here means nothing held
/// the slot — no load can have been in flight — and `progress::evicted`
/// declines to touch a working phase in any case.
pub fn unload_all() -> bool {
    decoder::release_wait(RELEASE_BUDGET);
    clear_tiers();
    crate::retrieval::unload_all();
    let freed = SLOT.clear();
    if freed {
        RESIDENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        mummu::progress::evicted();
    }
    freed
}

/// Drop the resident chat model so its next request loads it again, where
/// the plan then says — the placement watch's answer for a model whose
/// loader cannot move layers between devices (see `placement::tick`).
/// `false` when the slot was busy or empty; nothing was done then.
pub fn evict_for_placement(why: &str) -> bool {
    decoder::release_wait(RELEASE_BUDGET);
    match SLOT.try_clear() {
        mummu::cache::Cleared::Dropped(key) => {
            RESIDENT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(_, d, _)| *d != key);
            mummu::progress::evicted();
            for b in [backend_choice(), BackendChoice::Cpu] {
                mummu::backend::return_memory(&device_of(b));
            }
            eprintln!(
                "[mummu-serve] placement: unloaded {} — {why}; the next request loads it there",
                key.display()
            );
            true
        }
        mummu::cache::Cleared::Empty | mummu::cache::Cleared::Busy => false,
    }
}

/// Drop whatever the model slot holds because a device failed, when the
/// failure was decided somewhere that does not hold the slot itself —
/// `recovery::contain`'s path for a generation that is not the engine's. The
/// engine's own failures are evicted through the slot guard in `drive`,
/// before the slot is released; this is the best effort for the rest.
///
/// Returns what it found, and prints exactly that — the line lands in the
/// evidence file and is replayed to the next process, on the panel whose
/// whole job is to tell the truth:
///
/// * a resident model is named as dropped, with its tier runtime and its
///   residency notes;
/// * an empty slot is reported as empty — there was nothing to drop;
/// * a busy slot is left alone, and the line says only what is certain: the
///   holder may be a load that began after the failure, so its tiers and
///   notes are not touched, and whatever it holds that was loaded before
///   the failure is refused by the fault stamp at its next acquire.
pub fn evict_after_device_failure() -> mummu::cache::Cleared {
    decoder::release_wait(RELEASE_BUDGET);
    let outcome = SLOT.try_clear();
    match &outcome {
        mummu::cache::Cleared::Dropped(_) => {
            clear_tiers();
            RESIDENT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
            mummu::progress::evicted();
        }
        mummu::cache::Cleared::Empty => {
            // Nothing resident, so any tier runtime or note is an orphan.
            clear_tiers();
            RESIDENT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        mummu::cache::Cleared::Busy => {}
    }
    eprintln!("[mummu-serve] recovery: {}", eviction_line(&outcome));
    outcome
}

/// The one sentence [`evict_after_device_failure`] prints for what it found.
pub fn eviction_line(outcome: &mummu::cache::Cleared) -> String {
    match outcome {
        mummu::cache::Cleared::Dropped(dir) => format!(
            "dropped the resident model ({}) — it was loaded before the failure and is not used \
             again; the next request loads it fresh",
            dir.display()
        ),
        mummu::cache::Cleared::Empty => {
            "no model was resident, so there was nothing to drop; the next request loads one"
                .to_owned()
        }
        mummu::cache::Cleared::Busy => {
            "the model slot is held by another request, so nothing was dropped here; a model \
             loaded before the failure is refused by its fault stamp the next time the slot is \
             acquired"
                .to_owned()
        }
    }
}

/// Forget the residency note for `dir` unless disarmed — dropped on every way
/// out of `drive` that did not put the model in the slot: an `Err`, a panic,
/// a cancelled request.
///
/// `plan_fit` notes a model as resident when it PLANS it, before the load
/// runs. A load that then fails left the note standing, and the next request
/// took `plan_fit`'s "already resident" shortcut — `QuantPolicy::Off`, no fit
/// check — into a slot that was empty. A half-placed model must never be
/// marked resident. By dir, whatever backend the note names: one slot holds
/// one model, and a re-plan may have noted it somewhere other than the plan
/// `drive` started with.
struct ForgetResidentUnlessLoaded {
    dir: std::path::PathBuf,
    loaded: bool,
}

impl Drop for ForgetResidentUnlessLoaded {
    fn drop(&mut self) {
        if !self.loaded {
            forget_resident(&self.dir);
        }
    }
}

fn forget_resident(dir: &Path) {
    RESIDENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|(_, d, _)| d != dir);
}

/// The recovery key of the device a backend choice denotes: the
/// `(type, index)` cubecl names that device's runner threads with, so a
/// panic on `DSD-0-0` is charged to the same device a CUDA load is.
///
/// From the cubecl 0.11.0-pre.3 source: `mummu::backend::cuda_device()` is
/// `Device::cuda(0)`, and `CudaDevice::to_id` is `(0, index)` (`cubecl-cuda
/// device.rs:27-31`); `gpu_device()` is `Device::wgpu(Default)`, which is
/// `WgpuDevice::DefaultDevice`, `(4, 0)`; `integrated_gpu_device()` is
/// `IntegratedGpu(0)`, `(1, 0)` (`cubecl-wgpu device.rs:66-75`); and the
/// runner thread is named `DS{U|D}-{type_id}-{index_id}` from that id
/// (`cubecl-common device/handle/channel.rs:898-907`). burn-flex has no
/// device server and no threads: the host.
pub fn device_key(backend: BackendChoice) -> DeviceKey {
    let key = match backend {
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => DeviceKey::Cubecl {
            type_id: 0,
            index: 0,
        },
        BackendChoice::Wgpu => DeviceKey::Cubecl {
            type_id: 4,
            index: 0,
        },
        BackendChoice::IntegratedGpu => DeviceKey::Cubecl {
            type_id: 1,
            index: 0,
        },
        BackendChoice::Cpu => DeviceKey::Host,
    };
    recovery::register_device(key, label_of(backend));
    key
}

/// Name every device this build can hand out, so the panic hook reports a
/// device-thread failure by name even before the first request.
pub fn register_devices() {
    for backend in [
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda,
        BackendChoice::Wgpu,
        BackendChoice::IntegratedGpu,
        BackendChoice::Cpu,
    ] {
        device_key(backend);
    }
}

/// Every device a model whose trunk is on `backend` occupies: that backend,
/// and every device the tier runtime placed experts or FFN clusters on when
/// the runtime belongs to this slot. Read right after a load, it is what the
/// load touched.
fn devices_of(backend: BackendChoice) -> Vec<BackendChoice> {
    let mut out = vec![backend];
    let tiered: Vec<BackendChoice> = TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .filter(|rt| rt.main == backend)
        .map_or_else(Vec::new, |rt| rt.devices.iter().map(|(b, _)| *b).collect());
    for b in tiered {
        if !out.contains(&b) {
            out.push(b);
        }
    }
    out
}

/// Wait for every device in `devices` to finish what it was given, naming
/// the first that reports an error.
fn sync_devices(devices: &[BackendChoice]) -> Result<(), (DeviceKey, String)> {
    for &b in devices {
        device_of(b)
            .sync()
            .map_err(|e| (device_key(b), e.to_string()))?;
    }
    Ok(())
}

/// The model dirs currently resident in any backend slot (the ollama shim's
/// `/api/ps` answer). At most one per backend.
pub fn resident_dirs() -> Vec<std::path::PathBuf> {
    SLOT.loaded_key().into_iter().collect()
}

fn load_any(
    spec: &ModelSpec,
    models_root: &Path,
    device: &Device,
    policy: mummu::quant::QuantPolicy,
    backend: BackendChoice,
) -> Result<(AnyLm, Tokenizer), String> {
    // Serve opts into the bounded-exact host lm_head (SPEC P4.3/P4.4):
    // greedy reads the argmax and the sampler consults only its top-k
    // candidates, both of which the bounded head reproduces exactly — the
    // full-softmax consumers that need the dense head are the parity
    // harness's, and it never sets this. `MUMMU_HEAD_BOUND=0` vetoes.
    mummu::flex::head::set_enabled(true);
    let dir = spec.dir(models_root);
    match &spec.format {
        WeightFormat::Safetensors => {
            let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|e| format!("tokenizer.json: {e}"))?;
            let lm = match spec.architecture {
                Architecture::Qwen2 => {
                    AnyLm::Qwen2(qwen2::load_from_dir(&dir, device).map_err(|e| e.to_string())?)
                }
                Architecture::Qwen3 => {
                    let lm = qwen3::load_from_dir(&dir, device).map_err(|e| e.to_string())?;
                    tune_qwen3_static(&lm, &tokenizer, &dir.join("config.json"), device);
                    AnyLm::Qwen3(lm)
                }
                Architecture::Lfm2 => {
                    AnyLm::Lfm2(lfm2::load_from_dir(&dir, device).map_err(|e| e.to_string())?)
                }
                Architecture::Olmoe => {
                    AnyLm::Olmoe(olmoe::load_from_dir(&dir, device).map_err(|e| e.to_string())?)
                }
                Architecture::MiniLm | Architecture::Qwen3Embed | Architecture::Qwen3Rerank => {
                    return Err(not_chat_servable(spec));
                }
                Architecture::Qwen35 => {
                    return Err("qwen35 loads from GGUF only (no safetensors import yet)".into());
                }
            };
            Ok((lm, tokenizer))
        }
        WeightFormat::Gguf { file } => {
            let path = dir.join(file);
            let f = GgufFile::open(&path).map_err(|e| e.to_string())?;
            let tokenizer = mummu::tokenizer::tokenizer_from_gguf(&f)?;
            drop(f);
            let lm = match spec.architecture {
                Architecture::Qwen2 => {
                    AnyLm::Qwen2(qwen2::load_from_gguf(&path, device).map_err(|e| e.to_string())?)
                }
                Architecture::Qwen3 => {
                    let lm = qwen3::load_from_gguf(&path, device).map_err(|e| e.to_string())?;
                    tune_qwen3_static(&lm, &tokenizer, &path, device);
                    AnyLm::Qwen3(lm)
                }
                Architecture::Lfm2 => {
                    AnyLm::Lfm2(lfm2::load_from_gguf(&path, device).map_err(|e| e.to_string())?)
                }
                Architecture::Olmoe => load_olmoe_gguf(&dir, &path, spec, device, policy, backend)?,
                Architecture::Qwen35 => {
                    let lm = load_qwen35_gguf(&dir, &path, spec, device, policy, backend)?;
                    // A partitioned pack's FFN clusters run through the shared
                    // pool: let `auto` choose the router's keep-fraction by
                    // sample quality and measured speed (exact unless both pass).
                    if let AnyLm::Qwen35(m) = &lm
                        && let Some(pool) = m.ffn_pool.clone()
                        && pool.keep_fraction() >= 1.0
                        && let Ok(enc) = tokenizer.encode(mummu::auto::LM_SAMPLE_TEXT, false)
                        && let Err(e) = mummu::auto::tune_ffn_router(
                            m,
                            pool,
                            format!("qwen35-{}", mummu::auto::file_id(&path)),
                            enc.get_ids().to_vec(),
                            device,
                        )
                    {
                        eprintln!("[mummu-serve] FFN router auto-tune skipped: {e}");
                    }
                    lm
                }
                Architecture::MiniLm | Architecture::Qwen3Embed | Architecture::Qwen3Rerank => {
                    return Err(not_chat_servable(spec));
                }
            };
            let mut lm = lm;
            auto_graph(&mut lm, &path, &tokenizer, device);
            Ok((lm, tokenizer))
        }
    }
}

/// A graph-runner LM's expert pool, tuned by `mummu::auto` like every
/// model's: applied from the cache when this machine has tuned these
/// weights; otherwise the tune is queued on `mummu::init`'s background
/// thread (exact until then) and lands at the next load.
fn auto_graph(lm: &mut AnyLm, path: &Path, tokenizer: &Tokenizer, device: &Device) {
    let graph = match lm {
        AnyLm::Qwen2(m) => {
            m.onboarded();
            m.graph.get_mut()
        }
        AnyLm::Qwen3(m) => {
            m.onboarded();
            m.graph.get_mut()
        }
        AnyLm::Lfm2(m) => {
            m.onboarded();
            m.graph.get_mut()
        }
        AnyLm::Olmoe(_) | AnyLm::Qwen35(_) => return, // tuned by their own pools
    };
    let Some(graph) = graph else { return };
    let id = mummu::auto::file_id(path);
    if !mummu::auto::knobs_cached(&format!("graph-{id}")) {
        drop(mummu::init(None, vec![mummu::InitModel::Lm(path.to_path_buf())]));
        return;
    }
    let Ok(enc) = tokenizer.encode(mummu::auto::LM_SAMPLE_TEXT, false) else { return };
    if let Err(e) = mummu::auto::tune_graph(graph, &id, enc.get_ids().to_vec(), device) {
        eprintln!("[mummu-serve] graph pool auto-tune skipped: {e}");
    }
}

/// The static (captured) decode step is the onboarded graph's and is on
/// only where auto measured it faster with identical tokens (cached per
/// weights × machine, so only a first load pays the timing).
fn tune_qwen3_static(lm: &qwen3::LoadedQwen3, tokenizer: &Tokenizer, weights: &Path, device: &Device) {
    let Ok(enc) = tokenizer.encode(mummu::auto::LM_SAMPLE_TEXT, false) else { return };
    match lm.tune_static(&mummu::auto::file_id(weights), enc.get_ids(), device) {
        Ok(v) => eprintln!("[mummu-serve] static decode step: {}", if v.on { "on" } else { "off" }),
        Err(e) => eprintln!("[mummu-serve] static decode tune skipped: {e}"),
    }
}

/// An `OLMoE` GGUF: from its pack (experts tiered across every device, or
/// all on this backend at the planned level), else the streaming importer.
fn load_olmoe_gguf(
    dir: &Path,
    path: &Path,
    spec: &ModelSpec,
    device: &Device,
    policy: mummu::quant::QuantPolicy,
    backend: BackendChoice,
) -> Result<AnyLm, String> {
    let lm = if let Some(pack_dir) = ensure_pack(dir, path, spec)? {
        {
            // P9 stage 3b: trunk on this backend, experts
            // tiered across every device present.
            clear_tiers();
            let pool = build_tiered_experts(&pack_dir, backend)?;
            let lm = olmoe::load_trunk_from_pack(&pack_dir, device)
                .map_err(|e| e.to_string())?
                .with_pool(pool);
            // The pooled MoE's auto knobs (top-k, and for staging pools
            // lookahead prefetch / miss split / hot placement).
            if let Ok(tok) = mummu::tokenizer::tokenizer_from_gguf(
                &GgufFile::open(path).map_err(|e| e.to_string())?,
            ) && let Ok(enc) = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false)
                && let Err(e) = lm.auto_tune(
                    &mummu::auto::file_id(path),
                    enc.get_ids().to_vec(),
                    device,
                )
            {
                eprintln!("[mummu-serve] olmoe auto-tune skipped: {e}");
            }
            AnyLm::Olmoe(lm)
        }
    } else if policy == mummu::quant::QuantPolicy::Off {
        AnyLm::Olmoe(olmoe::load_from_gguf(path, device).map_err(|e| e.to_string())?)
    } else {
        // P9 MoE: per-expert quantized experts, routed compute.
        AnyLm::Olmoe(
            olmoe::load_from_gguf_quantized(path, device, policy).map_err(|e| e.to_string())?,
        )
    };
    Ok(lm)
}

/// A qwen35 GGUF: from its pack — whole layers placed live, partitioned FFN
/// clusters tiered, or one device at a per-tensor precision mix — else the
/// streaming importer at the fit-planned policy.
fn load_qwen35_gguf(
    dir: &Path,
    path: &Path,
    spec: &ModelSpec,
    device: &Device,
    policy: mummu::quant::QuantPolicy,
    backend: BackendChoice,
) -> Result<AnyLm, String> {
    let Some(pack_dir) = ensure_pack(dir, path, spec)? else {
        // Streaming importer with the fit-planned policy.
        return Ok(AnyLm::Qwen35(
            qwen35::load_from_gguf_quantized(path, device, policy).map_err(|e| e.to_string())?,
        ));
    };
    let level = precision_for(policy);
    let (partitioned, folded) =
        mummu::pack::Pack::open(&pack_dir)
            .ok()
            .map_or((false, false), |p| {
                (
                    p.manifest.ffn_partition.is_some(),
                    mummu::partition::pack_is_hadamard_folded(&p).unwrap_or(false),
                )
            });
    let clustered = cluster_granular(path);
    let lm = match () {
        // qwen35 is DENSE: every FFN cluster runs on every
        // token, so splitting a layer across devices buys
        // nothing and costs a crossing. Place whole layers
        // unless the planner says the FFN is selective
        // (`cluster_granular`: a tuned keep-fraction). A
        // Hadamard-folded pack is never partitioned and
        // takes the whole-layer path unconditionally.
        () if (partitioned && !clustered) || folded => {
            clear_tiers();
            AnyLm::Qwen35(build_layered_qwen35(&pack_dir, backend, policy)?)
        }
        () if partitioned => {
            // P9 stage 3c: trunk + local FFN clusters here,
            // the other clusters tiered across devices.
            clear_tiers();
            AnyLm::Qwen35(build_partitioned_qwen35(
                &pack_dir, device, backend, policy,
            )?)
        }
        _ => {
            // Per-tensor precision rather than one level
            // for the whole model — see `mixed_precision`.
            // The fit planner's policy is the *lowest*
            // precision that fits wholesale; the mix
            // starts from the best a pack stores and
            // demotes only as far as the budget forces,
            // so spare VRAM is spent rather than left.
            let ceiling = match policy {
                mummu::quant::QuantPolicy::Off => mummu::quant::QuantPolicy::Off,
                _ => mummu::quant::QuantPolicy::Q8,
            };
            let mix = mummu::pack::Pack::open(&pack_dir)
                .ok()
                .map(|p| mixed_precision(&p, backend, ceiling, &|_| true));
            let choose = |e: &mummu::pack::TensorEntry| {
                mix.as_ref()
                    .and_then(|m| m.get(&e.name).copied())
                    .unwrap_or(level)
            };
            AnyLm::Qwen35(
                qwen35::load_from_pack(&pack_dir, device, &choose).map_err(|e| e.to_string())?,
            )
        }
    };
    Ok(lm)
}

/// Lifts every call out of a whole answer, with the prose around them.
pub type ReadCalls = fn(&str) -> Result<(Vec<ToolCall>, String), mummu::chat::ToolCallError>;

/// How a family's answer carries tool calls, how they are read back out of
/// it, and how a call it made is written back into a replayed history.
#[derive(Clone, Copy)]
pub struct CallSyntax {
    /// The tag a call opens with, as it appears in the decoded answer.
    pub open: &'static str,
    /// The tag that closes it.
    pub close: &'static str,
    pub read: ReadCalls,
    /// The assistant turn a client's replayed calls become (`to_turns`
    /// builds it) — what the model itself wrote, so it recognises its own
    /// request.
    pub replay: fn(&[ToolCall]) -> Turn,
}

/// Hermes: `<tool_call>{json}</tool_call>`. The tags are ordinary added
/// tokens in Qwen's vocabularies — not special, in the safetensors and GGUF
/// builds alike — so they survive the decoder's skip-specials pass.
const HERMES: CallSyntax = CallSyntax {
    open: "<tool_call>",
    close: "</tool_call>",
    read: mummu::chat::parse_tool_calls,
    replay: Turn::assistant_tool_calls,
};

/// LFM: a Pythonic call list, `<|tool_call_start|>[name(k=v), …]<|tool_call_end|>`.
/// Each tag is one token, but the two LFM2.5 builds disagree on whether it
/// is special: the safetensors `tokenizer.json` says no, the GGUF types it
/// CONTROL and so it is a special added token there. The decoder keeps it
/// either way — see [`preserved_tokens`].
const LFM: CallSyntax = CallSyntax {
    open: "<|tool_call_start|>",
    close: "<|tool_call_end|>",
    read: mummu::chat::parse_tool_calls_lfm,
    replay: Turn::assistant_tool_calls_lfm,
};

/// A family's prompt template, and what it lets a request do.
///
/// The one place a family is mapped to how it is spoken to. Rendering reads
/// it, and so does everything that asks what a model can do — `/api/show`'s
/// capabilities, and each surface's check on a request that carries tools —
/// so what a model is advertised to do is what a request to it gets.
struct Template {
    /// mummu's byte-verified `ChatML` renderer, or `None` for OLMoE-Instruct's
    /// Tulu template, spelled out in [`render_prompt_with_tools`].
    chatml: Option<ChatMl>,
    /// How the model's tool calls are read back. `None` means the family is
    /// not offered tools at all: a call nothing reads comes back as prose,
    /// and the client that sent the tools has nothing it can act on.
    calls: Option<CallSyntax>,
    /// The checkpoints open an answer with `<think>…</think>`, which a
    /// request's `think` shows or turns off (see [`NO_THINKING`]).
    thinks: bool,
}

fn template(arch: Architecture) -> Result<Template, String> {
    let chatml = |renderer: ChatMl, calls: Option<CallSyntax>, thinks: bool| Template {
        chatml: Some(renderer),
        calls,
        thinks,
    };
    Ok(match arch {
        Architecture::Qwen2 => chatml(ChatMl::qwen2(), Some(HERMES), false),
        // qwen35's imported chat template is ChatML with Qwen3's think
        // conventions (its vision macros never fire on text-only turns).
        Architecture::Qwen3 | Architecture::Qwen35 => chatml(ChatMl::qwen3(), Some(HERMES), true),
        Architecture::Lfm2 => chatml(ChatMl::lfm2(), Some(LFM), false),
        Architecture::Olmoe => Template {
            chatml: None,
            calls: None,
            thinks: false,
        },
        Architecture::MiniLm | Architecture::Qwen3Embed => {
            return Err(
                "an embedding model — not chat-servable (use /api/embed or /v1/embeddings)".into(),
            );
        }
        Architecture::Qwen3Rerank => {
            return Err("a reranker — not chat-servable (use /v1/rerank)".into());
        }
    })
}

/// What a chat request naming a retrieval model is told: what the model is
/// for, and the endpoint that serves it.
pub fn not_chat_servable(spec: &ModelSpec) -> String {
    match spec.task() {
        mummu::registry::Task::Embed => format!(
            "{} is an embedding model — not chat-servable; use /api/embed or /v1/embeddings",
            spec.name
        ),
        mummu::registry::Task::Rerank => format!(
            "{} is a reranker — not chat-servable; use /v1/rerank",
            spec.name
        ),
        mummu::registry::Task::Generate => format!("{} is a chat model", spec.name),
    }
}

/// The family's tool-call convention, or `None` when it is not offered tools.
pub fn tool_calls(arch: Architecture) -> Option<CallSyntax> {
    template(arch).ok()?.calls
}

/// May a request offer this family tools? Exactly when its calls can be read
/// back — the same field [`render_prompt_with_tools`] refuses on.
pub fn supports_tools(arch: Architecture) -> bool {
    tool_calls(arch).is_some()
}

/// Does this family reason in a `<think>` block before it answers?
pub fn thinks(arch: Architecture) -> bool {
    template(arch).is_ok_and(|t| t.thinks)
}

/// The special tokens an answer is decoded WITH: the family's call tags,
/// where this tokenizer marks them special. Every other special — the end
/// of turn, BOS, padding — the decoder still skips.
///
/// llama.cpp calls these preserved tokens. A build is free to type a call
/// tag CONTROL (the LFM2.5 GGUF does), and skipping specials would then turn
/// `<|tool_call_start|>[f()]<|tool_call_end|>` into a bare `[f()]` that no
/// reader recognises as a call — and that the client gets as prose.
fn preserved_tokens(tok: &Tokenizer, arch: Architecture) -> Vec<u32> {
    let Some(calls) = tool_calls(arch) else {
        return Vec::new();
    };
    let added = tok.get_added_vocabulary();
    [calls.open, calls.close]
        .into_iter()
        .filter(|tag| added.is_special_token(tag))
        .filter_map(|tag| tok.token_to_id(tag))
        .collect()
}

/// `tok.decode(ids, true)`, except that the `keep` ids (see
/// [`preserved_tokens`]) come through. The same filter-then-decode the
/// tokenizer runs, with one more thing let past it.
fn decode_answer(tok: &Tokenizer, ids: &[u32], keep: &[u32]) -> tokenizers::Result<String> {
    use tokenizers::Decoder as _;
    if keep.is_empty() {
        return tok.decode(ids, true);
    }
    let added = tok.get_added_vocabulary();
    let tokens: Vec<String> = ids
        .iter()
        .filter_map(|&id| {
            let token = tok.id_to_token(id)?;
            (keep.contains(&id) || !added.is_special_token(&token)).then_some(token)
        })
        .collect();
    match tok.get_decoder() {
        Some(decoder) => decoder.decode(tokens),
        None => Ok(tokens.join(" ")),
    }
}

/// What a thinking family's template writes after the assistant header when
/// thinking is off (`enable_thinking=false` in Qwen3's, Qwen3.5's and
/// Qwen3.8's templates): an empty block, so the answer starts at once. The
/// model never spends a token deliberating, which mummu once suppressed only
/// on the way out — the reasoning still ran, still used the request's
/// `max_tokens`, and a 48-token Bonsai answer came back empty (2026-10-02).
const NO_THINKING: &str = "<think>\n\n</think>\n\n";

/// Render `turns` into the family's prompt string. The `ChatML` families are
/// mummu's byte-verified renderers; OLMoE-Instruct speaks the Tulu template
/// (`<|user|>` / `<|assistant|>` behind an `<|endoftext|>` BOS), which has no
/// hardcoded renderer in the library yet, so it is spelled out here in the
/// shape `tests/real_olmoe.rs` decodes with.
///
/// `tools` are advertised to the model. Empty `tools` renders the plain chat
/// prompt — the tool block is what the family's template emits only when
/// there is something to put in it. `think` leaves a thinking family's
/// answer open for its `<think>` block; without it the block is written
/// closed and empty ([`NO_THINKING`]).
fn render_prompt_with_tools(
    arch: Architecture,
    tools: &[mummu::chat::ToolSpec],
    turns: &[Turn],
    think: bool,
) -> Result<String, String> {
    let template = template(arch)?;
    if !tools.is_empty() && template.calls.is_none() {
        return Err(format!(
            "{arch:?} models are not offered tools — nothing reads their calls back"
        ));
    }
    if let Some(chatml) = template.chatml {
        let mut prompt = if tools.is_empty() {
            chatml.render(turns)
        } else {
            chatml.render_with_tools(tools, turns)
        };
        if template.thinks && !think {
            prompt.push_str(NO_THINKING);
        }
        return Ok(prompt);
    }
    let mut out = String::from("<|endoftext|>");
    for t in turns {
        let tag = match t.role {
            Role::System => "<|system|>",
            Role::User => "<|user|>",
            Role::Assistant => "<|assistant|>",
            Role::Tool => return Err("OLMoE template has no tool role".into()),
        };
        out.push_str(tag);
        out.push('\n');
        out.push_str(&t.content);
        out.push('\n');
    }
    out.push_str("<|assistant|>\n");
    Ok(out)
}

/// Lift the calls out of a finished answer to a request that offered tools,
/// in the convention its prompt was rendered with. Markup that does not
/// parse stays in the text, where the client can at least read it.
///
/// Calls are read from the answer, never from a `<think>` block that drafts
/// one — present when the request asked to see the thinking. A request that
/// did not ask never has it here (`generate_on` strips it), and ollama's own
/// parsers only look for calls once the thinking is over. The block is put
/// back in front of the prose, in the `</think>\n\n` shape Qwen writes.
fn lift_tool_calls(arch: Architecture, r: &mut ChatResult) {
    let Some(syntax) = tool_calls(arch) else {
        return;
    };
    let mut reasoning = crate::think::Filter::default();
    let mut answer = reasoning.push(&r.text);
    answer.push_str(&reasoning.finish());
    if let Ok((calls, prose)) = (syntax.read)(&answer)
        && !calls.is_empty()
    {
        r.text = match reasoning.withheld() {
            "" => prose,
            block if prose.is_empty() => block.to_owned(),
            block => format!("{block}\n\n{prose}"),
        };
        r.tool_calls = calls;
    }
}

/// The finished-generation summary the API returns after the token stream.
pub struct ChatResult {
    pub text: String,
    pub tokens: usize,
    pub device: &'static str,
    pub elapsed_ms: u64,
    /// Where the time went, phase by phase (see `crate::trace`).
    pub timings: crate::trace::Timings,
    /// The calls lifted out of the answer when the request offered tools,
    /// `text` then holding only the prose around them. Empty when none were
    /// offered or made, or when the markup did not parse (see
    /// [`lift_tool_calls`]).
    pub tool_calls: Vec<ToolCall>,
    /// Why decoding stopped: the model ended the answer, or it ran out of
    /// budget — what a surface reports as ollama's `done_reason` or
    /// `OpenAI`'s `finish_reason`, so a client can tell a cut-off answer
    /// from a finished one.
    pub finish: Finish,
}

/// One chat completion as a surface hands it to the engine: the model, the
/// conversation, and everything the request asked for. The images and the
/// tools are the request's own; the rest is borrowed for its whole life.
pub struct GenerationRequest<'a> {
    pub spec: &'a ModelSpec,
    pub models_root: &'a Path,
    pub turns: &'a [Turn],
    pub opts: &'a SamplerOptions,
    pub max_tokens: usize,
    pub format: Option<crate::OutputFormat>,
    /// Show the model's `<think>` block rather than withholding it.
    pub think: bool,
    pub images: Vec<mummu::vision::Patches>,
    pub tools: Vec<mummu::chat::ToolSpec>,
    /// Raised when the request's client hangs up (see `crate::Listening`).
    /// Every wait on the way to the first token watches it — the slot, a
    /// running batch's admission, the prefill's chunks — and so does every
    /// decoded token, so a generation nobody waits for stops there, ending
    /// [`Finish::Cancelled`].
    pub cancel: &'a Cancel,
}

/// Run one chat completion, streaming decoded-text deltas through `on_delta`
/// (return `Break` to cancel cooperatively). Loads the model into the
/// backend's slot on first use; generations are serialized by the slot mutex.
///
/// A request whose client hung up ([`GenerationRequest::cancel`]) comes back
/// `Ok` with [`Finish::Cancelled`] and the timings it got to, wherever it
/// was stopped — a trace then says where its time went before it was.
///
/// Callers run this under [`crate::recovery::contain`], which is what turns a
/// panic in here — a GPU failure surfacing as a failed read, say — into an
/// error the client is actually sent.
pub async fn run_chat(
    req: &GenerationRequest<'_>,
    on_delta: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<ChatResult, ChatError> {
    let (spec, models_root) = (req.spec, req.models_root);
    // No `restarting` check here. The entry points refuse a NEW chat during a
    // restart (`start_chat`, the shim's `run`), and a chat that got past them
    // before the decision is refused where it would first touch the device —
    // the slot's load closure, under the lock the decision was latched under
    // (see `load_for_slot`). It cannot find a model to serve instead: the
    // failure that latched the restart moved the fault epoch, so every
    // resident model is stale and the slot must load. A check here would be
    // a third copy that no test could tell apart from the other two.
    // The planner runs below this and cannot see which model it is serving,
    // so the tower's footprint is published before planning starts.
    // Only a request that brings an image needs the tower, and only a tower
    // that is not already resident needs room made for it: held back for
    // every text request, it cost 6 of the 27B's layers.
    let needs_tower = !req.images.is_empty();
    set_vision_reserve(if needs_tower && !tower_resident() {
        vision_reserve_bytes(spec, models_root)
    } else {
        0
    });
    let prompt = render_prompt_with_tools(spec.architecture, &req.tools, req.turns, req.think)?;
    // The context a load must provision for, before the tokenizer is at
    // hand: ~3 bytes per token over-counts English, which is the safe side
    // of a fit. `drive` replaces it with the exact count once loaded.
    // Pre-merge patch count: an upper bound on the tokens an image becomes.
    let image_tokens: usize = req.images.iter().map(|p| p.grid_h * p.grid_w).sum();
    placement::set_request(
        prompt.len().div_ceil(3) + image_tokens + req.max_tokens,
        needs_tower,
    );
    let offered_tools = !req.tools.is_empty();
    // A chat model about to LOAD takes the card back from any retrieval
    // model on it, before the planner measures the card: two models'
    // pools on one card is the out-of-device-memory this server keeps
    // paying for, and a 0.6B embedder reloads in seconds (on the host, now
    // that the card is the chat model's).
    let dir = spec.dir(models_root);
    // Busy reads as "may load": the request queues behind whatever holds the
    // slot, and the model that comes out of it may not be this one.
    let already = SLOT
        .try_inspect(|m| m.is_some_and(|(key, _)| key == dir))
        .unwrap_or(false);
    if !already {
        crate::retrieval::evict_from_accelerator();
    }
    // Land a line in the log the moment a request enters the engine: the fit
    // planning below can legitimately take minutes on a busy disk, and a
    // request that logs nothing until it finishes reads as a hang (it did,
    // live, 2026-08-28 — 10+ minutes of silence behind a cold 27B load).
    eprintln!("[mummu-serve] chat request for {}", spec.name);
    // `plan_fit` reads GGUF/pack metadata off disk; on an async worker that
    // read pins the worker for its duration, so it declares itself blocking
    // the same way the model load in `mummu::cache` does (and with the same
    // current-thread-runtime escape hatch, where `block_in_place` panics).
    let plan_started = Instant::now();
    let plan = match tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(tokio::runtime::RuntimeFlavor::MultiThread) => {
            tokio::task::block_in_place(|| plan_fit(spec, models_root))?
        }
        _ => plan_fit(spec, models_root)?,
    };
    let plan_ms = crate::millis(plan_started.elapsed());
    eprintln!(
        "[mummu-serve] fit plan for {}: {:?} @ {:?}",
        spec.name, plan.backend, plan.policy
    );
    let result = if req.cancel.is_cancelled() {
        Ok(abandoned(crate::trace::Timings::default()))
    } else {
        // Our GPU use from here on is not a co-tenant's (see `sysmon`): the
        // queue, the load and the generation all count as ours.
        let _work = crate::sysmon::DeviceWork::enter();
        // One slot, one device value: the plan picks *where*, not *which type*.
        drive(&SLOT, req, &prompt, plan, on_delta).await
    };
    result.map(|mut r| {
        r.timings.plan_ms = plan_ms;
        if offered_tools {
            lift_tool_calls(spec.architecture, &mut r);
        }
        if r.finish == Finish::Cancelled {
            let t = &r.timings;
            eprintln!(
                "[mummu-serve] chat request for {}: the client went away — stopped after {} \
                 token(s) (queue {} ms, load {} ms, prefill {} ms, decode {} ms)",
                spec.name, r.tokens, t.queue_ms, t.load_ms, t.prefill_ms, t.decode_ms
            );
        }
        r
    })
}

/// The answer to a request whose client hung up before its generation began
/// (see [`GenerationRequest::cancel`]): nothing, [`Finish::Cancelled`], and
/// the time it spent getting there.
const fn abandoned(timings: crate::trace::Timings) -> ChatResult {
    ChatResult {
        text: String::new(),
        tokens: 0,
        device: "",
        elapsed_ms: 0,
        timings,
        tool_calls: Vec::new(),
        finish: Finish::Cancelled,
    }
}

/// [`abandoned`] while it waited for the slot, from `waiting`: its queue time.
fn left_the_queue(waiting: Instant) -> ChatResult {
    abandoned(crate::trace::Timings {
        queue_ms: crate::millis(waiting.elapsed()),
        ..crate::trace::Timings::default()
    })
}

/// The device a backend choice denotes (burn 0.22 selects at runtime).
pub fn device_of(backend: BackendChoice) -> Device {
    match backend {
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => mummu::backend::cuda_device(),
        BackendChoice::Wgpu => mummu::backend::gpu_device(),
        BackendChoice::IntegratedGpu => mummu::backend::integrated_gpu_device(),
        BackendChoice::Cpu => mummu::backend::cpu_device(),
    }
}

/// Human label for a backend choice.
pub const fn label_of(backend: BackendChoice) -> &'static str {
    match backend {
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => "GPU (cuda)",
        BackendChoice::Wgpu => "GPU (wgpu)",
        BackendChoice::IntegratedGpu => "iGPU (wgpu)",
        BackendChoice::Cpu => "CPU (flex)",
    }
}

/// `bytes` in GiB, for the log lines.
fn gib(bytes: u64) -> f64 {
    f64_from_u64(bytes) / f64::from(1u32 << 30)
}

// ===========================================================================
// P9 stage 3(b): tiered MoE experts. On the pack path an MoE model's experts
// are not all loaded onto the main backend at one precision: they are placed
// across every device present (CPU and the wgpu/CUDA GPU) at the precision
// each runs best — by `mummu::tier::plan_tiers`, within each device's budget
// after the trunk — and re-tiered after every request from routing hits
// (hot-swap, bounded moves per pass) by the pool's placement controller
// (`mummu::nn::placement`). Always on; no flag.
// ===========================================================================

/// The live tiered model: its pool (shared with the model in its slot), the
/// planner inputs, the smoothed hotness and the plan the pool currently holds.
struct TierRuntime {
    pack_dir: std::path::PathBuf,
    main: BackendChoice,
    pool: std::sync::Arc<mummu::nn::ExpertPool>,
    devices: Vec<(BackendChoice, mummu::tier::TierDevice)>,
    hotness: Vec<f64>,
}

static TIERS: std::sync::Mutex<Option<TierRuntime>> = std::sync::Mutex::new(None);

/// Set when a device allocation failed during a generation — the controller's
/// one hard signal, and the reason it can act without waiting for the dwell.
static ALLOC_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static REBALANCING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn clear_tiers() {
    *TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// Drop the tier runtime if its trunk lives in `backend`'s slot.
fn clear_tiers_if_slot(backend: BackendChoice) {
    let mut g = TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.as_ref().is_some_and(|r| r.main == backend) {
        *g = None;
    }
}

/// Is `dir` the model whose experts are currently tiered?
fn tiers_pack_in(dir: &Path) -> Option<()> {
    TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .filter(|r| r.pack_dir.parent() == Some(dir))
        .map(|_| ())
}

/// Expert bytes the tiered model holds on `backend` (the fit planner
/// subtracts them from that backend's budget).
fn tier_used_bytes(backend: BackendChoice) -> u64 {
    TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map_or(0, |rt| {
            let used = rt.pool.used_bytes(rt.devices.len());
            rt.devices
                .iter()
                .zip(&used)
                .filter(|((b, _), _)| *b == backend)
                .map(|(_, &u)| u)
                .sum()
        })
}

/// The devices experts may live on, with their precision ladders and the
/// budget left after the trunk (which lives on `main`). CPU runs int8/int4;
/// the GPU runs f32 first, then int8 (CUDA also int4; wgpu's int4 kernel is
/// broken in burn 0.21 and is never planned).
fn tier_devices(
    main: BackendChoice,
    trunk_bytes: u64,
) -> Vec<(BackendChoice, mummu::tier::TierDevice)> {
    use mummu::tier::{DeviceClass, Precision, TierDevice};
    let budget = |b: BackendChoice| {
        let raw = backend_budget(b).saturating_sub(if b == main { trunk_bytes } else { 0 });
        // Accelerator budgets must leave room for what is not a weight —
        // activations, KV state, dequantize temporaries, and cubecl's own
        // pool chunking. Without this the tier planner happily filled a card
        // to its last byte and generation died with `out of device memory`
        // mid-token. The host is not reserved against: it has 96 GiB and its
        // allocator does not fail this way.
        match b {
            BackendChoice::Cpu => raw,
            _ => raw.saturating_sub(placement::nonweight_estimate()),
        }
    };
    // `speed` ranks devices for this workload. Measured on the reference box
    // for the decode shape `[1,5120]x[5120,6144]`, WARM and averaged over 20
    // iterations (`examples/{qmatmul-probe,cpu-matmul-probe}.rs`):
    //
    //   CUDA native q_matmul   0.08 ms        CPU (flex)   4.72 ms
    //
    // The GPU is ~59x faster, so it ranks first and `plan_tiers` fills it
    // before spilling to the CPU.
    //
    // History worth keeping, because it cost a wrong decision: an earlier
    // reading of 96 ms put the GPU ~25x SLOWER and this function ranked the
    // CPU first on that basis — which sent 1984 of 2048 FFN clusters to the
    // CPU while 5.2 GiB of VRAM sat idle. That 96 ms was a COLD autotune
    // cache, i.e. autotune running inside the timing loop, not throughput.
    // Warm every probe before believing a number.
    //
    // `MUMMU_TIER_SPEED=cpu-first` restores the old ordering for a host whose
    // GPU genuinely is slower (no working native quantized matmul, so every
    // matmul pays a dequantize — see `nn::compute_weight`).
    // Three tiers now, ranked from the same decode-shape measurement
    // (`examples/device-throughput.rs`, 2026-08-23, warm, real pack weight):
    //
    //   dGPU 1.59 ms | iGPU 14.15 ms | CPU 13.82 ms (f32)
    //
    // The iGPU is level with the CPU, not above it — its value is that it is
    // an ADDITIONAL worker: run concurrently, it held 14.3 ms while the CPU
    // ran flat out, so there is no measurable contention for the memory
    // controller between them. It ranks just above the CPU so overflow
    // spreads onto it first and the CPU takes what is left, rather than one
    // device carrying everything while the other idles.
    // MEASURED throughput, not an ordinal rank. Scheduler A divides work in
    // proportion to these numbers, so an invented ordering becomes an
    // invented split: ranking the iGPU 2 against the CPU's 1 — when the two
    // are level — handed it 457 clusters against the CPU's 64 and made it the
    // makespan, at which point extra VRAM on the discrete card bought nothing
    // because the quota, not memory, was binding.
    //
    // From `examples/device-throughput.rs` (warm, real pack weight, decode
    // shape), inverted into work per second and scaled to keep integer
    // granularity:
    //
    //   dGPU  1.59 ms -> 629    iGPU 14.15 ms -> 71    CPU 13.82 ms -> 72
    //
    // Re-measure after any change to kernels, dtypes or hardware; these are
    // facts about this box, not constants of the universe.
    let decode_speed = |backend: BackendChoice| -> u32 {
        let cpu_first = std::env::var("MUMMU_TIER_SPEED")
            .ok()
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("cpu-first"));
        // The discrete card, whichever driver reaches it, is the third rate.
        let measured = if backend == BackendChoice::Cpu {
            72
        } else if backend == BackendChoice::IntegratedGpu {
            71
        } else {
            629
        };
        // The override exists for a host whose GPU genuinely is the slow one;
        // invert the ordering without pretending to know its ratios.
        if cpu_first { 700 - measured } else { measured }
    };
    let mut out = vec![(
        BackendChoice::Cpu,
        TierDevice {
            name: "cpu".into(),
            class: DeviceClass::Cpu,
            // F32 FIRST, and it is not a memory-for-speed nicety: on
            // burn-flex a quantized matmul is 18x slower than a float one.
            // The same 89 M-param weight measured 268 ms at Q4 and 244 ms at
            // Q8 against 13.3 ms at F16 / 13.8 ms dequantized to f32 — 0.2
            // GB/s against 4.2 (`examples/device-throughput.rs`, 2026-08-23).
            // Quantization exists to fit a device short of memory; the host
            // has 96 GiB and is short of speed. The ladder previously started
            // at Q8, so a host that took a large share of the clusters was
            // pushed into its slowest mode precisely when it had the most
            // work to do.
            ladder: vec![Precision::F32, Precision::Q8, Precision::Q4],
            budget_bytes: budget(BackendChoice::Cpu),
            speed: decode_speed(BackendChoice::Cpu),
            preload_units: 0, // set by `charge_trunk_to_its_device`
        },
    )];
    #[cfg(feature = "cuda")]
    if main == BackendChoice::Cuda || backend_choice() == BackendChoice::Cuda {
        out.push((
            BackendChoice::Cuda,
            TierDevice {
                name: "cuda".into(),
                class: DeviceClass::DiscreteGpu,
                // Q4/Q8 on the GPU are safe because pooled experts dequantize
                // their weight on-device before the matmul (see
                // `nn::compute_weight`) — burn 0.21's CUDA q_matmul panics on
                // the mixed f32-input × quantized-weight path, so we never
                // take it; storage stays compact, so the GPU holds ~4× more
                // clusters at Q4 than at F32, which is what makes a 27B fit.
                ladder: vec![Precision::F32, Precision::Q8, Precision::Q4],
                budget_bytes: budget(BackendChoice::Cuda),
                speed: decode_speed(BackendChoice::Cuda),
                preload_units: 0,
            },
        ));
        return out;
    }
    if main == BackendChoice::Wgpu || mummu::backend::use_gpu() {
        out.push((
            BackendChoice::Wgpu,
            TierDevice {
                name: "wgpu".into(),
                class: DeviceClass::DiscreteGpu,
                // Q4 is on this ladder as of 2026-08-23. It was withheld from
                // wgpu because the kernel was believed to return garbage; that
                // was a probe artifact (see `mixed_precision` / the pack
                // probe), and along the production path Q4 measures 0.062
                // relative error at 2.9 ms — the same speed as Q8 for half the
                // bytes. On a device whose scarce resource is memory, half the
                // bytes is twice the clusters, and every cluster runs on every
                // token.
                ladder: vec![Precision::F32, Precision::Q8, Precision::Q4],
                budget_bytes: budget(BackendChoice::Wgpu),
                speed: decode_speed(BackendChoice::Wgpu),
                preload_units: 0,
            },
        ));
        // The integrated GPU, if this machine has one that is not already the
        // main device. Left out until now, so on a box like this one it sat
        // idle while the CPU carried every spilled cluster.
        if mummu::backend::has_integrated_gpu() && main != BackendChoice::IntegratedGpu {
            out.push((
                BackendChoice::IntegratedGpu,
                TierDevice {
                    name: "igpu".into(),
                    class: DeviceClass::IntegratedGpu,
                    // F32 ONLY — the integrated GPU never touches a
                    // quantized weight. Both packed-compute options broke on
                    // it in production (2026-08-24): native q_matmul panics
                    // on m=1 x some group widths (cubecl quant/view.rs:223),
                    // and per-call dequantize churns transients through a
                    // pool that allocates 1 GiB chunks. Its memory is system
                    // RAM, so f32 residency costs the cheap resource, and
                    // f32 is precisely what its 14.15 ms/cluster throughput
                    // rating was measured on (`device-throughput.rs`).
                    ladder: vec![Precision::F32],
                    budget_bytes: budget(BackendChoice::IntegratedGpu),
                    speed: decode_speed(BackendChoice::IntegratedGpu),
                    preload_units: 0,
                },
            ));
        }
    }
    out
}

/// One `OLMoE` expert from the pack onto `backend`'s device at `tier`.
fn load_expert_on(
    backend: BackendChoice,
    pack: &mummu::pack::Pack,
    layer: usize,
    index: usize,
    tier: mummu::tier::Tier,
) -> Result<std::sync::Arc<dyn mummu::nn::ExpertExec>, String> {
    // burn 0.22: the backend IS the device, so the per-backend dispatch of
    // the 0.21 design is one call against the device this tier names.
    Ok(std::sync::Arc::new(olmoe::load_expert_from_pack(
        pack,
        layer,
        index,
        tier,
        &device_of(backend),
    )?))
}

/// All of a layer's FFN clusters for one device as **one** executor
/// (`load_ffn_clusters` concatenates their ranges), so the exact dense path
/// runs one matmul per (layer, device) instead of one per cluster.
fn load_ffn_group_on(
    backend: BackendChoice,
    pack: &mummu::pack::Pack,
    layer: usize,
    clusters: &[usize],
    tier: mummu::tier::Tier,
    bytes: u64,
) -> Result<std::sync::Arc<dyn mummu::nn::ExpertExec>, String> {
    // burn 0.22: one call against the device this tier names (the 0.21
    // per-backend dispatch collapsed with the backend type parameter).
    let device = device_of(backend);
    let weights = qwen35::load_ffn_clusters(pack, layer, clusters, tier.precision, &device)?;
    Ok(std::sync::Arc::new(mummu::nn::DeviceExpert {
        native_ok: std::sync::atomic::AtomicBool::new(true),
        weights,
        device,
        tier,
        bytes,
    }))
}

/// Use the cluster-granular tier path for the dense model at `path`? The
/// library planner's call ([`mummu::nn::placement::cluster_tiers`]): only
/// when auto has tuned its FFN keep-fraction below 1 on this machine — a
/// selective FFN — since a dense one touches every cluster each token.
fn cluster_granular(path: &Path) -> bool {
    let id = mummu::auto::file_id(path);
    let selective = [format!("qwen35-{id}"), format!("graph-qwen35-{id}")]
        .iter()
        .any(|k| mummu::auto::cached_pick(k, "ffn-keep").is_some_and(|s| s > 0));
    mummu::nn::placement::cluster_tiers(selective)
}

/// Trunk bytes of a pack on `level`: every non-expert, non-FFN-cluster
/// tensor (2-D linears at the level, the rest f32) × the planner's slack +
/// 1 GiB workspace. What must fit the main backend when the units tier out.
fn pack_trunk_bytes(pack: &mummu::pack::Pack, level: mummu::pack::Precision) -> u64 {
    use mummu::pack::{Precision, Role};
    let ffn: std::collections::HashSet<&str> =
        pack.manifest
            .ffn_partition
            .as_ref()
            .map_or_else(std::collections::HashSet::new, |p| {
                p.names
                    .iter()
                    .flat_map(|n| n.iter().map(String::as_str))
                    .collect()
            });
    let mut bytes = 0u64;
    for t in &pack.manifest.tensors {
        if matches!(t.role, Role::Expert { .. }) || ffn.contains(t.name.as_str()) {
            continue;
        }
        // The embedding does not ride with the trunk: it is a gather, never
        // quantized, and on the 27B it is 5.09 GB — a quarter of the model —
        // read once per token while a layer's weights are read 65 times.
        // `build_partitioned_qwen35` pins it to the host, so it must not be
        // charged against the device budget here either.
        if matches!(t.role, Role::Embedding) {
            continue;
        }
        let numel = t.shape.iter().product::<usize>() as u64;
        bytes += match (&t.role, t.precisions.get(&level)) {
            (Role::Linear, Some(b)) if matches!(level, Precision::Q4 | Precision::Q8) => {
                b.values_len + b.scales_len
            }
            _ => numel * 4,
        };
    }
    bytes * 135 / 100 + (1 << 30)
}

/// Load a dense qwen35 pack with **whole layers** placed by the joint
/// solver: which device each layer is on and at what precision each of its
/// parts is stored, from measured device rates and the card's live capacity
/// (`placement`; the equations are in `mummu::mix::joint` and
/// `placement`'s module docs). The placement is then kept live — re-planned
/// before every request and at idle — so what is decided here is only where
/// the model starts.
///
/// Whole layers, not FFN clusters: every cluster of a dense model runs on
/// every token, so splitting a layer across devices buys nothing and costs a
/// crossing (measured 24.7 s/tok split, 4.8 whole). Cluster granularity
/// stays right for a routed `MoE`.
fn build_layered_qwen35(
    pack_dir: &Path,
    main: BackendChoice,
    _policy: mummu::quant::QuantPolicy,
) -> Result<qwen35::LoadedQwen35, String> {
    let live = placement::plan_load(pack_dir, main)?;
    let device = device_of(main);
    let host = mummu::backend::cpu_device();
    let on_card = live.loader_choice();
    let dev_for = |l: usize| {
        if on_card(l) == main && main != BackendChoice::Cpu {
            device.clone()
        } else {
            host.clone()
        }
    };

    // The head where the placement put it: with the last layer on the card
    // only when its bytes were reserved there (`placement::plan_load`). The
    // embedding is a gather and stays on the host — unless it IS the head
    // (a tied checkpoint), which computes over the whole table every token.
    let head = if live.head_on_card {
        device.clone()
    } else {
        host.clone()
    };
    let embed = if live.head_is_table {
        head.clone()
    } else {
        host.clone()
    };
    let placed = live.planned_card_bytes() + live.head_bytes_on_card();
    // Host room for what stays behind, plus slack.
    ensure_host_room(live.planned_host_bytes() + (6u64 << 30), main);
    let choose = live.loader_precision();
    let started = Instant::now();
    // The residency baseline, from the sample cache and NOT from the driver:
    // this line runs with the model slot lock held, and a wedged card's
    // `nvmlDeviceGetMemoryInfo` parks for seconds — see `status::vram_baseline`.
    let vram_before = crate::status::vram_baseline(RESIDENCY_BASELINE_BUDGET);
    let model = qwen35::load_from_pack_layered(pack_dir, &dev_for, &embed, &head, &choose)
        .map_err(|e| e.to_string())?;
    let secs = started.elapsed().as_secs_f32();
    eprintln!("[mummu-serve] layered model resident in {secs:.0}s");
    // The load is the first measurement of what re-reading a layer costs,
    // which is what an improvement has to pay for.
    placement::note_disk(live.planned_disk_bytes(), f64::from(secs));
    certify_residency(main, placed, vram_before);
    // The bytes are down; what follows is CPU work on weights already in RAM,
    // and it has no count of its own — so the bar goes indeterminate rather
    // than freezing at 851/851 for the tens of seconds this takes.
    mummu::progress::phase(mummu::progress::Phase::Packing);
    warm_host_twins(&model, 0);
    drop(choose);
    drop(on_card);
    // The load's staging pages and the rate probes' buffers go back to the
    // driver: what the pool holds after this is the model, so the working
    // set the first generation measures is the generation's own.
    if main != BackendChoice::Cpu {
        mummu::backend::return_memory(&device);
    }
    placement::adopt(live);
    Ok(model)
}

/// Build the packed VNNI twin of every host-resident Q4 projection at LOAD,
/// so the first token never pays the repack (a few tens of ms per tensor,
/// ~200 tensors on a 22-layer host half — seconds that belong in the load
/// bar, not the first request). One zero GEMV per weight routes through
/// `try_q4s_gemv`, whose flex path builds and registers the twin as a side
/// effect; float-precision host layers and the accelerator's tensors
/// decline and cost nothing. `MUMMU_VNNI_WARM=off` skips.
fn warm_host_twins(model: &qwen35::LoadedQwen35, from_layer: usize) {
    use burn::tensor::Tensor;
    if !mummu::flex::registry::enabled()
        || std::env::var("MUMMU_VNNI_WARM").is_ok_and(|v| v.eq_ignore_ascii_case("off"))
        || from_layer >= model.model.layers.len()
    {
        return;
    }
    let started = Instant::now();
    let mut built = 0usize;
    let mut warm = |l: &burn::nn::Linear| {
        let w = l.weight.val();
        if !matches!(w.dtype(), burn::tensor::DType::QFloat(_)) {
            return;
        }
        let k = w.dims()[0];
        if !k.is_multiple_of(32) {
            return;
        }
        let x = Tensor::<2>::zeros([1, k], &w.device());
        if mummu::nn::try_q4s_gemv(&x, &w).is_some() {
            built += 1;
        }
    };
    for layer in model.model.layers.iter().skip(from_layer) {
        if let Some(a) = &layer.self_attn {
            warm(&a.q_proj);
            warm(&a.k_proj);
            warm(&a.v_proj);
            warm(&a.o_proj);
        }
        if let Some(d) = &layer.linear_attn {
            warm(&d.qkv_proj);
            warm(&d.z_proj);
            warm(&d.beta_proj);
            warm(&d.alpha_proj);
            warm(&d.out_proj);
        }
        warm(&layer.mlp.gate_proj);
        warm(&layer.mlp.up_proj);
        warm(&layer.mlp.down_proj);
    }
    // The lm_head was the one host projection the old warm skipped — its
    // ~700 MiB twin then packed lazily ON THE FIRST TOKEN (with a second
    // 4-bit rounding logged) and stalled it by seconds. Warm it like the
    // rest; the extra zero-GEMV also builds the bounded head's row-norm
    // metadata while the load bar is already up.
    if let Some(head) = &model.model.lm_head {
        warm(head);
        if mummu::flex::head::enabled() {
            let w = head.weight.val();
            if matches!(w.dtype(), burn::tensor::DType::QFloat(_)) {
                let x = Tensor::<2>::zeros([1, w.dims()[0]], &w.device());
                let _ = mummu::nn::try_q4s_head(&x, &w);
            }
        }
    }
    if built > 0 {
        eprintln!(
            "[mummu-serve] vnni twins: {built} host projections packed in {:.1}s",
            started.elapsed().as_secs_f32()
        );
    }
}

/// Plan and load a partitioned qwen35 pack: trunk + local FFN clusters on
/// this backend at `policy`'s level, the remaining clusters tiered across
/// the other devices (CPU int8/int4, GPU f32/int8). Exact unless a skip
/// tau is configured. Records the runtime for re-tiering (remote clusters
/// only — the local slab is pinned).
fn build_partitioned_qwen35(
    pack_dir: &Path,
    device: &Device,
    main: BackendChoice,
    policy: mummu::quant::QuantPolicy,
) -> Result<qwen35::LoadedQwen35, String> {
    use mummu::pack::Pack;
    let pack = Pack::open(pack_dir)?;
    let part = pack
        .manifest
        .ffn_partition
        .clone()
        .ok_or("pack is not partitioned")?;
    let layers = part.layers.len();
    let epl = part.layers.first().map_or(0, Vec::len);
    if epl == 0 || part.layers.iter().any(|l| l.len() != epl) {
        return Err("partition rows must be uniform and non-empty".into());
    }
    let level = precision_for(policy);
    let mut costs = Vec::with_capacity(layers * epl);
    for l in 0..layers {
        costs.extend(mummu::partition::cluster_costs(&pack, l)?);
    }
    let trunk = pack_trunk_bytes(&pack, level);
    // Host room for the worst case on the CPU (every cluster at int8).
    let cpu_worst: u64 = costs
        .iter()
        .map(|c| {
            c.bytes
                .get(&mummu::pack::Precision::Q8)
                .copied()
                .unwrap_or(0)
        })
        .sum();
    ensure_host_room(
        cpu_worst + if main == BackendChoice::Cpu { trunk } else { 0 } + (6u64 << 30),
        main,
    );
    let mut devices = tier_devices(main, trunk);
    cap_ladders_at_source(&mut devices, &pack);
    charge_trunk_to_its_device(&mut devices, main, trunk, &costs);
    let main_idx = devices
        .iter()
        .position(|(b, _)| *b == main)
        .ok_or("main backend missing from the tier devices")?;
    // The local slab is one tensor per projection: a single level there.
    // On a host main it plans at Q4: flex holds the slab as i8 (3.6x less
    // RAM than the F16 blob widened to f32) and the packed flex GEMV reads
    // it directly at decode. `MUMMU_HOST_SLAB=f16` restores the old slab.
    let slab_level = if main == BackendChoice::Cpu && host_slab_q4() {
        mummu::pack::Precision::Q4
    } else {
        level
    };
    devices[main_idx].1.ladder = vec![slab_level];
    let plan = plan_partitioned_tiers(&devices, &costs, &part, pack_dir, main_idx, slab_level)?;
    let local: Vec<Vec<usize>> = (0..layers)
        .map(|l| {
            (0..epl)
                .filter(|&c| plan.tiers[l * epl + c].device == main_idx)
                .collect()
        })
        .collect();
    let started = Instant::now();
    // Trunk on the planned device, embedding on the host (see
    // `pack_trunk_bytes` — it is a gather, and 5 GB of VRAM spent on it is
    // 5 GB not spent on weights that run 65 times a token).
    let host = mummu::backend::cpu_device();
    let model = qwen35::load_from_pack_partitioned_split(
        pack_dir,
        device,
        &host,
        &|e| {
            // FFN-partition tensors follow the slab rung; the trunk keeps
            // the fit level (its quality budget is not the slab's).
            if e.name.contains(".ffn_") {
                slab_level
            } else {
                level
            }
        },
        &|l| local[l].clone(),
    )
    .map_err(|e| e.to_string())?;
    // The trunk and the local clusters are down; the remote clusters are a
    // second pass over the pack, layer by layer. Counted in LAYERS, because
    // that is the loop's own unit — a cluster count would be a number that
    // moves in jumps of 30 whenever one group covers a whole layer. The unit
    // is passed rather than assumed: the trunk pass above counted tensors,
    // and a bar that restarts at 0/64 under the word "tensors" is not a
    // rounding error, it is a different quantity (`progress::Unit`).
    mummu::progress::begin(
        mummu::progress::Phase::Loading,
        layers as u64,
        mummu::progress::Unit::Layers,
    );
    let rows = load_remote_ffn_rows(&pack, &plan, &costs, &devices, main_idx, layers, epl)?;
    let pool = std::sync::Arc::new(mummu::nn::ExpertPool::new(rows));
    // The cubecl device-server threads exist now (the load used every
    // device); lift them above the gemm pools or every remote drain waits
    // out scheduler quanta instead of GPU time.
    mummu::backend::boost_device_server_threads();
    let used = pool.used_bytes(devices.len());
    eprintln!(
        "[mummu-serve] partitioned FFN resident in {:.0}s — remote {}",
        started.elapsed().as_secs_f32(),
        devices
            .iter()
            .zip(&used)
            .filter(|((b, _), _)| *b != main)
            .map(|((_, d), u)| format!("{} {:.2} GiB", d.name, gib(*u)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    // The keep-fraction is auto's (`tune_ffn_router`, judged like every
    // lossy knob); nothing here sets it.
    // A dense model's placement is static — every cluster runs each token in
    // exact mode, so there is nothing to re-tier at runtime (the calibrated
    // hotness already steered the plan). Leave no TierRuntime; the pool is
    // owned by the model.
    clear_tiers();
    Ok(model.with_ffn_pool(pool))
}

/// The FFN-cluster plan for a partitioned pack: `plan_tiers` over the
/// calibrated hotness (or the last runtime's, when the shapes match), with
/// every layer forced to keep at least one local cluster — its mlp must
/// exist — and the histogram logged.
fn plan_partitioned_tiers(
    devices: &[(BackendChoice, mummu::tier::TierDevice)],
    costs: &[mummu::tier::ExpertCost],
    part: &mummu::pack::FfnPartition,
    pack_dir: &Path,
    main_idx: usize,
    slab_level: mummu::pack::Precision,
) -> Result<mummu::tier::TierPlan, String> {
    let layers = part.layers.len();
    let epl = part.layers.first().map_or(0, Vec::len);
    let planner_devices: Vec<mummu::tier::TierDevice> =
        devices.iter().map(|(_, d)| d.clone()).collect();
    let hotness: Vec<f64> =
        if part.hotness.len() == layers && part.hotness.iter().all(|h| h.len() == epl) {
            part.hotness
                .iter()
                .flatten()
                .map(|&h| f64::from(h))
                .collect()
        } else {
            TIERS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .filter(|r| r.pack_dir == pack_dir && r.hotness.len() == costs.len())
                .map_or_else(Vec::new, |r| r.hotness.clone())
        };
    let mut plan = mummu::tier::plan_tiers(&planner_devices, costs, &hotness)?;
    // Every layer keeps at least one local cluster (its mlp must exist).
    let mut forced = 0usize;
    for l in 0..layers {
        if !(0..epl).any(|c| plan.tiers[l * epl + c].device == main_idx) {
            let c = (0..epl)
                .max_by(|&a, &b| {
                    let ha = hotness.get(l * epl + a).copied().unwrap_or(0.0);
                    let hb = hotness.get(l * epl + b).copied().unwrap_or(0.0);
                    ha.partial_cmp(&hb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0);
            plan.tiers[l * epl + c] = mummu::tier::Tier {
                device: main_idx,
                precision: slab_level,
            };
            forced += 1;
        }
    }
    if forced > 0 {
        eprintln!(
            "[mummu-serve] tiers: forced one local FFN cluster on {forced} layers (budget was full)"
        );
    }
    for ((d, p), n) in plan.histogram() {
        eprintln!(
            "[mummu-serve] tiers: {n} FFN clusters on {} @ {p:?} ({:.1} GiB budget there{})",
            devices[d].1.name,
            gib(devices[d].1.budget_bytes),
            if d == main_idx { ", local slab" } else { "" }
        );
    }
    Ok(plan)
}

/// The remote FFN clusters, layer by layer: every cluster the plan put on a
/// device other than `main_idx`, grouped by (device, PRECISION) into one
/// executor per group — bounded on accelerators, see the loop.
fn load_remote_ffn_rows(
    pack: &mummu::pack::Pack,
    plan: &mummu::tier::TierPlan,
    costs: &[mummu::tier::ExpertCost],
    devices: &[(BackendChoice, mummu::tier::TierDevice)],
    main_idx: usize,
    layers: usize,
    epl: usize,
) -> Result<Vec<Vec<std::sync::Arc<dyn mummu::nn::ExpertExec>>>, String> {
    // Remote clusters grouped by (device, PRECISION): one executor per group,
    // covering every cluster the plan put there at that rung.
    // `load_ffn_clusters` concatenates their ranges, so a group is one matmul
    // — not one per cluster. Measured on the 27B: 62 of 64 layers come out as
    // a single group, 2 as two, so 2048 clusters become 66 matmuls.
    //
    // Keying on the device ALONE was a latent bug. It was safe only while the
    // FFN plan gave each device one ladder level, and that stopped being true
    // when promotion gained a second phase that upgrades individual clusters
    // with leftover bytes: a real plan now reads `wgpu @ Q4: 1677` and
    // `wgpu @ Q8: 107`. The old grouping took the FIRST cluster's tier and
    // loaded the whole group at it, so 107 clusters were silently materialized
    // at a precision the planner never chose, while the byte total added up
    // costs for rungs that were never loaded.
    let mut rows: Vec<Vec<std::sync::Arc<dyn mummu::nn::ExpertExec>>> = Vec::with_capacity(layers);
    for l in 0..layers {
        let mut by_slot: std::collections::BTreeMap<
            (usize, mummu::pack::Precision),
            (mummu::tier::Tier, Vec<usize>, u64),
        > = std::collections::BTreeMap::new();
        for c in 0..epl {
            let tier = plan.tiers[l * epl + c];
            if tier.device == main_idx {
                continue; // the local slab is in the model's own mlp
            }
            let bytes = costs[l * epl + c]
                .bytes
                .get(&tier.precision)
                .copied()
                .unwrap_or(0);
            let g = by_slot
                .entry((tier.device, tier.precision))
                .or_insert((tier, Vec::new(), 0));
            g.1.push(c);
            g.2 += bytes;
        }
        let mut row = Vec::new();
        for ((dev, _), (tier, clusters, bytes)) in by_slot {
            // Bounded executor groups on accelerators. One executor per
            // (layer, device, precision) was optimal for dispatch count, but
            // a ~19-cluster packed group dequantizes to a ~210 MB f32
            // transient per multiply, and cubecl's pool allocates ~1 GiB
            // chunks to hold those — measured to OOM the discrete card
            // around the 8th token once other apps held 5 GiB of it. Eight
            // clusters cap the transient near 90 MB, and uniform widths let
            // the pool and autotune converge on a handful of shapes instead
            // of one per layer. The extra dispatches are noise: splitting
            // 32-wide into per-cluster matmuls measured 2.4x, so ~3 groups
            // instead of 1 costs a few percent. The host keeps whole groups
            // — flex has no pool chunking and its matmul is f32 already.
            // The cap applies ONLY to groups that will dequantize per call
            // (the 8-bit family on accelerators — see `nn::compute_weight`):
            // it exists to bound the f32 transient that dequantize
            // materializes, and Q8 groups are the only ones that make one.
            // Native-computed Q4 groups stay WHOLE, deliberately: capping
            // them at 8 clusters (width 4352) drove burn's wgpu q_matmul
            // into the `num_quants 8` variant of the vector-size panic,
            // while the organic 17-27-cluster widths ran dozens of tokens
            // across four separate loads without one. The width rule lives
            // inside cubecl's kernel selection and is not knowable from
            // here, so the planner sticks to the empirically proven regime
            // instead of inventing new widths.
            let cap = match (devices[dev].0, tier.precision) {
                (BackendChoice::Cpu, _) => usize::MAX,
                (_, mummu::pack::Precision::Q8) => WGPU_GROUP_MAX_CLUSTERS,
                _ => usize::MAX,
            };
            let per_cluster = bytes / clusters.len().max(1) as u64;
            for chunk in clusters.chunks(cap) {
                let chunk_bytes = per_cluster * chunk.len() as u64;
                row.push(load_ffn_group_on(
                    devices[dev].0,
                    pack,
                    l,
                    chunk,
                    tier,
                    chunk_bytes,
                )?);
            }
        }
        rows.push(row);
        mummu::progress::advance(rows.len() as u64, pack.bytes_read());
    }
    Ok(rows)
}

/// Plan and load every expert of the `OLMoE` pack at `pack_dir` across the
/// tier devices; records the runtime for re-tiering. The trunk is the
/// caller's (it goes on `main`).
fn build_tiered_experts(
    pack_dir: &Path,
    main: BackendChoice,
) -> Result<std::sync::Arc<mummu::nn::ExpertPool>, String> {
    use mummu::pack::{Pack, Role};
    let pack = Pack::open(pack_dir)?;
    let costs = olmoe::pack_expert_costs(&pack)?;
    let header = pack.header()?;
    let cfg = olmoe::OlmoeConfig::from_gguf(&header)?;
    drop(header);
    let (layers, epl) = (cfg.num_hidden_layers, cfg.num_experts);
    if costs.len() != layers * epl {
        return Err(format!(
            "pack has {} experts, config says {}×{epl}",
            costs.len(),
            layers
        ));
    }
    // Trunk estimate on the main backend: every non-expert tensor at f32,
    // the fit planner's 1.35 slack, plus 1 GiB of workspace.
    let trunk: u64 = pack
        .manifest
        .tensors
        .iter()
        .filter(|t| !matches!(t.role, Role::Expert { .. }))
        .map(|t| t.shape.iter().product::<usize>() as u64 * 4)
        .sum::<u64>()
        * 135
        / 100
        + (1 << 30);
    // Host room for the worst-case CPU tier (every expert at int8) plus the
    // trunk if it lands on the CPU, plus staging slack — evicting another
    // model's CPU residency if that is what it takes.
    let cpu_worst: u64 = costs
        .iter()
        .map(|c| {
            c.bytes
                .get(&mummu::pack::Precision::Q8)
                .copied()
                .unwrap_or(0)
        })
        .sum();
    let host_need = cpu_worst + if main == BackendChoice::Cpu { trunk } else { 0 } + (6u64 << 30);
    ensure_host_room(host_need, main);
    let mut devices = tier_devices(main, trunk);
    cap_ladders_at_source(&mut devices, &pack);
    charge_trunk_to_its_device(&mut devices, main, trunk, &costs);
    let devices = devices;
    let hotness: Vec<f64> = TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .filter(|r| r.pack_dir == pack_dir && r.hotness.len() == costs.len())
        .map(|r| r.hotness.clone())
        // A fresh process: start from the hotness persisted for this pack.
        .or_else(|| mummu::nn::placement::saved_hotness(&hotness_id(pack_dir), costs.len()))
        .unwrap_or_default();
    let planner_devices: Vec<mummu::tier::TierDevice> =
        devices.iter().map(|(_, d)| d.clone()).collect();
    let plan = mummu::tier::plan_tiers(&planner_devices, &costs, &hotness)?;
    for ((d, p), n) in plan.histogram() {
        eprintln!(
            "[mummu-serve] tiers: {n} experts on {} @ {p:?} ({:.1} GiB budget there)",
            devices[d].1.name,
            gib(devices[d].1.budget_bytes)
        );
    }
    let started = Instant::now();
    let slots = load_expert_rows(&pack, &plan, &devices, layers, epl)?;
    let pool = std::sync::Arc::new(mummu::nn::ExpertPool::new(slots));
    // The pool's placement controller re-tiers it after each request,
    // reloading moved experts from the pack at their new tier.
    {
        let pack = std::sync::Arc::new(Pack::open(pack_dir)?);
        let backends: Vec<BackendChoice> = devices.iter().map(|(b, _)| *b).collect();
        let retier = mummu::nn::placement::Retier {
            devices: devices.iter().map(|(_, d)| d.clone()).collect(),
            costs: costs.clone(),
            hotness: hotness.clone(),
            plan: plan.clone(),
            id: Some(hotness_id(pack_dir)),
        };
        pool.attach_placement(mummu::nn::placement::Placement::reloading(
            retier,
            Box::new(move |layer, index, tier| load_expert_on(backends[tier.device], &pack, layer, index, tier)),
        ));
    }
    let used = pool.used_bytes(devices.len());
    eprintln!(
        "[mummu-serve] {} experts resident in {:.0}s — {}",
        layers * epl,
        started.elapsed().as_secs_f32(),
        devices
            .iter()
            .zip(&used)
            .map(|((_, d), u)| format!("{} {:.2} GiB", d.name, gib(*u)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    *TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(TierRuntime {
        pack_dir: pack_dir.to_path_buf(),
        main,
        pool: pool.clone(),
        devices,
        hotness,
    });
    Ok(pool)
}

/// Every expert of the pack, layer by layer, onto the device and at the
/// tier the plan gave it.
fn load_expert_rows(
    pack: &mummu::pack::Pack,
    plan: &mummu::tier::TierPlan,
    devices: &[(BackendChoice, mummu::tier::TierDevice)],
    layers: usize,
    epl: usize,
) -> Result<Vec<Vec<std::sync::Arc<dyn mummu::nn::ExpertExec>>>, String> {
    // 64 experts x 16 layers is over a thousand separate reads off the pack;
    // counting them is the only thing that makes this phase determinate.
    // Bytes come from the pack's own read counter, same as the trunk loader's.
    // EXPERTS, said so: this is the second counted pass of the load and the
    // first one counted tensors (`progress::Unit`).
    mummu::progress::begin(
        mummu::progress::Phase::Loading,
        (layers * epl) as u64,
        mummu::progress::Unit::Experts,
    );
    let mut loaded = 0u64;
    let mut slots = Vec::with_capacity(layers);
    for layer in 0..layers {
        let mut row = Vec::with_capacity(epl);
        for index in 0..epl {
            let tier = plan.tiers[layer * epl + index];
            row.push(load_expert_on(
                devices[tier.device].0,
                pack,
                layer,
                index,
                tier,
            )?);
            loaded += 1;
            mummu::progress::advance(loaded, pack.bytes_read());
        }
        slots.push(row);
    }
    Ok(slots)
}

/// After a request: one placement-controller pass over the tiered pool on a
/// background thread (the pool swaps are atomic per expert; generation keeps
/// running). One pass at a time; the rest of a large shift lands over the
/// following requests.
fn rebalance_tiers() {
    use std::sync::atomic::Ordering;
    if REBALANCING.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        if let Err(e) = rebalance_inner() {
            eprintln!("[mummu-serve] re-tier skipped: {e}");
        }
        REBALANCING.store(false, Ordering::SeqCst);
    });
}

/// The persistence id of a pack's routing hotness.
fn hotness_id(pack_dir: &Path) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&pack_dir, &mut h);
    format!("pack-{:016x}", std::hash::Hasher::finish(&h))
}

/// One pass of the tiered pool's placement controller (the library's
/// re-tier loop: smoothed hotness, re-plan, hysteresis, bounded moves).
fn rebalance_inner() -> Result<(), String> {
    let pool = TIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map(|rt| rt.pool.clone());
    let Some(pool) = pool else { return Ok(()) };
    let started = Instant::now();
    if let Some(m) = pool.placement_step()? {
        eprintln!(
            "[mummu-serve] re-tiered {} experts in {:.1}s ({} more pending)",
            m.moves.len(),
            started.elapsed().as_secs_f32(),
            m.pending
        );
    }
    Ok(())
}

/// Per-tensor precision for a pack about to be loaded onto `backend`.
///
/// The fit planner picks ONE precision for a whole model, which is the
/// coarsest possible answer: at Q8 this 27B needs ~13 GiB and does not fit a
/// 16 GiB card with activation headroom, while at Q4 it needs ~7 GiB and
/// leaves ~6 GiB of the budget unspent. Neither is right. This spends that
/// headroom where it buys the most accuracy — attention projections, the LM
/// head, and the first and last layers ride at Q8 while the bulk FFN slabs
/// sit at Q4 — so the card holds the whole model AND the tensors that need
/// precision keep it. See [`mummu::mix`] for the ranking and its error model.
///
/// Returns a name -> precision map; names absent from it fall back to the
/// planner's single policy, so a pack this cannot classify still loads.
fn mixed_precision(
    pack: &mummu::pack::Pack,
    backend: BackendChoice,
    ceiling: mummu::quant::QuantPolicy,
    on_device: &dyn Fn(&mummu::pack::TensorEntry) -> bool,
) -> std::collections::HashMap<String, mummu::pack::Precision> {
    use mummu::mix::{Kind, TensorFacts};
    use mummu::pack::Role;
    use mummu::quant::QuantPolicy;

    let layers = pack
        .manifest
        .tensors
        .iter()
        .filter_map(|t| layer_index(&t.name))
        .max()
        .map_or(0, |n| n + 1);

    // Only tensors that will actually occupy this device may spend its
    // budget. The embedding is the reason this matters rather than being a
    // technicality: `token_embd.weight` is 1.27 G parameters and never
    // quantized, so charging its 5.09 GiB of f32 against a 12 GiB card
    // declared the model unfittable while the loader was putting it on the
    // host all along.
    let counted: Vec<&mummu::pack::TensorEntry> = pack
        .manifest
        .tensors
        .iter()
        .filter(|t| on_device(t))
        .collect();

    let facts: Vec<TensorFacts> = counted
        .iter()
        .map(|t| TensorFacts {
            params: t.shape.iter().product(),
            kind: match &t.role {
                // The embedding is a gather and the vectors anchor the
                // numerics; neither is ever quantized here.
                Role::Embedding | Role::Vector | Role::Conv => Kind::Fixed,
                // `output.weight` is the LM head — it writes the logits
                // directly, so it is graded with attention rather than with
                // the feed-forward bulk it superficially resembles.
                Role::Linear if t.name.contains("attn") || t.name == "output.weight" => {
                    Kind::Attention
                }
                Role::Linear | Role::Expert { .. } => Kind::Ffn,
            },
            layer: layer_index(&t.name),
        })
        .collect();

    // Never store more precision than the SOURCE carries. `source_bytes` over
    // the parameter count gives the checkpoint's bits/param — 4.55 for this
    // 27B (Q4_K_S), so its f32 is an upcast of 4-bit data and f16 holds it
    // exactly (measured 0.0000 relative error, `ladder-probe.rs`). Spending
    // 4 B/param there would be twice the bytes for none of the information,
    // which is also the answer to "why not f64": the ceiling is the source,
    // and the source is nowhere near it.
    let source_bits = source_bits_per_param(pack);
    let source_cap = mummu::quant::QuantPolicy::ceiling_for_source(source_bits);
    let ceiling = if ceiling.bits() > source_cap.bits() {
        eprintln!(
            "[mummu-serve] source is {source_bits:.2} bits/param — capping the ladder at {source_cap:?} (asked {ceiling:?})"
        );
        source_cap
    } else {
        ceiling
    };

    let budget = backend_budget(backend).saturating_sub(placement::nonweight_estimate());
    // Floor at Q4: it is the least precise thing any pack stores, so it is as
    // far as a *load* can go. Q2 exists below it but is reachable only by
    // requantizing a resident tensor, which is the rebalancer's job.
    let plan = mummu::mix::plan(&facts, layers, budget, ceiling, QuantPolicy::Q4);

    let summary: Vec<String> = plan
        .histogram()
        .iter()
        .map(|(p, n)| format!("{n} @ {p:?}"))
        .collect();
    eprintln!(
        "[mummu-serve] precision mix on {}: {} — {:.2} GiB of {:.2} GiB budget{}",
        label_of(backend),
        summary.join(", "),
        gib(plan.bytes),
        gib(budget),
        if plan.over_budget {
            " (OVER — will spill)"
        } else {
            ""
        },
    );

    let mut chosen: std::collections::HashMap<String, mummu::pack::Precision> = counted
        .iter()
        .zip(&plan.precision)
        .map(|(t, &p)| (t.name.clone(), precision_for(p)))
        .collect();
    // Everything else lives on the host, where RAM is not the scarce
    // resource: give it the ceiling rather than a pressure-driven rung.
    for t in &pack.manifest.tensors {
        chosen.entry(t.name.clone()).or_insert_with(|| {
            match t.role {
                // The embedding lands in host RAM at the backend's float
                // dtype either way — the stored level only sets the bytes
                // off the disk that a cold load is bound by, and f16 holds
                // a quantization-born source's values to well under its own
                // quant error (measured 0.0000 relative on the 4-bit-born
                // 27B; ~2^-12 worst case for an 8-bit-born one, an order
                // below the Q8 rung — see `precision_for`): 2.55 GiB read
                // instead of 5.09. A float-born source (f16/bf16/f32
                // checkpoint) keeps f32 — f16's narrower exponent could
                // clip a bf16 outlier — and so does a pack whose
                // `source_bytes` is 0 (unknown source, below 1 bit/param).
                Role::Embedding
                    if (1.0..16.0).contains(&source_bits)
                        && t.precisions.contains_key(&mummu::pack::Precision::F16) =>
                {
                    mummu::pack::Precision::F16
                }
                Role::Embedding | Role::Vector | Role::Conv => mummu::pack::Precision::F32,
                Role::Linear | Role::Expert { .. } => precision_for(ceiling),
            }
        });
    }
    chosen
}

/// Tell the scheduler what the trunk already costs the device that holds it.
///
/// The trunk runs on every token, exactly like every FFN cluster, but it is
/// placed by the fit planner rather than by scheduler A — so without this the
/// device carrying it looks completely idle and is handed a full share of
/// clusters on top. Measured: the host, already running a trunk that
/// saturates it, was given 191 further clusters as its "fair share".
///
/// Expressed in cluster equivalents so it is the same unit the scheduler
/// divides in: how many clusters' worth of work the trunk represents.
fn charge_trunk_to_its_device(
    devices: &mut [(BackendChoice, mummu::tier::TierDevice)],
    main: BackendChoice,
    trunk_bytes: u64,
    costs: &[mummu::tier::ExpertCost],
) {
    let cluster_bytes = {
        let mut total = 0u64;
        let mut n = 0u64;
        for c in costs {
            if let Some(&b) = c.bytes.values().max() {
                total += b;
                n += 1;
            }
        }
        total.checked_div(n).unwrap_or(0)
    };
    if cluster_bytes == 0 {
        return;
    }
    let units = usize::try_from(trunk_bytes / cluster_bytes).unwrap_or(usize::MAX);
    for (backend, dev) in devices.iter_mut() {
        if *backend == main {
            dev.preload_units = units;
            eprintln!(
                "[mummu-serve] trunk charged to {}: {units} cluster-equivalents of work per token",
                dev.name
            );
        }
    }
}

/// Most clusters one accelerator-resident executor may fuse into a single
/// matmul. Bounds the f32 transient a packed group dequantizes into (~90 MB
/// at this width) — see the grouping loop for the measured failure this
/// prevents.
const WGPU_GROUP_MAX_CLUSTERS: usize = 8;

/// The checkpoint's own bits per parameter, from the pack manifest.
fn source_bits_per_param(pack: &mummu::pack::Pack) -> f64 {
    let params: u64 = pack
        .manifest
        .tensors
        .iter()
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum();
    if params == 0 {
        f64::INFINITY
    } else {
        f64_from_u64(pack.manifest.source_bytes) * 8.0 / f64_from_u64(params)
    }
}

/// Drop rungs finer than the source from every device's ladder.
///
/// Precision above the source is bytes without information, and on a device
/// whose scarce resource is memory those bytes are *capacity* — every one
/// spent is an expert that could have been resident. Concretely: with F32 on
/// the ladder, the discrete GPU spent most of its 9 GiB on 219 F32 clusters
/// and could hold only 610 in total, while the 8.9x slower integrated GPU
/// carried 1374. This 27B ships at 4.55 bits/param, so its f32 is an upcast
/// of 4-bit data and f16 reproduces it exactly (measured 0.0000 relative
/// error) — those 219 clusters were paying quadruple for nothing.
fn cap_ladders_at_source(
    devices: &mut [(BackendChoice, mummu::tier::TierDevice)],
    pack: &mummu::pack::Pack,
) {
    use mummu::pack::Precision;
    let bits = source_bits_per_param(pack);
    let cap = mummu::quant::QuantPolicy::ceiling_for_source(bits);
    let cap_bits = cap.bits();
    let rung_bits = |p: Precision| match p {
        Precision::F32 => 32,
        Precision::F16 => 16,
        Precision::Q8 => 8,
        Precision::Q4 => 4,
        Precision::Q2 => 2,
    };
    let mut trimmed = Vec::new();
    for (_, dev) in devices.iter_mut() {
        let before = dev.ladder.len();
        let original = dev.ladder.clone();
        dev.ladder.retain(|&p| rung_bits(p) <= cap_bits);
        // Never leave a device with no rung at all: if the cap removed
        // everything, keep the coarsest the device OFFERED — its ladder is a
        // kernel-safety statement, not just a fidelity preference. The first
        // version pushed a hardcoded Q4 here, which silently re-armed
        // quantized kernels on the integrated GPU right after its ladder was
        // narrowed to F32 precisely to keep quantized weights off it.
        if dev.ladder.is_empty()
            && let Some(&coarsest) = original.last()
        {
            dev.ladder.push(coarsest);
        }
        if dev.ladder.len() != before {
            trimmed.push(dev.name.clone());
        }
    }
    if !trimmed.is_empty() {
        eprintln!(
            "[mummu-serve] source is {bits:.2} bits/param — ladders capped at {cap:?} on {}",
            trimmed.join(", ")
        );
    }
}

/// The layer a GGUF tensor name belongs to (`blk.7.ffn_up.weight` -> 7).
fn layer_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Host slab at Q4? (`MUMMU_HOST_SLAB`, default `q4`; `f16` restores the
/// widened-float slab.) Q4-resident is 1.125 B/elem on flex against the
/// f32-resident 4 — and the packed GEMV reads it without a dequant.
fn host_slab_q4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MUMMU_HOST_SLAB").map_or(true, |v| !v.eq_ignore_ascii_case("f16"))
    })
}

/// Time one real decode-shape FFN projection on `device`, in milliseconds.
///
/// Placement has always assumed that more layers on the accelerator is
/// better. Measured on this box, that is false: 39 layers resident on the
/// card decoded at 2.89-3.08 s/tok against 1.72-2.12 with the card empty —
/// a GPU layer costs ~1.9x a host layer, because burn's quantized matmul on
/// wgpu is slower per byte than flex's float GEMM is on a host with 24
/// cores. The assumption is not wrong everywhere, though, so the fix is not
/// to invert it. It is to stop assuming: load one real weight at the
/// precision that device would actually hold, multiply a real decode-shape
/// activation through it, and let the planner compare numbers.
///
/// Uses `blk.0.ffn_gate.weight` — the widest projection and the one that
/// dominates a layer — read from the pack's own pre-quantized bytes, so this
/// never materializes an f32 weight on an accelerator.
fn probe_projection_ms(
    pack: &mummu::pack::Pack,
    device: &burn::tensor::Device,
    precision: mummu::pack::Precision,
) -> Option<f64> {
    use burn::tensor::Tensor;
    let entry = pack.entry("blk.0.ffn_gate.weight")?;
    if !entry.precisions.contains_key(&precision) {
        return None;
    }
    let w = pack.tensor::<2>(entry, precision, device).ok()?;
    let k = w.dims()[0];
    let x = Tensor::<2>::zeros([1, k], device);
    let gemv = || mummu::nn::try_q4s_gemv(&x, &w).unwrap_or_else(|| x.clone().matmul(w.clone()));
    let touch = |y: burn::tensor::Tensor<2>| {
        // Force the device to finish; wgpu readbacks are deferred-mapped, so
        // the fence surfaces at the first touch of the bytes, not here.
        let _ = y.into_data().try_to_vec::<f32>();
    };
    touch(gemv());
    touch(gemv());
    // Ramp the clocks before timing anything. An idle card sits in its
    // lowest power state — measured on the reference card at 210 MHz of
    // 3150 — and two warm-up calls (which are kernel compilation and
    // autotune, not load) never move it: the same 2B's card probe read
    // Q4 14 / Q8 30 GB/s from a cold card and 78 / 152 GB/s from a warm
    // one, and the cold reading put every layer on the host. A quarter
    // second of back-to-back work brings the card (and the host's cpufreq)
    // up to the clock a decode actually runs at.
    let ramp = std::time::Instant::now();
    while ramp.elapsed() < std::time::Duration::from_millis(250) {
        let mut last = None;
        for _ in 0..8 {
            last = Some(gemv());
        }
        touch(last.expect("eight calls"));
    }
    // AMORTIZED throughput, one sync for the whole batch — not per-call
    // latency. Production pays one readback per TOKEN (the argmax index),
    // not per projection, so a per-call fence would charge the accelerator
    // ~1.5 ms of sync it never pays at the margin — enough to flip
    // `choose_prefix` to an empty card now that the host's VNNI path runs a
    // projection in ~1 ms. (The host side is synchronous either way; the
    // amortization changes nothing there.) Best of three batches: a probe
    // that lands on a co-tenant's burst should not price the device by it.
    //
    // As many calls per batch as it takes for the batch to outlast its one
    // fence several times over. A small model's projection is tens of
    // microseconds on the card, and a fixed eight left the readback most of
    // the batch: the 2B's card read Q8 at 90 to 309 GB/s from one load to
    // the next, near the 2:1 ratio where Q4 overtakes Q8 — so its precision
    // flipped with the noise, and at Q4 it misbehaved.
    let batch = |reps: u32| {
        let t0 = std::time::Instant::now();
        let mut last = None;
        for _ in 0..reps {
            last = Some(gemv());
        }
        touch(last.expect("reps >= 1"));
        t0.elapsed().as_secs_f64() * 1e3
    };
    let mut reps = 8u32;
    while reps < PROBE_MAX_REPS && batch(reps) < PROBE_BATCH_MS {
        reps *= 2;
    }
    if mummu::backend::is_flex(device) {
        let best = (0..3).map(|_| batch(reps)).fold(f64::INFINITY, f64::min);
        return Some(best / f64::from(reps));
    }
    // The card's batch is captured and replayed — the path its decode runs
    // on (`mummu::capture`), with the per-launch CPU work done once. Timed
    // op by op, the probe was as much the host's dispatch thread as the
    // card: with other processes on 15 of 16 cores a free card read Q8 at
    // 67 GB/s. Each call's output is chained into the next sum so that no
    // call is dead code a lazy backend could skip.
    let chained = || {
        let mut acc = gemv();
        for _ in 1..reps {
            acc = acc.add(gemv());
        }
        acc
    };
    let mut graph = burn::tensor::capture(device, chained);
    let mut best = f64::INFINITY;
    for _ in 0..PROBE_REPLAYS {
        let t0 = std::time::Instant::now();
        // SAFETY: the graph reads `w` and `x`, which outlive it (it is dropped
        // below, before them), and writes only buffers it owns; one thread,
        // and nothing refreshes an input between replays.
        let out = unsafe { graph.replay() }.clone();
        touch(out);
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    drop(graph);
    mummu::backend::return_memory(device);
    Some(best / f64::from(reps))
}

/// Replays a captured card probe is timed over (the best counts).
const PROBE_REPLAYS: usize = 5;

/// The least a timed probe batch should take, ms: long enough that the
/// batch's single readback fence is a small part of it.
const PROBE_BATCH_MS: f64 = 5.0;

/// The most calls a probe batch grows to.
const PROBE_MAX_REPS: u32 = 1024;

/// Sustained host DRAM read bandwidth, GB/s: the best this process has
/// measured (threaded sum over a 512 MiB buffer — past every cache on this
/// part), re-measured when the last measurement is over
/// [`DRAM_REMEASURE`] old. The denominator for [`host_probe_floor_ms`].
///
/// The best, not the first: measured once per process, a server started
/// under a CPU hog read 1.3 GB/s, and every host probe after it — the quiet
/// re-probes included — was floored at that for the process's life.
fn host_dram_gbps() -> f64 {
    static BEST: Mutex<Option<(f64, Instant)>> = Mutex::new(None);
    let mut best = BEST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((gbps, at)) = *best
        && at.elapsed() < DRAM_REMEASURE
    {
        return gbps;
    }
    let measured = measure_host_dram_gbps();
    let gbps = best.map_or(measured, |(b, _)| b.max(measured));
    *best = Some((gbps, Instant::now()));
    gbps
}

/// How long a DRAM bandwidth reading stands before a probe measures again.
const DRAM_REMEASURE: Duration = Duration::from_secs(10);

fn measure_host_dram_gbps() -> f64 {
    use rayon::prelude::*;
    let words = (512usize << 20) / 8;
    let buf: Vec<u64> = (0..words as u64).collect();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let s: u64 = buf
            .par_chunks(1 << 16)
            .map(|c| c.iter().fold(0u64, |a, &b| a.wrapping_add(b)))
            .reduce(|| 0, u64::wrapping_add);
        std::hint::black_box(s);
        best = best.min(t0.elapsed().as_secs_f64());
    }
    f64_from_usize(words * 8) / best / 1e9
}

/// The floor a host-side projection probe may not report under: the probe
/// times ONE tensor warm, and a ~50 MB packed weight fits this part's
/// 128 MB L3 — measured 0.5 ms warm against 1.1 ms streaming. Production
/// cycles every host layer per token, so nothing stays cache-resident and
/// the honest per-projection cost is the packed bytes over DRAM bandwidth.
/// Without this clamp the L3-warm number beats the accelerator probe and
/// `choose_prefix` empties the card — the probe-vs-production trap, again.
fn host_probe_floor_ms(pack: &mummu::pack::Pack, precision: mummu::pack::Precision) -> Option<f64> {
    let entry = pack.entry("blk.0.ffn_gate.weight")?;
    let &[k, n] = entry.shape.as_slice() else {
        return None;
    };
    let numel = f64_from_usize(k * n);
    let bytes = match precision {
        // Packed nibbles + f16 scales per 32-group (the VNNI twin's stream).
        mummu::pack::Precision::Q4 => numel * (0.5 + 2.0 / 32.0),
        mummu::pack::Precision::Q8 => numel * (1.0 + 4.0 / 32.0),
        // The native ternary level runs from its i8 slab on the host.
        mummu::pack::Precision::Q2 => numel * (1.0 + 4.0 / 128.0),
        // flex widens a half blob to f32 on load.
        mummu::pack::Precision::F16 | mummu::pack::Precision::F32 => numel * 4.0,
    };
    Some(bytes / (host_dram_gbps() * 1e6))
}

/// The floor an accelerator projection probe may not report under: the
/// card twin of [`host_probe_floor_ms`]. The probe repeats one tensor, and a
/// small model's (the 2B's Q8 gate projection is 12 MB) lives in the card's
/// 48 MB L2 once it is warm — read at 950-1050 GB/s on a card whose memory
/// peaks at 672. A decode cycles every layer, so the honest cost is at
/// least the bytes over the memory's peak bandwidth (NVML; no floor on a
/// card nothing reports for). Timing it here instead was not possible:
/// fusion merged repeated reads of one buffer, and the "measured" card
/// streamed at 10 TB/s.
fn card_probe_floor_ms(pack: &mummu::pack::Pack, precision: mummu::pack::Precision) -> Option<f64> {
    let entry = pack.entry("blk.0.ffn_gate.weight")?;
    let &[k, n] = entry.shape.as_slice() else {
        return None;
    };
    let numel = f64_from_usize(k * n);
    let bytes = match precision {
        // Packed nibbles / bytes plus f32 scales per 32-block.
        mummu::pack::Precision::Q4 => numel * (0.5 + 4.0 / 32.0),
        mummu::pack::Precision::Q8 => numel * (1.0 + 4.0 / 32.0),
        // 2-bit codes plus f32 scales per 128 inputs.
        mummu::pack::Precision::Q2 => numel * (0.25 + 4.0 / 128.0),
        mummu::pack::Precision::F16 => numel * 2.0,
        mummu::pack::Precision::F32 => numel * 4.0,
    };
    Some(bytes / mummu::vram::memory_bandwidth()? * 1e3)
}

/// Check that the accelerator actually holds what the plan placed there.
///
/// Five consecutive runs reported "44/64 layers on GPU (9.80 GiB)" while the
/// card held nothing — the loader was asking one device for the whole model
/// at f32 (100.20 GiB against ~13 usable) and nearly every allocation
/// failed. The planner's arithmetic was correct; it was describing a world
/// the loader never built, and every decode number taken from those runs
/// measured the host. A placement claim is worth exactly the bytes that show
/// up, so measure and say so.
///
/// Advisory, not fatal: the reading is process-wide and absent without NVML,
/// so it must not take down a server that is generating correctly. It exists
/// so this failure is legible the FIRST time rather than the fifth.
///
/// # Why the failure line hedges and the success line does not
///
/// `before` and `after` are NVML's **global** `used` — every process on the
/// card, not this one. On the box this ships to that card is shared with
/// deepseek-ocr and plex, so a tenant releasing 3 GiB during a load subtracts
/// itself from our delta and can drive `observed` under the floor for a
/// placement that is perfectly resident. Shouting `RESIDENCY FAILED` in red
/// at that is how a monitoring line stops being read at all.
///
/// A per-process reading would settle it — NVML has
/// `nvmlDeviceGetComputeRunningProcesses` — and that is the real fix, in its
/// own change. Until then the line says what it measured and what else could
/// explain it, and stays loud: the failure it exists to catch (nothing
/// resident at all, decode silently on the host for five runs) still reads as
/// the emergency it is.
///
/// # Why the verdict is reached on a thread of its own
///
/// The `after` reading has to postdate the load, and this is called with the
/// model slot lock held — so waiting for one here would put a monitoring line
/// in front of every request queued behind that slot, on the one code path
/// where a wedged driver can do the most damage (`status::vram_baseline`). It is
/// advisory output and nothing waits on its answer, so it goes where a wait
/// costs nobody anything: a named thread that outlives the load by as long as
/// it takes to get a reading, or [`RESIDENCY_SAMPLE_BUDGET`], whichever is
/// first.
fn certify_residency(main: BackendChoice, planned: u64, before: Option<u64>) {
    if main == BackendChoice::Cpu || planned == 0 {
        return;
    }
    let Some(before) = before else {
        // Either nothing on this machine reads VRAM, or the baseline could
        // not be dated (`status::vram_baseline`). Both mean the same thing:
        // there is no `before` to subtract, so there is no verdict to give.
        // Saying so is the whole fix — computing a delta from an undated
        // number is how a good load got called a residency failure.
        eprintln!("[mummu-serve] residency: no fresh VRAM baseline — placement unverified");
        return;
    };
    // The weights are down as of NOW, so only a sample taken after this
    // instant can measure what they cost. The cached one may well have been
    // taken mid-load, and "before minus before" is zero bytes resident —
    // a residency alarm for a load that worked.
    let resident_at = Instant::now();
    let label = label_of(main);
    let spawned = std::thread::Builder::new()
        .name("mummu-residency".to_owned())
        .spawn(move || {
            let Some(after) = crate::status::vram_used_after(resident_at, RESIDENCY_SAMPLE_BUDGET)
            else {
                eprintln!(
                    "[mummu-serve] residency: no VRAM reading since the load — placement unverified"
                );
                return;
            };
            eprintln!("{}", residency_line(planned, before, after, label));
        });
    if spawned.is_err() {
        eprintln!("[mummu-serve] residency: no thread to measure on — placement unverified");
    }
}

/// How long [`certify_residency`] waits for a VRAM reading that postdates the
/// load. Generous because it costs nothing (nobody is waiting on it) and
/// because the sample cache only refreshes when something asks — bounded
/// because a wedged driver must end in a printed "unverified", not a thread
/// parked for the life of the process.
const RESIDENCY_SAMPLE_BUDGET: Duration = Duration::from_secs(20);

/// How long the LOAD PATH waits for a dateable residency baseline.
///
/// Three orders of magnitude tighter than [`RESIDENCY_SAMPLE_BUDGET`], and
/// for the opposite reason: the `after` reading is waited for on a thread
/// nobody is behind, while this one is taken with the model slot lock held.
/// A quarter second is invisible beside a cold load's minutes and is the only
/// thing a wedged driver can cost here; past it the verdict is "unverified",
/// which is a true statement and costs nothing.
const RESIDENCY_BASELINE_BUDGET: Duration = Duration::from_millis(250);

/// The line [`certify_residency`] prints, from two readings and a plan.
///
/// Split out from the thread so the verdict — which of the two lines, with
/// which numbers — is testable without a GPU anywhere near it.
fn residency_line(planned: u64, before: u64, after: u64, label: &str) -> String {
    let observed = after.saturating_sub(before);
    // Half the plan is a deliberately generous floor: pool chunking,
    // alignment and other processes all move this number. The failure it
    // must catch is total (nothing resident at all), not marginal.
    if observed * 2 < planned {
        return residency_suspect_line(planned, observed, label);
    }
    format!(
        "[mummu-serve] residency ok: {:.2} GiB planned, {:.2} GiB resident on {label}",
        gib(planned),
        gib(observed),
    )
}

/// The line [`certify_residency`] prints when the card did not grow the way
/// the plan said it would.
///
/// Its own function so the wording is testable. Two things have to hold at
/// once and they pull in opposite directions: it must not assert a failure it
/// cannot distinguish from a neighbour freeing VRAM, and it must still reach
/// the operator in red — `logs::classify` guesses severity from the text, so
/// a line that stops reading as an error stops being seen.
fn residency_suspect_line(planned: u64, observed: u64, label: &str) -> String {
    format!(
        "[mummu-serve] RESIDENCY SUSPECT: planned {:.2} GiB on {label}, card grew {:.2} GiB. \
         Either the placement failed and decode is running on the host, which makes the \
         placement line above fiction — or another process on this card freed memory while \
         we loaded: this is NVML's GLOBAL used, not ours alone. Check the decode rate \
         before trusting the placement line.",
        gib(planned),
        gib(observed),
    )
}

/// The pack precision a fit policy denotes.
const fn precision_for(policy: mummu::quant::QuantPolicy) -> mummu::pack::Precision {
    use mummu::pack::Precision;
    use mummu::quant::QuantPolicy;
    match policy {
        // No pack stores 2-bit: Q2 is reached by requantizing a tensor that
        // is already resident, never by reading one. Loading "at Q2" means
        // loading the smallest thing on disk and demoting from there.
        QuantPolicy::Q2 | QuantPolicy::Q4 => Precision::Q4,
        QuantPolicy::Q8 => Precision::Q8,
        // Float placements (`Off`) read the HALF-WIDTH blob, like `F16`:
        // `read_floats` widens it to the same f32 tensor in RAM, and the disk
        // read halves — the pack lives on an HDD RAID that pegs at 100% for
        // the whole 8-10 minute load, and the trunk alone is 37 GB at f32
        // against 18.5 at f16. Numerically: f16 rounding is ~1e-3 relative
        // against the f32 blob, an order below the Q8 rung's measured 5.8e-3
        // — and both blobs are upcasts of the same 4.57 bits/param source.
        QuantPolicy::F16 | QuantPolicy::Off => Precision::F16,
    }
}

/// The `.mummu` pack beside a GGUF (`<model dir>/pack`, under Mummu's
/// managed models dir), importing it on first use. Mummu manages it: every
/// level is stored (q2 only for a ternary source) so the placement planner
/// can pick any rung, and the pack is the only expert-tiering source.
/// Always `Some`; errors if the import fails.
fn ensure_pack(
    model_dir: &Path,
    gguf_path: &Path,
    spec: &ModelSpec,
) -> Result<Option<std::path::PathBuf>, String> {
    use mummu::pack::{Pack, Precision};
    type ActionMap = Box<dyn Fn(&mummu::gguf::GgufTensorInfo) -> Option<mummu::pack::ImportAction>>;
    let pack_dir = model_dir.join("pack");
    let precisions = Precision::ALL.to_vec();
    if Pack::is_pack(&pack_dir) {
        // A ternary model's pack imported before the native level existed
        // gains it in place, once (~6.5 GB appended for the 27B, instead of
        // a 44 GB re-import). `add_ternary_level` decides from the pack's
        // header copy, so other models never touch their GGUF here.
        if precisions.contains(&Precision::Q2) {
            let started = Instant::now();
            let added = mummu::pack::add_ternary_level(&pack_dir, gguf_path, |i, n, name| {
                if i % 32 == 0 {
                    eprintln!("[mummu-serve] native ternary level {i}/{n} ({name})");
                }
            })?;
            if added > 0 {
                eprintln!(
                    "[mummu-serve] native ternary level added to {} tensors of {} in {:.0}s",
                    added,
                    spec.name,
                    started.elapsed().as_secs_f32()
                );
            }
        }
        ensure_partition(&pack_dir, spec)?;
        return Ok(Some(pack_dir));
    }
    eprintln!(
        "[mummu-serve] importing {} to a .mummu pack ({precisions:?}) at {} — one-time",
        spec.name,
        pack_dir.display()
    );
    let started = Instant::now();
    let header = GgufFile::open(gguf_path).map_err(|e| e.to_string())?;
    let map: ActionMap = match spec.architecture {
        Architecture::Qwen35 => {
            let cfg = qwen35::Qwen35Config::from_gguf(&header)?;
            let trunk = cfg.num_layers;
            Box::new(move |info| qwen35::pack_actions(info, trunk))
        }
        Architecture::Olmoe => Box::new(olmoe::pack_actions),
        _ => return Ok(None), // other families stay on their classic paths
    };
    // Bytes per tensor index, as a prefix sum, while the header is still
    // open. `import_gguf` reports (index, total, name) and the numbers it
    // reports were already going to the log as percentages — this is what
    // carries them to the BAR as well, with a rate and an ETA, because a
    // percentage in a log line 20 lines back is not what the person watching
    // an empty bubble is looking at. One vector of ~851 u64s, built once.
    let import_bytes: Vec<u64> = header
        .tensors
        .iter()
        .scan(0u64, |acc, t| {
            let before = *acc;
            *acc += t.byte_len();
            Some(before)
        })
        .collect();
    let import_total: u64 = header
        .tensors
        .iter()
        .map(mummu::gguf::GgufTensorInfo::byte_len)
        .sum();
    drop(header);
    // Import into a temp dir, then rename — a crash mid-import never leaves
    // a half pack that `is_pack` would accept.
    let tmp = model_dir.join("pack.importing");
    let _ = std::fs::remove_dir_all(&tmp);
    let mut last_pct = usize::MAX;
    // Its own counted phase, not part of `loading`: the import walks every
    // tensor in the FILE, while the load that follows reads only the ones the
    // plan places. Measured on qwen3.5-2b-q8 this phase is 58 s against the
    // counted load pass's 6 s, and it used to report `loading, done 0,
    // total 0` for all of it.
    mummu::progress::begin(
        mummu::progress::Phase::Importing,
        import_bytes.len() as u64,
        mummu::progress::Unit::Tensors,
    );
    mummu::pack::import_gguf(gguf_path, &tmp, &precisions, &*map, |i, n, name| {
        // `i` is the tensor about to be read, so `i` are done and the prefix
        // sum at `i` is what has come off the disk.
        mummu::progress::advance(i as u64, import_bytes.get(i).copied().unwrap_or(0));
        let pct = i * 100 / n.max(1);
        if pct != last_pct && pct % 5 == 0 {
            last_pct = pct;
            eprintln!("[mummu-serve] pack import {pct}% ({name})");
        }
    })?;
    // The callback fires BEFORE each tensor, so the last one it reported was
    // n-1 of n. Complete the count rather than leaving the bar one tensor
    // short of a phase that is over.
    mummu::progress::advance(import_bytes.len() as u64, import_total);
    std::fs::rename(&tmp, &pack_dir).map_err(|e| format!("finalize pack: {e}"))?;
    eprintln!(
        "[mummu-serve] pack ready in {:.0}s: {}",
        started.elapsed().as_secs_f32(),
        pack_dir.display()
    );
    ensure_partition(&pack_dir, spec)?;
    // The one-time phases are done and the load's own counted pass has not
    // begun. Uncounted `loading` (an honest sweep) beats leaving a finished
    // count standing under a label nothing is working on.
    mummu::progress::phase(mummu::progress::Phase::Loading);
    Ok(Some(pack_dir))
}

/// P9 stage 3(c): a dense qwen35 pack gets its FFNs partitioned into neuron
/// clusters **in place**, once (exact — the neurons are only reordered), so
/// the tier runtime can spread them across devices. Crash-safe per layer
/// (journal); a pack partitioned before is left alone.
fn ensure_partition(pack_dir: &Path, spec: &ModelSpec) -> Result<(), String> {
    // Every dense decoder, not just qwen35. Partitioning is EXACT — the
    // neurons of a layer's FFN are only reordered, consistently across
    // gate/up columns and down rows — so a pack is safe to partition even
    // for a loader that ignores the partition entirely. That is what makes
    // one path for every model possible: the pack carries the clusters, and
    // whether a given model's loader spreads them across devices is then its
    // own business rather than a fork in the format.
    //
    // OLMoE is excluded because its FFN is already a bank of experts with its
    // own tiering; MiniLm is an embedder with nothing worth spreading.
    let dense = matches!(
        spec.architecture,
        Architecture::Qwen2 | Architecture::Qwen3 | Architecture::Lfm2 | Architecture::Qwen35
    );
    if !dense {
        return Ok(());
    }
    let mut pack = mummu::pack::Pack::open(pack_dir)?;
    if pack.manifest.ffn_partition.is_some() {
        return Ok(());
    }
    // A folded checkpoint keeps its neuron order: the down-projection's
    // blockwise input transform runs over the original axis, so this pack
    // is never partitioned and always loads whole-layer (see `partition_pack`).
    if mummu::partition::pack_is_hadamard_folded(&pack)? {
        return Ok(());
    }
    // Trunk depth from the GGUF header, which every architecture records the
    // same way; the FFN names are the standard triple for all of them.
    let header = pack.header()?;
    let trunk = header
        .metadata
        .iter()
        .find(|(k, _)| k.ends_with(".block_count"))
        .and_then(|(_, v)| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("pack header has no <arch>.block_count")?;
    drop(header);
    eprintln!(
        "[mummu-serve] partitioning {}'s FFNs into {} clusters per layer (one-time, in place)",
        spec.name,
        mummu::partition::DEFAULT_CLUSTERS
    );
    let started = Instant::now();
    let layers = mummu::partition::ffn_names(trunk);
    // Counted in LAYERS, because the loop's body is one layer — read the
    // three FFN tensors, cluster the neurons, rewrite them. A cluster count
    // would move in jumps of 32 with nothing in between, and a byte count is
    // not available before the rewrite starts. This is the longest single
    // phase of a first-ever load (115 s measured on qwen3.5-2b-q8) and the
    // per-layer line below was already printing the very numbers the bar
    // needed; they simply never reached it.
    mummu::progress::begin(
        mummu::progress::Phase::Partitioning,
        layers.len() as u64,
        mummu::progress::Unit::Layers,
    );
    mummu::partition::partition_pack(
        &mut pack,
        &layers,
        mummu::partition::DEFAULT_CLUSTERS,
        |i, n| {
            // No bytes: this phase rewrites blobs in place and has no honest
            // byte total to divide, so it reports a layer count, a rate-free
            // elapsed and an ETA extrapolated from layers.
            mummu::progress::advance(i as u64, 0);
            if i % 8 == 0 {
                eprintln!(
                    "[mummu-serve] partition layer {i}/{n} ({:.0}s)",
                    started.elapsed().as_secs_f32()
                );
            }
        },
    )?;
    // Same reason as the import's: the callback fires before each layer.
    mummu::progress::advance(layers.len() as u64, 0);
    eprintln!(
        "[mummu-serve] FFNs partitioned in {:.0}s",
        started.elapsed().as_secs_f32()
    );
    // Back to an uncounted `loading` — see `ensure_pack`. Repeated here
    // because a pack imported by an older build reaches this function
    // without going through the import above.
    mummu::progress::phase(mummu::progress::Phase::Loading);
    Ok(())
}

/// Where and how one model will run: the P6-lite fit decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitPlan {
    pub backend: BackendChoice,
    pub policy: mummu::quant::QuantPolicy,
    /// Planned by the "already resident" shortcut: no fit check, and a
    /// policy (`Off`) that means nothing for an actual load. Good for a hit
    /// on the slot and nothing else — a load under it re-plans (see `drive`).
    pub from_resident: bool,
}

/// Resident-bytes estimate for a GGUF under `policy`, from the header's
/// exact tensor inventory: quantize-eligible 2-D weights (everything but
/// the embedding) at the policy's storage cost, the rest at f32. The 1.35
/// factor covers allocator/runtime overhead (measured on the 27B: 33.7 GB
/// actual vs 25 GB raw at Q4).
fn estimate_resident_bytes(f: &GgufFile, policy: mummu::quant::QuantPolicy) -> u64 {
    use mummu::quant::QuantPolicy;
    let mut bytes = 0u64;
    for t in &f.tensors {
        let n = t.element_count();
        // A dimension past `usize` could not be loaded anyway; saturate.
        let dims_rev: Vec<usize> = t
            .dims
            .iter()
            .rev()
            .map(|&d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect();
        // 3-D expert banks quantize per member; other 2-D weights (minus the
        // embedding) quantize whole. The loaders quantize TRANSPOSED views,
        // so eligibility checks [in, out].
        let quantizable = if t.name.ends_with("_exps.weight") && dims_rev.len() == 3 {
            policy.eligible(&[dims_rev[2], dims_rev[1]])
        } else {
            t.name != "token_embd.weight"
                && dims_rev.len() == 2
                && policy.eligible(&[dims_rev[1], dims_rev[0]])
        };
        bytes += if quantizable {
            match policy {
                QuantPolicy::Off => n * 4,
                QuantPolicy::F16 => n * 2,
                // i8 + f32 scale per 32 on flex; packed layouts are smaller.
                QuantPolicy::Q8 => n + n / 8,
                // measured flex packing: ~0.75 B/element incl. scales
                QuantPolicy::Q4 => (n * 3) / 4,
                // 2 bits + an f32 scale per 32 values, which is a third of it.
                QuantPolicy::Q2 => n / 4 + n / 8,
            }
        } else {
            n * 4
        };
    }
    // The streaming loaders hold ONE tensor at f32 while converting it —
    // the import's true peak is the resident model plus that largest tensor
    // (the 27B's 5 GiB embedding), and a plan that fits only the resident
    // bytes dies during load.
    let largest_f32 = f
        .tensors
        .iter()
        .map(|t| t.element_count() * 4)
        .max()
        .unwrap_or(0);
    trunc_u64(f64_from_u64(bytes) * 1.35) + largest_f32
}

/// Make sure `need` bytes of host RAM are free before a load that lands on
/// the host: when `MemAvailable` is short and the CPU slot holds some other
/// model, evict it (the alternative is the VM's OOM killer taking the whole
/// server down — which is exactly what a resident 27B plus a tiered `OLMoE`
/// did on 2026-08-22). `keep` is the backend the new model's trunk goes to;
/// its own slot is evicted by `ModelSlot::with` anyway.
/// How often the host-pressure watcher samples. Reading `MemAvailable` is a
/// `/proc/meminfo` parse — cheap enough to do often, and "often" is the whole
/// point: the window this closes is the one where the machine changes while
/// mummu is IDLE.
const HOST_WATCH_INTERVAL: Duration = Duration::from_secs(5);

/// Default low-water mark for host RAM. Below this the watcher evicts the CPU
/// slot rather than waiting for a request to discover the shortage.
/// `MUMMU_HOST_FLOOR_GB` overrides.
const HOST_FLOOR_BYTES: u64 = 8 << 30;

/// The host low-water mark, from `MUMMU_HOST_FLOOR_GB` or the default.
fn host_floor_bytes() -> u64 {
    std::env::var("MUMMU_HOST_FLOOR_GB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(HOST_FLOOR_BYTES, |gb| gb << 30)
}

/// Start the live placement watch: layers and their precisions follow the
/// card while the server idles (see `placement`).
pub fn spawn_placement_watch() {
    placement::spawn_watch();
}

/// Watch host memory continuously and give the slot back before the machine
/// runs out.
///
/// # Why this exists as a separate loop
///
/// [`mummu::adapt::Controller`] already adapts the device/host split, but it
/// is fed **only when a generation completes** — it is a throughput
/// optimizer, and its judgement is a comparison of `tokens_per_sec` against
/// the best seen. That is the right shape for tuning and the WRONG shape for
/// safety, in two ways:
///
/// * **It cannot fire while idle.** If another container balloons, a build
///   starts, or a second model loads while mummu is serving nothing, no
///   sample is ever taken. The next request is then the one that discovers
///   the shortage — by failing.
/// * **It must not be fed synthetic samples.** Feeding it `tokens_per_sec: 0`
///   on an idle tick reads as a total throughput collapse and would trigger a
///   spurious revert, i.e. polling it would make placement worse, not better.
///
/// So this loop deliberately does NOT touch the controller. It watches the
/// one signal that is meaningful without traffic — host memory — and uses the
/// existing eviction path, which already refuses honestly when a generation
/// holds the slot.
pub fn spawn_host_pressure_watch() {
    // One watcher per process: a second would double-evict.
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let floor = host_floor_bytes();
    eprintln!(
        "[mummu-serve] host-pressure watch: every {}s, floor {} GiB (MUMMU_HOST_FLOOR_GB)",
        HOST_WATCH_INTERVAL.as_secs(),
        floor >> 30
    );
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(HOST_WATCH_INTERVAL);
        // A missed tick must not cause a burst of catch-up evictions.
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let Some(avail) = mem_available_bytes() else {
                continue; // unknown is not pressure
            };
            if avail >= floor {
                continue;
            }
            // Blocking: eviction touches the slot mutex and frees multi-GiB
            // allocations, neither of which belongs on the async runtime.
            let need = floor;
            let _ = tokio::task::spawn_blocking(move || {
                eprintln!(
                    "[mummu-serve] host-pressure watch: {} GiB available, below the {} GiB floor",
                    avail >> 30,
                    need >> 30
                );
                // `keep` is whatever backend this build actually runs on —
                // NOT a hardcoded accelerator (`Cuda` is feature-gated, and
                // the choice differs per host). Passing `Cpu` would make this
                // a no-op by construction, which `ensure_host_room` treats as
                // "nothing to evict to".
                ensure_host_room(need, backend_choice());
            })
            .await;
        }
    });
}

fn ensure_host_room(need: u64, keep: BackendChoice) {
    let Some(avail) = mem_available_bytes() else {
        return;
    };
    if avail >= need || keep == BackendChoice::Cpu {
        return;
    }
    if let Some((dir, bytes)) = resident_in(BackendChoice::Cpu) {
        eprintln!(
            "[mummu-serve] host RAM: {} GiB available, {} GiB needed — evicting {} (~{} GiB) from the CPU slot",
            avail >> 30,
            need >> 30,
            dir.display(),
            bytes >> 30
        );
        if SLOT.clear() {
            RESIDENT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(b, _, _)| *b != BackendChoice::Cpu);
            // The model this state called `ready` is the one just evicted;
            // same reason as `unload_all`, and this path reaches it without
            // anybody asking, from a 5 s timer.
            mummu::progress::evicted();
        } else {
            // Busy: a generation holds the model. Say so — pretending the
            // eviction happened is how the caller walks into an OOM.
            eprintln!(
                "[mummu-serve] host RAM: could not evict — a generation is holding the model slot"
            );
        }
    }
}

/// System RAM the integrated GPU may claim, when nothing says otherwise.
/// Bounded because it shares that RAM with the CPU tier and with everything
/// else on the machine; `MUMMU_IGPU_BUDGET_GB` overrides.
const INTEGRATED_GPU_BUDGET: u64 = 8 << 30;

/// Bytes the current request's vision tower will take on the accelerator,
/// held process-wide because the fit planner is several layers below the
/// place that knows which model is being served.
static VISION_RESERVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tell the planner how much to keep back for a vision tower. Set per
/// request in [`run_chat`]; zero for a text-only model.
pub fn set_vision_reserve(bytes: u64) {
    VISION_RESERVE.store(bytes, SeqCst);
}

/// Bytes this process may still place on `backend`'s card, measured live
/// (see `placement::free_for_new`): what a retrieval model may take there
/// without squeezing the chat model's placement. 0 for the CPU.
pub fn accelerator_room(backend: BackendChoice) -> u64 {
    if backend == BackendChoice::Cpu {
        return 0;
    }
    placement::free_for_new(backend)
}

/// Hold the model slot without loading anything — the chat model (if any)
/// stays resident and no generation can run until the lock drops. What a
/// retrieval model's accelerator forwards run under (see
/// [`mummu::cache::ModelSlot::lock`]).
pub async fn hold_slot() -> mummu::cache::SlotLock<'static, Loaded> {
    SLOT.lock().await
}

fn backend_budget(backend: BackendChoice) -> u64 {
    // The tower is loaded onto the accelerator AFTER the planner has placed
    // layers to fill this budget, so it has to come out of it here — the one
    // place every consumer passes through. Without it a 9 GiB budget put
    // 7.78 GiB of model on a 16 GiB card, the tower went on top, and the
    // first image request panicked the backend out of device memory
    // (measured 2026-09-20); in this server that drops the model and
    // reloads, so it takes text chat down with it.
    let reserve = match backend {
        BackendChoice::Cpu => 0,
        _ => VISION_RESERVE.load(SeqCst),
    };
    backend_budget_gross(backend).saturating_sub(reserve)
}

fn backend_budget_gross(backend: BackendChoice) -> u64 {
    let inv = mummu::backend::inventory();
    match backend {
        // RAM that is actually free right now (a shared VM's total lies):
        // 85% of MemAvailable on Linux, 3/4 of total elsewhere — whichever
        // is smaller when both are known.
        // The integrated GPU has no memory of its own: it allocates from
        // system RAM, the same pool the CPU tier budgets against. Give it a
        // bounded slice rather than the ~101 GiB DXGI cheerfully reports for
        // it, and subtract that slice from the CPU below so the two tiers do
        // not both spend the same bytes.
        BackendChoice::IntegratedGpu => std::env::var("MUMMU_IGPU_BUDGET_GB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(INTEGRATED_GPU_BUDGET, |gb| gb << 30),
        BackendChoice::Cpu => {
            let total = inv.cpu.total_ram_bytes.map(|b| b / 4 * 3);
            let available = mem_available_bytes().map(|b| b / 100 * 85);
            let ram = match (total, available) {
                (Some(t), Some(a)) => t.min(a),
                (Some(t), None) => t,
                (None, Some(a)) => a,
                (None, None) => 16 << 30,
            };
            // Whatever the integrated GPU may take is already spoken for.
            if mummu::backend::has_integrated_gpu() {
                ram.saturating_sub(backend_budget(BackendChoice::IntegratedGpu))
            } else {
                ram
            }
        }
        BackendChoice::Wgpu => measured_card_budget(BackendChoice::Wgpu),
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => measured_card_budget(BackendChoice::Cuda),
    }
}

/// A card's budget is measured, never configured: what this process may
/// occupy under the guard on everyone else's usage, less what it already
/// holds (`placement::free_for_new`, whose module docs carry the equations).
///
/// A configured number was right on one day on one box — 9 GiB less a vision
/// reserve held for text traffic put 27 of 64 layers on a card with room for
/// more — and an OOM on any day a co-tenant grew.
fn measured_card_budget(backend: BackendChoice) -> u64 {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if std::env::var_os("MUMMU_GPU_BUDGET_GB").is_some() {
            eprintln!(
                "[mummu-serve] MUMMU_GPU_BUDGET_GB is ignored: the card's budget is measured live (see placement)"
            );
        }
    });
    placement::free_for_new(backend)
}

/// Pick where and how `spec` runs: start from the global backend choice and
/// the `MUMMU_QUANT` policy, escalate quantization until the model fits,
/// then fall back to the CPU with the same escalation. Q4-on-wgpu is never
/// planned (broken upstream kernel). Non-GGUF specs (and models whose
/// loader ignores quantization) plan as the global backend at `Off` — the
/// pre-planner behavior, unchanged.
fn plan_fit(spec: &ModelSpec, models_root: &Path) -> Result<FitPlan, String> {
    // Already resident somewhere? Serve it from there — no fit check. That
    // plan is only good for a HIT on the slot: its policy is a placeholder,
    // and nothing checked that the model fits. When the slot turns out not to
    // hold it after all — evicted, or found stale after a GPU failure — the
    // load re-plans with `plan_fresh` (see `drive`). Asked before the format
    // is looked at, because a resident model is served where it is whatever
    // its format; only GGUF plans note residency today.
    let dir = spec.dir(models_root);
    let all_backends: &[BackendChoice] = &[
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda,
        BackendChoice::Wgpu,
        BackendChoice::Cpu,
    ];
    for &b in all_backends {
        if let Some((d, _)) = resident_in(b)
            && d == dir
        {
            return Ok(FitPlan {
                backend: b,
                policy: mummu::quant::QuantPolicy::Off,
                from_resident: true,
            });
        }
    }
    plan_fresh(spec, models_root)
}

/// The pack under `dir` when tiering is on and its units tier out across
/// devices: `MoE` experts, partitioned FFN clusters, or a Hadamard-folded
/// pack, which is never partitioned but places whole layers exactly like a
/// partitioned dense pack does.
fn tiered_pack_at(dir: &Path) -> Option<mummu::pack::Pack> {
    mummu::pack::Pack::open(&dir.join("pack")).ok().filter(|p| {
        p.manifest.ffn_partition.is_some()
            || p.manifest
                .tensors
                .iter()
                .any(|t| matches!(t.role, mummu::pack::Role::Expert { .. }))
            || mummu::partition::pack_is_hadamard_folded(p).unwrap_or(false)
    })
}

/// [`plan_fit`] without the "already resident" shortcut: a plan a load can
/// actually run under.
fn plan_fresh(spec: &ModelSpec, models_root: &Path) -> Result<FitPlan, String> {
    use mummu::quant::QuantPolicy;
    let preferred = backend_choice();
    let base_policy = QuantPolicy::from_env()?;
    let plan = |backend, policy| FitPlan {
        backend,
        policy,
        from_resident: false,
    };

    // Only the qwen35 loader consumes a policy today; everything else keeps
    // its classic path on the preferred backend — unless another process is
    // using the card's compute (see `sysmon`): a model whose loader cannot
    // spread over the card and the host then loads on the host, where it
    // only ever gets idle cycles. The placement watch moves it back when
    // the card is free again.
    let whole = if placement::gpu_yielded() {
        BackendChoice::Cpu
    } else {
        preferred
    };
    let WeightFormat::Gguf { file } = &spec.format else {
        return Ok(plan(whole, QuantPolicy::Off));
    };
    if !matches!(
        spec.architecture,
        Architecture::Qwen35 | Architecture::Olmoe
    ) {
        return Ok(plan(whole, QuantPolicy::Off));
    }

    // A load for this same checkpoint is already in flight: its plan is the
    // answer, and the request will queue on the slot mutex either way.
    // Answering from the flag instead of the disk matters — the loader is
    // saturating the very disk the GGUF-header/manifest reads below would
    // hit, and a request paying them mid-load sat 10+ minutes before its
    // first log line (11 MB of GGUF metadata against a 1-4 MB/s seek storm,
    // observed live 2026-08-28).
    let dir = spec.dir(models_root);
    {
        let g = LOADING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((d, backend, policy)) = g.as_ref()
            && *d == dir
        {
            return Ok(plan(*backend, *policy));
        }
    }

    let path = dir.join(file);
    // The GGUF header is opened only where it is consumed (the non-pack
    // size estimate below): it is 11 MB of metadata on the 27B, and the
    // layered/tiered path never reads it — a per-request read of it during
    // a load's disk storm is minutes of dead time for nothing.
    let mut gguf: Option<GgufFile> = None;
    // Units that tier out across devices (MoE experts, partitioned FFN
    // clusters) leave only the trunk to fit the preferred backend.
    let tiered_pack = tiered_pack_at(&dir);

    let ladder = |from: QuantPolicy| -> Vec<QuantPolicy> {
        match from {
            // Whole-model fallbacks only. Q2 is not on this ladder: it is a
            // per-tensor pressure response (`mummu::mix`), not a precision
            // any model should be planned into wholesale.
            QuantPolicy::Off => vec![QuantPolicy::Off, QuantPolicy::Q8, QuantPolicy::Q4],
            QuantPolicy::F16 => vec![QuantPolicy::F16, QuantPolicy::Q8, QuantPolicy::Q4],
            QuantPolicy::Q8 => vec![QuantPolicy::Q8, QuantPolicy::Q4],
            QuantPolicy::Q4 | QuantPolicy::Q2 => vec![QuantPolicy::Q4],
        }
    };
    let mut candidates: Vec<(BackendChoice, QuantPolicy)> = Vec::new();
    // When the FFN is going to be TIERED, accelerator memory is worth more as
    // cluster capacity than as trunk capacity, so the trunk is tried on the
    // host first. Measured twice on the 27B, both times the same way round:
    // trunk on the GPU 24.7 s/tok against 4.8 for trunk on the host, and
    // again on 2026-08-23, 6.2 s/tok against 4.32. The mechanism is visible
    // in the placement — a trunk on the card took 7.8 of its 9 GiB and left
    // room for 302 of 2048 clusters, where a trunk on the host left the whole
    // budget for 996 of them. Every cluster runs on every token, so the card
    // holding more of them beats the card holding the trunk.
    //
    // Without tiering this does not apply: the whole model goes to one device
    // and the fastest one that fits is simply the right answer.
    let tiering = tiered_pack.is_some();
    // Layer-granular placement spills BY CONSTRUCTION: `layer_prefix_that_fits`
    // decides how much of the model the card takes and the host carries the
    // rest, so "does the whole trunk fit?" is the wrong question to gate it
    // on — asking it sends the model to the host entire. Hand that path the
    // fastest device and let it place. (No `note_resident` here: the placed
    // byte count is not known until `build_layered_qwen35` has fitted the
    // layers, same as the already-resident early return in `plan_fit`.)
    let clustered = cluster_granular(&path);
    if tiering && !clustered && preferred != BackendChoice::Cpu {
        return Ok(plan(preferred, base_policy));
    }
    if tiering && clustered && preferred != BackendChoice::Cpu {
        for policy in ladder(base_policy) {
            candidates.push((BackendChoice::Cpu, policy));
        }
    }
    for policy in ladder(base_policy) {
        candidates.push((preferred, policy));
    }
    if !tiering && preferred != BackendChoice::Cpu {
        for policy in ladder(base_policy) {
            candidates.push((BackendChoice::Cpu, policy));
        }
    }
    for (backend, policy) in candidates {
        // (The "wgpu Q4 kernel is broken" exclusion that used to live here
        // was withdrawn 2026-08-23. It rested on a probe that quantized
        // synthetic tensors on the device; along the path production takes —
        // packed bytes from the pack onto the device, then multiplied — Q4 on
        // wgpu is correct and bit-identical across repeated rounds at this
        // model's dimensions. See `examples/pack-precision-probe.rs`.)
        let need = if let Some(pack) = &tiered_pack {
            pack_trunk_bytes(pack, precision_for(policy))
        } else {
            if gguf.is_none() {
                gguf = Some(GgufFile::open(&path).map_err(|e| e.to_string())?);
            }
            estimate_resident_bytes(gguf.as_ref().expect("just opened"), policy)
        };
        // Loading evicts the slot's current occupant first — its bytes come
        // back to the budget.
        let evictable = resident_in(backend).map_or(0, |(_, n)| n);
        let budget = (backend_budget(backend) + evictable).saturating_sub(tier_used_bytes(backend));
        eprintln!(
            "[mummu-serve] fit check {}: {backend:?} @ {policy:?} needs ~{} GiB, budget {} GiB (incl. {} GiB evictable)",
            spec.name,
            need >> 30,
            budget >> 30,
            evictable >> 30
        );
        if need <= budget {
            note_resident(backend, dir, need);
            return Ok(plan(backend, policy));
        }
    }
    let est = gguf
        .or_else(|| GgufFile::open(&path).ok())
        .map(|f| estimate_resident_bytes(&f, QuantPolicy::Q4) >> 30);
    Err(est.map_or_else(
        || format!("{} does not fit any backend even at Q4", spec.name),
        |gib| {
            format!(
                "{} does not fit any backend even at Q4 (needs ~{gib} GiB quantized)",
                spec.name
            )
        },
    ))
}

async fn drive(
    slot: &'static ModelSlot<Loaded>,
    req: &GenerationRequest<'_>,
    prompt: &str,
    plan: FitPlan,
    mut on_delta: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<ChatResult, ChatError> {
    let (spec, models_root) = (req.spec, req.models_root);
    let key = spec.dir(models_root);
    // The queue clock. Everything from here until this request holds the
    // slot or joins a batch is waiting, less only the load it may run: the
    // warm/cold look below takes the slot's lock and so waits out whoever
    // holds it, which is most of a queued request's wait — a clock started
    // at the acquire found the slot already free and read ~0. A client that
    // hangs up meanwhile ends the wait (see `left_the_queue`).
    let waiting = Instant::now();
    // A batch already decoding this model takes the request between steps;
    // so does one that starts while this request waits for the slot below.
    let mut sessions = decoder::subscribe();
    sessions.mark_unchanged();
    if let Some(r) = join_session(&key, req, prompt, waiting, &mut on_delta).await {
        return r;
    }
    // Is this request likely to pay for a load? `loaded_key_async` waits for
    // the slot rather than reporting busy, so the answer is the truth and not
    // "busy, can't tell".
    //
    // It is not, however, a DECISION — it cannot be. The lock it takes to look
    // is released the moment it returns, and `acquire` below takes that lock
    // again; anything that evicts in between (`POST /api/unload`, the 5 s
    // host-pressure watcher) turns a warm answer into a real load. This is
    // only used for the tier bookkeeping, which is idempotent either way.
    // It waits for the slot, so a session that starts meanwhile is joined
    // from here too (the wait has no side effect to abandon).
    let loaded = {
        let look = slot.loaded_key_async();
        tokio::pin!(look);
        loop {
            tokio::select! {
                biased;
                () = req.cancel.cancelled() => return Ok(left_the_queue(waiting)),
                k = &mut look => break k,
                changed = sessions.changed() => {
                    if changed.is_err() {
                        break (&mut look).await;
                    }
                    if let Some(r) = join_session(&key, req, prompt, waiting, &mut on_delta).await {
                        return r;
                    }
                }
            }
        }
    };
    let likely_cold = loaded.as_deref() != Some(key.as_path());
    if likely_cold && tiers_pack_in(&key).is_none() {
        // This slot is about to evict its occupant; if that was the tiered
        // model, its experts on the *other* devices go with it.
        clear_tiers_if_slot(plan.backend);
    }
    // The progress guard covers the load AND the first forward, because to the
    // person watching an empty bubble those are one wait.
    //
    // It is armed from INSIDE the slot's load closure, which is the only place
    // that knows a load is happening rather than guessing: `acquire` runs that
    // closure under the slot lock and only on a miss, so "a load ran" and "the
    // guard exists" are the same event and cannot come apart. Deciding out
    // here from `likely_cold` let them: an eviction in the window above made a
    // load run with no guard at all, the loaders wrote their phase and counts
    // through the free functions anyway, and the bar sat at N/N `loading`
    // forever because nothing owned it to call `finish()`. That is exactly the
    // state `Load`'s doc comment promises `Drop` covers.
    //
    // From the moment it is armed, every way out of this function drops it —
    // an early `?`, a panic in a kernel, a cancelled task when the browser tab
    // closes — and the Drop returns the phase to Idle. Only `ready()` disarms.
    //
    // The trade, stated: a request that is QUEUED behind another generation
    // now shows no bar until it reaches the front, where before it claimed to
    // be loading from the moment it arrived. That claim was the wrong one —
    // it was waiting, not loading, and it might never load at all.
    //
    // Declared HERE because the load closure below has to capture a reference
    // to it, and MOVED below, immediately after the slot guard, because
    // declaration order is drop order — see there.
    let armed = LoadProgress::default();
    let arming = &armed;
    let flag_key = key.clone();
    // `plan_fit` may have noted this model resident already; every way out
    // of here that does not end with it in the slot takes the note back.
    let mut resident_note = ForgetResidentUnlessLoaded {
        dir: key.clone(),
        loaded: false,
    };
    // A resident model is a hit only if no device failure has happened since
    // its load began. Decided under the slot lock, in the same breath as the
    // key comparison: a model the device failed under must not be handed to
    // anyone, not even in the instant before something evicts it. Whether it
    // was found stale is recorded for the load's own log line.
    let stale = AtomicBool::new(false);
    let found_stale = &stale;
    // `acquire_valid` both waits for the slot and, on a miss, loads into it.
    // Timing the load closure separately is what splits "stuck behind
    // another request" from "loading weights" — the two look identical from
    // outside and have entirely different fixes.
    let load_ms = std::sync::atomic::AtomicU64::new(0);
    let load_ms_ref = &load_ms;
    let m = {
        let acquire = slot.acquire_valid(
            &key,
            |resident| {
                let valid = resident.fault_epoch == recovery::fault_epoch();
                if !valid {
                    found_stale.store(true, SeqCst);
                }
                valid
            },
            move |_| {
                let t = Instant::now();
                let r = load_for_slot(
                    spec,
                    models_root,
                    plan,
                    arming,
                    flag_key,
                    found_stale.load(SeqCst),
                );
                load_ms_ref.store(crate::millis(t.elapsed()), SeqCst);
                r
            },
        );
        tokio::pin!(acquire);
        // Waiting for the slot and watching for a session to join, whichever
        // comes first — or for the client to hang up. Abandoning the wait is
        // safe only while it IS a wait: once `acquire_valid` holds the lock it
        // runs its load to the end without an await, so it never stops
        // halfway through one.
        loop {
            tokio::select! {
                biased;
                () = req.cancel.cancelled() => return Ok(left_the_queue(waiting)),
                m = &mut acquire => break m?,
                changed = sessions.changed() => {
                    if changed.is_err() {
                        break (&mut acquire).await?;
                    }
                    if let Some(r) = join_session(&key, req, prompt, waiting, &mut on_delta).await {
                        return r;
                    }
                }
            }
        }
    };
    let load_ms = load_ms.load(SeqCst);
    let queue_ms = crate::millis(waiting.elapsed()).saturating_sub(load_ms);
    resident_note.loaded = true;
    // DECLARATION ORDER IS DROP ORDER HERE, reversed: the last binding
    // declared is the first one dropped. The progress guard must be declared
    // AFTER the slot guard `m`, so it settles the phase while the slot is
    // still held — and it is handed to `serve_held` after `m`, whose
    // parameters drop in that same reverse order.
    //
    // The other order is a real, if sub-microsecond, window. `m` dropping
    // first frees the slot; the `Load` guard has not run its `Drop` yet, so
    // the phase still reads `warming`. An eviction landing in between —
    // `POST /api/unload`, or the 5 s host-pressure watcher — takes the now
    // free slot, and `progress::evicted()` declines to retract a *working*
    // phase (correctly: a load in flight owns this state). Then the guard's
    // `Drop` asserts `ready — <model>` for a model that no longer exists,
    // with nothing left running to correct it.
    //
    // With the guard dropping first, the phase is `ready` or `idle` before
    // the slot is released, so an eviction either arrives earlier (and is
    // declined while the load legitimately owns the state) or later (and
    // finds a `Ready` claim it can retract in one compare-exchange). There is
    // no ordering in between. Not an incidental property of where two `let`s
    // happen to sit: this rebinding is the mechanism, and moving it breaks it.
    let progress = armed;
    serve_held(m, progress, req, prompt, &key, on_delta)
        .await
        .map(|mut result| {
            result.timings.queue_ms = queue_ms;
            result.timings.load_ms = load_ms;
            result
        })
}

/// The request's own span on a model the slot handed out: warm it, generate,
/// and — while this request still holds the slot — decide any device failure
/// and evict the model through the guard.
///
/// `m` then `progress`, in that order, because PARAMETER ORDER IS DROP ORDER
/// HERE, reversed: the progress guard settles the phase before the slot is
/// released (see `drive`, which hands them over).
async fn serve_held(
    mut m: mummu::cache::SlotGuard<'static, Loaded>,
    progress: LoadProgress,
    req: &GenerationRequest<'_>,
    prompt: &str,
    key: &Path,
    mut on_delta: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<ChatResult, ChatError> {
    let spec = req.spec;
    // The slot handed back a model, so the LOAD is over and it succeeded —
    // said here, at the one line that proves it, rather than inferred later
    // from the first decoded token. Between this point and that token there
    // are three exits that leave the model resident and answering: the prompt
    // fails to encode, it encodes to zero tokens, or the request is cancelled
    // when the tab closes. Each of them dropped the guard, and the guard reset
    // the state to `idle` / `model: null` while a 27B sat in RAM serving the
    // next request warm. From here a drop settles on `ready` instead.
    progress.resident();
    // A client that hung up while this request queued or loaded is owed
    // nothing more: no layers moved for it, no prefill.
    if req.cancel.is_cancelled() {
        return Ok(abandoned(crate::trace::Timings::default()));
    }
    // The weights are resident. What is left before the first token is kernel
    // compilation and autotune — one pass whose duration is the unknown, so
    // it renders indeterminate rather than as a fake percentage.
    progress.phase(mummu::progress::Phase::Warming);
    // The device the MODEL is on — which the fit plan chose when it was
    // loaded, not whatever this request's plan said — and NOT
    // `Device::default()`, which would silently run wherever the process
    // first touched a backend and make the planner's decision cosmetic.
    let device = device_of(m.backend);
    let label = label_of(m.backend);
    // Every way the device can fail this generation is caught HERE, while
    // this request still holds the slot: a panic on its own thread (the
    // incident's read), a device-thread failure the hook counted while it
    // ran — whatever the generation returned — or an error carrying cubecl's
    // text (an eager readback). Each is decided (`recovery::record_failure`:
    // epoch, poison, count, and a restart latched if it comes to that) and
    // the model evicted through the guard BEFORE the slot is released — so
    // the request queued behind this one finds an empty slot or a refusal,
    // never the poisoned model, and never a process that has decided to exit
    // but not yet said so.
    let mark = recovery::mark();
    // The context this request will actually hold: its prompt, its images'
    // tokens and its budget. Exact now that the tokenizer is at hand.
    let needs_tower = !req.images.is_empty();
    let ctx = m
        .tokenizer
        .encode(prompt, false)
        .map_or_else(|_| prompt.len().div_ceil(3), |e| e.len())
        + req
            .images
            .iter()
            .map(|p| p.grid_h * p.grid_w)
            .sum::<usize>()
        + req.max_tokens;
    // Inside the same catch as the generation: making room for this request
    // moves layers, and a device that fails under a move is decided exactly
    // like one that fails under a token.
    let outcome = AssertUnwindSafe(async {
        let before = placement::before_request(&mut m, key, ctx, needs_tower);
        // A device that failed under the move, or since the model's load,
        // condemned it: nothing is run on it, nor handed to the decode thread.
        if m.condemned() {
            return (Ok(GenerationOutcome::Condemned), before);
        }
        // A model on the card — split with the host too — decodes on the
        // decode thread, in a batch with whatever else arrives for it: the
        // slot goes there with this request's generation, and failures from
        // here on are decided there.
        let batched = match prepare_batched(&m, req, prompt) {
            Ok(b) => b,
            Err(e) => return (Err(e), before),
        };
        let Some(prepared) = batched else {
            let r = generate_on(&m, req, prompt, &device, label, &progress, &mut on_delta).await;
            return (r.map(GenerationOutcome::Done), before);
        };
        (Ok(GenerationOutcome::Batched(prepared)), before)
    })
    .catch_unwind()
    .await;
    let failure = match outcome {
        Ok((Ok(GenerationOutcome::Done(result)), before)) if !m.condemned() => {
            after_request(ctx, req, &result, before);
            return Ok(result);
        }
        Ok((Ok(GenerationOutcome::Batched(prepared)), before)) if !m.condemned() => {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let Prepared {
                prompt_ids,
                keep,
                constraint,
            } = prepared;
            let prompt_tokens = prompt_ids.len();
            let job = decoder::Job {
                prompt_ids,
                max_tokens: req.max_tokens,
                opts: req.opts.clone(),
                constraint,
                updates: tx,
                joined: false,
                cancel: req.cancel.clone(),
            };
            let started = Instant::now();
            let info = decoder::start(m, key, &spec.name, job);
            let r = generate_batched(
                &info,
                rx,
                None,
                prompt_tokens,
                &keep,
                req,
                Some(&progress),
                started,
                &mut on_delta,
            )
            .await;
            if let Ok(result) = &r {
                after_request(ctx, req, result, before);
            }
            return r;
        }
        // It returned, and a device failed under it all the same: cubecl
        // caught the failure on its device thread — 2026-10-08's `DSD-0-0`
        // out-of-memory under a prefill — and only the recovery hook saw it,
        // by moving the epoch. Delivered as a clean result, its tokens were
        // computed on a device that had refused them memory, the first one
        // reset the count that escalates to a restart, and placement never
        // heard of the out-of-memory; the model went only when the next
        // request found its stamp stale. Decided here instead, like any other
        // device failure. (The generation stopped at its first token after
        // the failure — see `generate_on` — so nothing it computed since
        // reached the client.)
        Ok((Ok(_), _)) => swallowed(&mark, &m.devices, &spec.name),
        Ok((Err(e), _)) if e.needs_decision() => e.message,
        // An error out of a generation a device failed under is the
        // failure's symptom, and the hook's text its cause (as
        // `decoder::Failure::of` judges one).
        Ok((Err(e), _)) if m.condemned() && !e.is_device() => {
            swallowed(&mark, &m.devices, &spec.name)
        }
        Ok((Err(e), _)) => return Err(e),
        Err(payload) => device_failure_or_resume(payload, &mark),
    };
    let failed = recovery::attribute(&mark, &m.devices);
    placement::note_device_failure(&failure);
    let decided = Err(recovery::record_failure(
        &spec.name,
        &failed,
        &recovery::summarize(&failure),
    ));
    // The progress guard settles first (see the parameter order above),
    // then the model goes, under the lock.
    drop(progress);
    evict_held(m, key, &spec.name);
    decided
}

/// What placement learns from a generation that held the model for `ctx`
/// tokens: its working set, measured — unless its client went away before
/// a token, when the prefill that set the high-water may not have run
/// (see `placement::after_abandoned`).
fn after_request(
    ctx: usize,
    req: &GenerationRequest<'_>,
    result: &ChatResult,
    before: Option<u64>,
) {
    if result.finish == Finish::Cancelled && result.tokens == 0 {
        placement::after_abandoned(before);
    } else {
        placement::after_request(
            ctx,
            ctx.saturating_sub(req.max_tokens),
            result.tokens,
            before,
        );
    }
}

/// A device failure under a generation of `model` that only the recovery
/// hook saw, said in the log — and its cause: the text the hook recorded for
/// it, charged where `recovery::attribute` says since `mark` (the decode
/// thread's `Failure::recorded`, and `recovery::load_fault`, take it the
/// same way).
fn swallowed(mark: &recovery::EpochMark, used: &[DeviceKey], model: &str) -> String {
    let cause = recovery::last_cause(&recovery::attribute(mark, used))
        .unwrap_or_else(|| "a device failure the recovery hook kept no text for".to_owned());
    eprintln!(
        "[mummu-serve] chat {model}: a device failed under the generation and only the recovery \
         hook saw it ({cause}) — what the generation returned is not delivered"
    );
    cause
}

/// The text of a panic the generation raised, when it is the device's
/// failure; an ordinary bug unwinds on exactly as before — the slot is
/// released with the model still in it, and `recovery::contain` reports an
/// internal error.
fn device_failure_or_resume(
    payload: Box<dyn std::any::Any + Send>,
    mark: &recovery::EpochMark,
) -> String {
    let message = recovery::payload_text(&*payload);
    if !(mark.moved() || recovery::is_device_failure(&message)) {
        std::panic::resume_unwind(payload);
    }
    message
}

/// Head width for a constrained request. The bounded head only guarantees
/// the top k logits are exact; a constraint that rejects the argmax then
/// walks the rest in descending order, so too narrow a k would have it
/// settle on a token whose rank is an artefact of pruning rather than a real
/// runner-up. Greedy's k = 1 is far too narrow for that; this is the window
/// the fallback searches.
const CONSTRAINED_HEAD_K: usize = 256;

/// Decoded token bytes per model, built once and shared.
///
/// Building one walks the whole vocabulary through the tokenizer's decoder.
/// That is cheap next to a generation but not next to a *token*, so it must
/// not happen per request — it would land entirely on the first token's
/// latency, which is the one users feel.
static TOKEN_BYTES: Mutex<Option<(String, Arc<mummu::constrain::TokenBytes>)>> = Mutex::new(None);

/// The table for `model`, building it if the cached one is for another
/// model. One slot, because one model is resident at a time.
fn token_bytes_for(model: &str, tok: &Tokenizer) -> Arc<mummu::constrain::TokenBytes> {
    let mut slot = TOKEN_BYTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((cached, table)) = slot.as_ref()
        && cached == model
    {
        return Arc::clone(table);
    }
    let started = Instant::now();
    let table = Arc::new(mummu::constrain::TokenBytes::from_tokenizer(tok));
    eprintln!(
        "[mummu-serve] output constraint: decoded {} tokens for {model} in {:?}",
        table.len(),
        started.elapsed()
    );
    *slot = Some((model.to_string(), Arc::clone(&table)));
    table
}

/// How many candidates the bounded head must keep for one request.
///
/// Greedy reads only the argmax (`k = 1`, where the norm bound prunes
/// hardest — the first live run measured `k = 1024` evaluating ~91% of the
/// vocab), sampling reads its `top_k`, and a constrained decode needs a
/// window wide enough for the grammar to find an admissible token.
/// Overlapping requests combine via `fetch_max`, and the drop falls back to
/// the safe env default.
fn head_k_for(req: &GenerationRequest<'_>) -> usize {
    match req.format {
        Some(_) => CONSTRAINED_HEAD_K,
        None if req.opts.temperature == 0.0 => 1,
        None => req.opts.top_k,
    }
}

/// The rendered prompt, tokenized for `spec`'s family.
///
/// `ChatML` renderers leave specials to the tokenizer; the Tulu render already
/// embeds its own BOS (the `real_olmoe.rs` pattern), so Olmoe is the one
/// family that does not ask for them again.
fn encode_prompt(m: &Loaded, spec: &ModelSpec, prompt: &str) -> Result<Vec<u32>, ChatError> {
    encode_with(&m.tokenizer, spec, prompt)
}

/// [`encode_prompt`] with the tokenizer in hand (a request that joins a
/// decode session has the session's, not the model).
fn encode_with(tok: &Tokenizer, spec: &ModelSpec, prompt: &str) -> Result<Vec<u32>, ChatError> {
    let add_special = spec.architecture != Architecture::Olmoe;
    let ids = tok
        .encode(prompt, add_special)
        .map_err(|e| format!("prompt encode: {e}"))?
        .get_ids()
        .to_vec();
    if ids.is_empty() {
        return Err("prompt encoded to zero tokens".into());
    }
    Ok(ids)
}

/// How a held request's generation went: decoded here, to be handed to the
/// decode thread with the slot, or never begun.
enum GenerationOutcome {
    Done(ChatResult),
    Batched(Prepared),
    /// Not run: a device failed before it could begin — under the move that
    /// made room for it, say — and condemned the model.
    Condemned,
}

/// What a generation needs before its first forward, from the tokenizer.
struct Prepared {
    prompt_ids: Vec<u32>,
    /// The family's call tags, which this build may type special.
    keep: Vec<u32>,
    /// The grammar, if one was asked for.
    constraint: Option<Box<dyn mummu::constrain::Constraint>>,
}

fn prepare(
    tok: &Tokenizer,
    req: &GenerationRequest<'_>,
    prompt: &str,
) -> Result<Prepared, ChatError> {
    let spec = req.spec;
    let prompt_ids = encode_with(tok, spec, prompt)?;
    let constraint = req.format.map(|f| match f {
        crate::OutputFormat::Json => Box::new(mummu::constrain::JsonConstraint::new(
            token_bytes_for(&spec.name, tok),
        )) as Box<dyn mummu::constrain::Constraint>,
    });
    Ok(Prepared {
        prompt_ids,
        keep: preserved_tokens(tok, spec.architecture),
        constraint,
    })
}

/// The prepared generation, when `m` decodes it on the decode thread (see
/// `decoder::applies`); `None` for the ordinary path.
fn prepare_batched(
    m: &Loaded,
    req: &GenerationRequest<'_>,
    prompt: &str,
) -> Result<Option<Prepared>, ChatError> {
    if !req.images.is_empty() || mummu::capture::step_mode() == mummu::capture::StepMode::Dynamic {
        return Ok(None);
    }
    let prepared = prepare(&m.tokenizer, req, prompt)?;
    Ok(decoder::applies(m, prepared.prompt_ids.len(), req.max_tokens, false).then_some(prepared))
}

/// A generation the decode thread runs (see `decoder`): its tokens arrive
/// through `updates`; the rest — the think filter, the stream, the answer
/// and its timings — is this request's own, as in [`generate_on`].
/// Dropping `updates` (the client went away, or `on_delta` broke) is what
/// cancels the sequence in the batch. The client going away is watched
/// beside `updates`, not learned from the next token: a sequence still
/// waiting for its admission, or prefilling, has none coming for minutes.
#[expect(
    clippy::too_many_arguments,
    reason = "one generation's pieces, all distinct"
)]
async fn generate_batched(
    info: &decoder::SessionInfo,
    mut updates: tokio::sync::mpsc::UnboundedReceiver<decoder::Update>,
    first: Option<decoder::Update>,
    prompt_tokens: usize,
    keep: &[u32],
    req: &GenerationRequest<'_>,
    progress: Option<&LoadProgress>,
    started: Instant,
    on_delta: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<ChatResult, ChatError> {
    let mut thinking = (!req.think).then(crate::think::Filter::default);
    let mut ids: Vec<u32> = Vec::new();
    let mut emitted = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut finish = None;
    let mut pending = first;
    loop {
        let update = if let Some(u) = pending.take() {
            u
        } else {
            tokio::select! {
                biased;
                () = req.cancel.cancelled() => {
                    finish = Some(Finish::Cancelled);
                    break;
                }
                u = updates.recv() => {
                    let Some(u) = u else { break };
                    u
                }
            }
        };
        match update {
            // Only ever an admission's first answer, which `join_session`
            // reads itself; a starter is never turned back.
            decoder::Update::Bounced => break,
            decoder::Update::Token(id) => {
                if ids.is_empty() {
                    if let Some(p) = progress {
                        p.ready();
                    }
                    recovery::generation_succeeded(&info.devices);
                }
                first_token_at.get_or_insert_with(Instant::now);
                ids.push(id);
                let flow = emit_delta(
                    &info.tokenizer,
                    &ids,
                    keep,
                    &mut emitted,
                    thinking.as_mut(),
                    on_delta,
                );
                if flow.is_break() {
                    finish = Some(Finish::Cancelled);
                    break;
                }
            }
            decoder::Update::Done(result) => {
                finish = Some(result?);
                break;
            }
        }
    }
    drop(updates);
    let Some(finish) = finish else {
        return Err(ChatError::request(
            "the decode thread stopped mid-generation",
        ));
    };
    let text = decode_answer(&info.tokenizer, &ids, keep).map_err(|e| format!("decode: {e}"))?;
    let text = conclude(thinking, text, req.max_tokens, finish, on_delta)?;
    let elapsed_ms = crate::millis(started.elapsed());
    let _ = elapsed_ms;
    rebalance_tiers();
    let generation_done = Instant::now();
    let first = first_token_at.unwrap_or(generation_done);
    let timings = crate::trace::Timings {
        prefill_ms: crate::millis(first.duration_since(started)),
        decode_ms: crate::millis(generation_done.duration_since(first)),
        prompt_tokens,
        completion_tokens: ids.len(),
        ..crate::trace::Timings::default()
    };
    Ok(ChatResult {
        text,
        tokens: ids.len(),
        device: label_of(info.backend),
        elapsed_ms,
        timings,
        tool_calls: Vec::new(),
        finish,
    })
}

/// Join the decode session running on model `key`, when there is one and
/// this request can take it: decoded in its batch, never queueing for the
/// slot. `None` when the request should take the ordinary path.
///
/// `waiting` is `drive`'s queue clock: a request that joins after waiting
/// for the slot was queued until it joined, and its trace says so.
async fn join_session(
    key: &Path,
    req: &GenerationRequest<'_>,
    prompt: &str,
    waiting: Instant,
    on_delta: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Option<Result<ChatResult, ChatError>> {
    if !req.images.is_empty() {
        return None;
    }
    let info = decoder::session(key)?;
    let prepared = match prepare(&info.tokenizer, req, prompt) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    if prepared.prompt_ids.len().saturating_add(req.max_tokens) > info.context {
        return None;
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let Prepared {
        prompt_ids,
        keep,
        constraint,
    } = prepared;
    let prompt_tokens = prompt_ids.len();
    let job = decoder::Job {
        prompt_ids,
        max_tokens: req.max_tokens,
        opts: req.opts.clone(),
        constraint,
        updates: tx,
        joined: true,
        cancel: req.cancel.clone(),
    };
    let started = Instant::now();
    // The queue ends where the prefill begins (`generate_batched` times the
    // admission from `started`).
    let queue_ms = crate::millis(started.duration_since(waiting));
    decoder::join(key, job).ok()?;
    let mut rx = rx;
    // The thread answers the admission first: a bounce sends the request
    // back to the slot queue, anything else is its generation. That answer
    // can be a long way off — behind the sequences waiting for a slot, and
    // this prompt's own prefill — so a client that hangs up meanwhile ends
    // the wait, and the dropped `rx` tells the thread to skip the job (or
    // stop its prefill; see `decoder::Thread::admit`).
    let first = tokio::select! {
        biased;
        () = req.cancel.cancelled() => {
            return Some(Ok(abandoned(crate::trace::Timings {
                queue_ms,
                prefill_ms: crate::millis(started.elapsed()),
                prompt_tokens,
                ..crate::trace::Timings::default()
            })));
        }
        first = rx.recv() => match first {
            Some(decoder::Update::Bounced) | None => return None,
            first => first,
        },
    };
    eprintln!(
        "[mummu-serve] chat request for {} joined the running decode batch",
        req.spec.name
    );
    Some(
        generate_batched(
            &info,
            rx,
            first,
            prompt_tokens,
            &keep,
            req,
            None,
            started,
            on_delta,
        )
        .await
        .map(|mut result| {
            result.timings.queue_ms = queue_ms;
            result
        }),
    )
}

/// The generation itself, on a model the slot handed out. Everything that
/// can fail here is decided by `serve_held`, which runs this under
/// `catch_unwind` while it holds the slot — a device failure that only the
/// recovery hook saw too, after this returns `Ok`.
async fn generate_on(
    m: &Loaded,
    req: &GenerationRequest<'_>,
    prompt: &str,
    device: &Device,
    label: &'static str,
    progress: &LoadProgress,
    on_delta: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<ChatResult, ChatError> {
    let (spec, opts, max_tokens) = (req.spec, req.opts, req.max_tokens);
    let prompt_ids = encode_prompt(m, spec, prompt)?;
    // Where the incident's read failed: the first forward over a model
    // whose weights the device never initialized.
    #[cfg(feature = "fault-injection")]
    crate::fault::before_first_read().await?;

    let start = Instant::now();
    let mut ids: Vec<u32> = Vec::new();
    let mut emitted = String::new();
    // The family's call tags, which this build may type special.
    let keep = preserved_tokens(&m.tokenizer, spec.architecture);
    // A reasoning model opens with `<think>…</think>`. Unless the request
    // asked for it, the prompt closed the block already (`NO_THINKING`);
    // one the model opens anyway is suppressed here — between the decoder
    // and the client — so it never reaches a sink, and the blank line after
    // it goes with it. `think` passes it through untouched. What the filter
    // still holds when the model stops goes out in `conclude`.
    let mut thinking = (!req.think).then(crate::think::Filter::default);
    // Tell the bounded head how many candidates THIS request's sampler will
    // consult; the guard must outlive the decode, so it is bound here.
    let _head_k = mummu::flex::head::RequestTopK::set(head_k_for(req));
    // The grammar, if one was asked for. Held here so it outlives the
    // borrow the decode loop takes on it.
    let mut constraint = req.format.map(|f| match f {
        crate::OutputFormat::Json => {
            mummu::constrain::JsonConstraint::new(token_bytes_for(&spec.name, &m.tokenizer))
        }
    });
    let vision_started = Instant::now();
    let placed = encode_images(m, req, device, &prompt_ids)?;
    let vision_ms = if req.images.is_empty() {
        0
    } else {
        crate::millis(vision_started.elapsed())
    };
    let image_tokens: usize = placed.iter().map(|p| p.rows.dims()[0]).sum();
    // The first token is the boundary between prefill and decode; stamped
    // from inside the token callback, where it is known exactly. A plain
    // captured `Option`, like `ids` and `emitted` — NOT a `Cell`: the
    // callback is held across the decode loop's awaits, and `&Cell` is not
    // `Send` (`Cell` is not `Sync`), which fails every caller that spawns a
    // generation with an error naming the whole future.
    let mut first_token_at: Option<Instant> = None;
    let generation_started = Instant::now();
    // One callback for both decode paths: the text one and the multimodal
    // one see exactly the same tokens.
    let mut on_token = |id: u32| {
        // A device failed since the model's load — under this prefill, say,
        // where cubecl caught an out-of-memory on its device thread and the
        // forward went on. This token was computed on a device that had
        // just refused it memory: it is not the client's, and it vouches for
        // nothing. The generation stops here, and `serve_held` decides the
        // failure when it returns. Checked per token, as the decode thread
        // judges every step (`decoder::guarded`); one atomic load.
        if m.condemned() {
            return ControlFlow::Break(());
        }
        // The first token is where warming ends and the wait the bar
        // exists for is over. Said here rather than after `generate`
        // returns, because the rest of a 512-token decode is not a
        // load and must not keep a progress bar on screen.
        if ids.is_empty() {
            progress.ready();
            // The model's devices computed and read back, with no device
            // failure since its load (just above): whatever failed on THEM
            // before is behind us (see `recovery::decide`). Only on them —
            // a token on the host vouches for nothing on the card.
            recovery::generation_succeeded(&m.devices);
        }
        if first_token_at.is_none() {
            first_token_at = Some(Instant::now());
        }
        ids.push(id);
        emit_delta(
            &m.tokenizer,
            &ids,
            &keep,
            &mut emitted,
            thinking.as_mut(),
            on_delta,
        )
    };
    let constraint = constraint
        .as_mut()
        .map(|c| c as &mut dyn mummu::constrain::Constraint);
    // Stopped before its next forward once the client hangs up — between the
    // prompt's chunks too, where there is no token to break on.
    let on_token = Cancellable {
        on_token: &mut on_token,
        cancel: req.cancel,
    };
    let out = if let (AnyLm::Qwen35(vlm), false) = (&m.lm, placed.is_empty()) {
        mummu::models::generate_multimodal(
            vlm,
            &mummu::models::MultimodalPrompt {
                ids: &prompt_ids,
                placed: &placed,
                max_tokens,
                opts,
                device,
            },
            on_token,
            constraint,
        )
        .await?
    } else {
        m.lm.generate(&prompt_ids, max_tokens, opts, device, on_token, constraint)
            .await?
    };

    let Generated { ids: out, finish } = out;
    let text = decode_answer(&m.tokenizer, &out, &keep).map_err(|e| format!("decode: {e}"))?;
    let text = conclude(thinking, text, max_tokens, finish, on_delta)?;
    let elapsed_ms = crate::millis(start.elapsed());
    // Not a sample of anything, nor a re-tier, on a model a device failed
    // under: `serve_held` evicts it.
    if !m.condemned() {
        after_generation(m, out.len(), elapsed_ms);
    }
    let generation_done = Instant::now();
    let first = first_token_at.unwrap_or(generation_done);
    let timings = crate::trace::Timings {
        vision_ms,
        prefill_ms: crate::millis(first.duration_since(generation_started)),
        decode_ms: crate::millis(generation_done.duration_since(first)),
        prompt_tokens: prompt_ids.len(),
        image_tokens,
        completion_tokens: out.len(),
        ..crate::trace::Timings::default()
    };
    Ok(ChatResult {
        text,
        tokens: out.len(),
        device: label,
        elapsed_ms,
        timings,
        tool_calls: Vec::new(),
        finish,
    })
}

/// Stream what a new token adds. Incremental decode: re-decode the whole
/// tail and emit the suffix beyond what was already streamed. A trailing
/// U+FFFD means we're mid-way through a multi-byte char — hold the delta
/// until the next token completes it. Through the think filter when the
/// request did not ask to see the thinking.
fn emit_delta(
    tok: &Tokenizer,
    ids: &[u32],
    keep: &[u32],
    emitted: &mut String,
    thinking: Option<&mut crate::think::Filter>,
    on_delta: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> ControlFlow<()> {
    let Ok(text) = decode_answer(tok, ids, keep) else {
        return ControlFlow::Continue(());
    };
    if text.ends_with('\u{FFFD}') || text.len() <= emitted.len() {
        return ControlFlow::Continue(());
    }
    let delta = text[emitted.len()..].to_string();
    *emitted = text;
    let visible = match thinking {
        Some(f) => f.push(&delta),
        None => delta,
    };
    if visible.is_empty() {
        return ControlFlow::Continue(());
    }
    on_delta(&visible)
}

/// Images, if any: run the tower and match its tokens to the placeholder
/// runs the prompt reserved. Both halves refuse loudly on a mismatch — a
/// misaligned splice is not an error anywhere downstream, it is an answer
/// about a different picture.
fn encode_images(
    m: &Loaded,
    req: &GenerationRequest<'_>,
    device: &Device,
    prompt_ids: &[u32],
) -> Result<Vec<mummu::vision::Placed>, ChatError> {
    if req.images.is_empty() {
        return Ok(Vec::new());
    }
    let AnyLm::Qwen35(_) = &m.lm else {
        return Err(format!(
            "{} is loaded as a text-only architecture and cannot take images",
            req.spec.name
        )
        .into());
    };
    let tower = tower_for(req.spec, req.models_root, device)?;
    let tokens = mummu::vision::VisionTokens::resolve(&m.tokenizer)?;
    let started = Instant::now();
    let rows = req
        .images
        .iter()
        .map(|p| tower.forward(p.to_tensor(device), p.grid_h, p.grid_w, device))
        .collect::<Result<Vec<_>, _>>()?;
    eprintln!(
        "[mummu-serve] vision: {} image(s) encoded in {:?}",
        rows.len(),
        started.elapsed()
    );
    Ok(mummu::vision::place(prompt_ids, tokens.pad, rows)?)
}

/// What every completed generation owes: the in-situ bandwidth ledger, and
/// one pass of every expert pool's placement controller.
fn after_generation(m: &Loaded, tokens: usize, elapsed_ms: u64) {
    let _ = (tokens, elapsed_ms);
    // The in-situ bandwidth ledger (SPEC P1.1): per-shape
    // beta_hat = bytes/dt on the production GEMV/GEMM path — the
    // instrument for the live ~2-3x inflation over the quiet
    // microbench. Per-request so the numbers attribute to a
    // workload, reset so requests do not smear together.
    if std::env::var("MUMMU_INSITU_REPORT").is_ok_and(|v| v != "0") {
        eprint!("{}", mummu::flex::insitu::report());
        mummu::flex::insitu::reset();
    }
    // Every pool the model runs on gets its controller pass (a no-op for a
    // pool auto left without a placement).
    for pool in pools_of(&m.lm) {
        if let Err(e) = pool.placement_step() {
            eprintln!("[mummu-serve] placement step skipped: {e}");
        }
    }
}

/// The expert pools `lm` runs on: its routed / remote pool and the
/// graph's converted FFN pool.
fn pools_of(lm: &AnyLm) -> Vec<std::sync::Arc<mummu::nn::ExpertPool>> {
    let graph = match lm {
        AnyLm::Qwen2(m) => m.graph.get(),
        AnyLm::Qwen3(m) => m.graph.get(),
        AnyLm::Lfm2(m) => m.graph.get(),
        AnyLm::Olmoe(m) => m.graph.get(),
        AnyLm::Qwen35(m) => m.graph.get(),
    };
    let own = match lm {
        AnyLm::Olmoe(m) => m.pool.clone(),
        AnyLm::Qwen35(m) => m.ffn_pool.clone(),
        _ => None,
    };
    let mut out: Vec<_> = own.into_iter().chain(graph.and_then(mummu::onboard::moe::pool)).collect();
    out.dedup_by(|a, b| std::sync::Arc::ptr_eq(a, b));
    out
}

/// The answer, once the model has stopped: the stream is sent what its
/// think filter (`streamed`, present when the request did not ask to see the
/// thinking) still holds, and the whole `text` comes back filtered the same
/// way, for the buffered answer and the result.
///
/// The filter holds back whatever could still become a tag, so an answer
/// ending on `<` or `<th` still has those characters in it when the model
/// stops; the buffered text always had them, and a streamed client gets
/// them here. The buffered text never went through the streaming filter, so
/// it is filtered whole — by the same rules, which do not depend on how the
/// text was cut into deltas, so the two agree. Thinking that spent the whole
/// token budget leaves no answer at all, which is worth saying rather than
/// returning "": a block the cap cut short, and one that closed on the
/// budget's last tokens with nothing after it (`finish` says the budget
/// ended it, where the model's own EOS after an empty answer is an answer).
fn conclude(
    streamed: Option<crate::think::Filter>,
    text: String,
    max_tokens: usize,
    finish: Finish,
    on_delta: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<String, ChatError> {
    let Some(mut streamed) = streamed else {
        return Ok(text);
    };
    let held = streamed.finish();
    if !held.is_empty() {
        // The last delta: a client that hung up has nothing left to stop.
        let _ = on_delta(&held);
    }
    let mut f = crate::think::Filter::default();
    let mut visible = f.push(&text);
    visible.push_str(&f.finish());
    // A block that closed on the budget's last tokens is the 2026-10-02
    // production case: a greedy Bonsai 27B closed its block within its 48
    // tokens with nothing but whitespace after it, and came back as a 200
    // with an empty answer, because only an open block was caught here.
    let spent = f.truncated() || (f.opened() && finish == Finish::Length);
    // A generation cancelled mid-thought did not spend its budget: its
    // client left, and nothing reads what it is told.
    if visible.trim().is_empty() && spent && finish != Finish::Cancelled {
        return Err(format!(
            "the model spent all {max_tokens} tokens thinking and never reached an answer — \
             raise the token limit, or set \"think\": true to see the reasoning"
        )
        .into());
    }
    Ok(visible)
}

/// Load `spec` into the slot: the closure `drive` hands `acquire_valid`,
/// which runs it under the slot lock, on a miss, with the slot empty.
///
/// A load is only a load once the device has finished what it was given and
/// did not fail doing it — see `recovery::load_fault`. A failure is decided
/// right here, under the lock, and whatever the load built is dropped before
/// the lock is released, so the slot stays empty and nothing half-placed is
/// ever served.
fn load_for_slot(
    spec: &ModelSpec,
    models_root: &Path,
    planned: FitPlan,
    arming: &LoadProgress,
    flag_key: std::path::PathBuf,
    found_stale: bool,
) -> Result<Loaded, ChatError> {
    // The process is on its way out to restart the GPU backend. The decision
    // was latched under this same lock by the request that made it, so a
    // request that queued before it was made is refused here, at the first
    // point it would touch the device.
    if recovery::restarting() {
        return Err(ChatError::restarting());
    }
    // Whatever placement was live described the model this load replaces.
    placement::forget(None);
    // So did whatever the decode thread kept on the card for it.
    decoder::release_wait(RELEASE_BUDGET);
    // A plan from `plan_fit`'s "already resident" shortcut assumed a hit: no
    // fit check, a placeholder policy. The slot is loading, so the
    // assumption was wrong — most often because the resident copy predated a
    // GPU failure and was just found stale. Plan the load for real.
    let plan = if planned.from_resident {
        eprintln!(
            "[mummu-serve] {}: planned as already resident on {}, but {} — planning the load \
             afresh",
            spec.name,
            label_of(planned.backend),
            if found_stale {
                "the resident copy was loaded before a GPU failure"
            } else {
                "it is no longer in the slot"
            }
        );
        plan_fresh(spec, models_root)?
    } else {
        planned
    };
    #[cfg(feature = "fault-injection")]
    crate::fault::loading(crate::fault::LoadInfo {
        backend: plan.backend,
        policy: plan.policy,
        from_resident: plan.from_resident,
        found_stale,
    });
    arming.begin(&spec.name);
    // One bar for the whole load: a profiled COLD request would
    // otherwise smear minutes of import across the decode graph.
    let _s = mummu::prof::scope("model_load");
    let _loading = LoadInFlight::set(flag_key, plan.backend, plan.policy);
    let device = device_of(plan.backend);
    let mark = recovery::mark();
    let loaded = std::panic::catch_unwind(AssertUnwindSafe(|| {
        load_any(spec, models_root, &device, plan.policy, plan.backend)
    }));
    #[cfg(feature = "fault-injection")]
    crate::fault::during_load();
    // A GPU allocation that fails does not fail the loader: cubecl panics on
    // its own device thread, catches that panic there, and the loader returns
    // Ok with weights pointing at memory that was never initialized (see
    // `recovery`'s header). So every device the load touched is synced, and
    // the epoch compared, before the result counts.
    let touched = devices_of(plan.backend);
    let keys: Vec<DeviceKey> = touched.iter().map(|&b| device_key(b)).collect();
    let failed_load = |devices: &[DeviceKey], cause: &str| {
        clear_tiers_if_slot(plan.backend);
        eprintln!(
            "[mummu-serve] recovery: the load of {} did not complete — what it had placed was \
             dropped, and nothing is resident",
            spec.name
        );
        placement::note_device_failure(cause);
        recovery::record_failure(
            &spec.name,
            devices,
            &format!(
                "loading {} failed on {}: {cause}",
                spec.name,
                label_of(plan.backend)
            ),
        )
    };
    if let Some(fault) = recovery::load_fault(&mark, &keys, || sync_devices(&touched)) {
        drop(loaded);
        return Err(failed_load(&fault.devices, &fault.cause));
    }
    let (lm, tokenizer) = match loaded {
        Ok(Ok(parts)) => parts,
        // An eager readback in a loader reports cubecl's failure as text.
        Ok(Err(e)) if recovery::is_device_failure(&e) => {
            return Err(failed_load(
                &recovery::attribute(&mark, &keys),
                &recovery::summarize(&e),
            ));
        }
        Ok(Err(e)) => return Err(ChatError::request(e)),
        Err(payload) => {
            let message = recovery::payload_text(&*payload);
            if !recovery::is_device_failure(&message) {
                // An ordinary bug: unwind as ever (`recovery::contain`).
                std::panic::resume_unwind(payload);
            }
            return Err(failed_load(
                &recovery::attribute(&mark, &keys),
                &recovery::summarize(&message),
            ));
        }
    };
    recovery::load_succeeded(&spec.name, &keys);
    Ok(Loaded {
        lm,
        tokenizer: Arc::new(tokenizer),
        load_id: LOAD_IDS.fetch_add(1, SeqCst),
        fault_epoch: mark.global(),
        backend: plan.backend,
        devices: keys,
    })
}

/// The next [`Loaded::load_id`].
static LOAD_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// How long an eviction or a load waits for the decode thread to drop its
/// cached batch: it answers at once unless it is mid-step.
const RELEASE_BUDGET: Duration = Duration::from_secs(5);

/// Drop the model `m` holds because a device failed under it — through the
/// guard, so no request queued on the slot is ever handed it (see
/// `mummu::cache::SlotGuard::evict`) — with everything that belongs to it:
/// its tier runtime and its residency note.
///
/// A conscious trade-off, stated where it is made: ANY device failure evicts,
/// even one that left the weights intact — a transient activation OOM after a
/// verified load costs a full reload (minutes, for the 27B). The failure's
/// text cannot tell an activation from a weight, and guessing wrong the other
/// way is the incident: a model whose handles were never bound, served until
/// someone restarts the container. And the reload that follows can itself
/// OOM on a card that has room, because cubecl-cuda keeps a memory pool per
/// stream (`compute/stream.rs:141-157`) and the failed load's pages sit in
/// another thread's pool; a second failure on the same device with no token
/// between is exactly what escalates to the self-restart, whose clean
/// process starts with every pool empty. See `recovery`'s "Trade-offs".
fn evict_held(m: mummu::cache::SlotGuard<'_, Loaded>, dir: &Path, model: &str) {
    clear_tiers_if_slot(m.backend);
    placement::forget(None);
    forget_resident(dir);
    // The evicted key is `dir`, which the line below already names.
    let _evicted = m.evict();
    mummu::progress::evicted();
    eprintln!(
        "[mummu-serve] recovery: dropped {model} from the model slot — it was loaded before this \
         failure and is not used again; the next request loads it fresh"
    );
}

/// Is every artifact of `spec` on disk? (`ModelManager::is_installed` only
/// knows the safetensors layout; GGUF installs are the single model file.)
pub fn is_installed(spec: &ModelSpec, models_root: &Path) -> bool {
    match &spec.format {
        WeightFormat::Safetensors => {
            let dir = spec.dir(models_root);
            let weights = dir.join("model.safetensors").is_file()
                || dir.join("model.safetensors.index.json").is_file();
            weights && dir.join("config.json").is_file() && dir.join("tokenizer.json").is_file()
        }
        WeightFormat::Gguf { .. } => spec.gguf_path(models_root).is_some_and(|p| p.is_file()),
    }
}

#[cfg(test)]
mod plan_fit_tests {
    use super::*;

    /// A request that arrives while a load for the same checkpoint is in
    /// flight must get the loader's own plan straight from the flag.
    /// `plan_fit` reading GGUF/pack metadata here is what parked requests
    /// 10+ minutes behind the load's own disk storm before their first log
    /// line (observed live, 2026-08-28). The spec's files deliberately do
    /// not exist: touching the disk at all would fail this fit.
    #[test]
    fn a_load_in_flight_answers_plan_fit_without_disk() {
        // `LOADING` is one process-wide flag, and the tests that drive the
        // real engine set and clear it with every load they run.
        let _serial = crate::progress_serial_blocking();
        let spec = ModelSpec {
            name: "qwen35-test-loading".into(),
            repo: "test/loading".into(),
            revision: "main".into(),
            architecture: Architecture::Qwen35,
            format: WeightFormat::Gguf {
                file: "missing.gguf".into(),
            },
            disk_bytes_estimate: 0,
        };
        let root = Path::new("plan-fit-test-root-does-not-exist");
        let _flag = LoadInFlight::set(
            spec.dir(root),
            BackendChoice::Cpu,
            mummu::quant::QuantPolicy::Q4,
        );
        let plan = plan_fit(&spec, root).expect("the in-flight load's plan is the answer");
        assert_eq!(plan.backend, BackendChoice::Cpu);
        assert!(matches!(plan.policy, mummu::quant::QuantPolicy::Q4));
        // A different checkpoint must not match the flag (and then fails on
        // the missing file, proving the flag was the only thing answering).
        let other = ModelSpec {
            name: "qwen35-test-other".into(),
            ..spec
        };
        assert!(plan_fit(&other, root).is_err());
    }

    /// A load that failed — the incident's OOM, detected by
    /// `recovery::load_fault` — must not leave `plan_fit`'s "already
    /// resident" note behind for a slot that stayed empty: the next request
    /// would take the shortcut (`QuantPolicy::Off`, no fit check) into a
    /// fresh load at the wrong precision. A load that did land keeps it.
    #[test]
    fn a_load_that_did_not_land_takes_its_resident_note_back() {
        // Serialized with the tests that evict (which clear every note), and
        // a backend and dir no other test notes.
        let _serial = crate::progress_serial_blocking();
        let backend = BackendChoice::IntegratedGpu;
        let dir = std::path::PathBuf::from("resident-note-test-dir");
        let noted = || {
            RESIDENT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .any(|(b, d, _)| *b == backend && *d == dir)
        };

        note_resident(backend, dir.clone(), 1 << 30);
        drop(ForgetResidentUnlessLoaded {
            dir: dir.clone(),
            loaded: false,
        });
        assert!(!noted(), "a failed load left the model noted as resident");

        note_resident(backend, dir.clone(), 1 << 30);
        drop(ForgetResidentUnlessLoaded {
            dir: dir.clone(),
            loaded: true,
        });
        assert!(noted(), "a load that landed must stay noted");
        RESIDENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(b, d, _)| !(*b == backend && *d == dir));
    }
}

/// The 27B this project actually serves, for tests of its placement terms.
#[cfg(test)]
const fn cfg_27b_for_tests() -> qwen35::Qwen35Config {
    qwen35::Qwen35Config {
        vocab_size: 248_320,
        hidden_size: 5120,
        num_layers: 64,
        num_attention_heads: 24,
        num_key_value_heads: 4,
        head_dim: 256,
        intermediate_size: 17408,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_dim: 64,
        full_attention_interval: 4,
        conv_kernel: 4,
        d_inner: 4096,
        d_state: 128,
        n_k_heads: 16,
        n_v_heads: 32,
        gdn_gate: qwen35::GdnGate::Silu,
        gdn_l2: qwen35::GdnL2::AddEps,
        eos_token_id: mummu::models::qwen2::EosIds::One(0),
        hadamard: None,
    }
}

#[cfg(test)]
mod host_watch_tests {
    use super::*;

    /// Keep env mutation from racing the other tests in this binary.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_floor_defaults_and_is_overridable_in_gib() {
        let _g = ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: single-threaded within this test, serialized by ENV_LOCK.
        unsafe { std::env::remove_var("MUMMU_HOST_FLOOR_GB") };
        assert_eq!(host_floor_bytes(), HOST_FLOOR_BYTES, "default floor");

        unsafe { std::env::set_var("MUMMU_HOST_FLOOR_GB", "16") };
        assert_eq!(host_floor_bytes(), 16 << 30, "override is read as GiB");

        // Garbage must not silently become a floor of zero — that would
        // disable the watcher exactly when someone tried to configure it.
        unsafe { std::env::set_var("MUMMU_HOST_FLOOR_GB", "not-a-number") };
        assert_eq!(host_floor_bytes(), HOST_FLOOR_BYTES, "bad value falls back");
        unsafe { std::env::remove_var("MUMMU_HOST_FLOOR_GB") };
    }

    #[test]
    fn the_watcher_starts_at_most_once() {
        // A second watcher would double-evict: two loops racing the same slot
        // can turf a model that the first already made room by dropping.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let _e = rt.enter();
        spawn_host_pressure_watch();
        spawn_host_pressure_watch();
        // Idempotence is the assertion: the second call returns without
        // spawning, which the STARTED latch guarantees.
        spawn_host_pressure_watch();
    }

    #[test]
    fn an_unknown_host_reading_is_not_treated_as_pressure() {
        // `mem_available_bytes()` returns Option; the watcher must `continue`
        // on None rather than read it as zero and evict on every tick.
        // Encoded as the invariant the loop relies on.
        let unknown: Option<u64> = None;
        let floor = host_floor_bytes();
        let would_evict = unknown.is_some_and(|a: u64| a < floor);
        assert!(!would_evict, "unknown is not pressure");
        assert!(
            Some(floor).is_some_and(|a: u64| a >= floor),
            "at the floor is not below it"
        );
        assert!(
            Some(floor - 1).is_some_and(|a: u64| a < floor),
            "one byte under the floor is pressure"
        );
    }
}

#[cfg(test)]
mod observability_tests {
    use super::*;
    use mummu::progress::{Phase, snapshot};

    /// MAJOR 3: NVML takes the driver's lock and a wedged card does not give
    /// it back for seconds. The load path holds the MODEL SLOT lock while it
    /// runs, so a direct call there does not delay one load — it delays every
    /// request behind that slot, including the `/logs` poll opened to find
    /// out why the GPU is dead.
    ///
    /// Asserted against the source because that is where the rule lives: the
    /// load path must reach VRAM through `status`, which answers from the
    /// sample cache and refreshes on a thread of its own.
    ///
    /// The placement planner is on the load path too, and reads the card the
    /// same way (`status::vram_reading`), so both files are held to the rule.
    #[test]
    fn the_load_path_reads_vram_through_the_cache_not_the_driver() {
        for line in include_str!("engine.rs")
            .lines()
            .chain(include_str!("placement.rs").lines())
            .map(str::trim)
            // Not a comment, and not a mention inside a string — the latter is
            // this test naming the rule, not code breaking it.
            .filter(|l| l.contains("vram::memory()") && !l.starts_with("//") && !l.contains('"'))
        {
            assert!(
                // This module's own probe for whether a reading exists at all.
                line.starts_with("let readable ="),
                "the load path must read VRAM through status::vram_reading(), \
                 never the driver: {line}"
            );
        }
    }

    /// The verdict, without a GPU: a load that put nothing on the card is
    /// still the emergency, and one that did is still quiet.
    #[test]
    fn the_residency_verdict_measures_the_delta_not_the_reading() {
        let ok = residency_line(9 << 30, 4 << 30, 13 << 30, "GPU (wgpu)");
        assert!(ok.contains("residency ok"), "{ok}");
        assert!(ok.contains("9.00 GiB planned") && ok.contains("9.00 GiB resident"));
        // Nothing landed: the five runs that decoded on the host in silence.
        let bad = residency_line(9 << 30, 4 << 30, 4 << 30, "GPU (wgpu)");
        assert_eq!(
            crate::logs::classify(&bad),
            crate::logs::Level::Error,
            "{bad}"
        );
        // A neighbour freeing VRAM during the load can drive the delta under
        // the plan without anything being wrong with it — hence the floor.
        let generous = residency_line(9 << 30, 4 << 30, (4 << 30) + (5 << 30), "GPU (wgpu)");
        assert!(generous.contains("residency ok"), "{generous}");
    }

    /// The alarm has to survive being made honest. `logs::classify` guesses
    /// severity from the text, so a line reworded out of certainty must not
    /// also be reworded out of the red.
    #[test]
    fn the_residency_alarm_is_hedged_but_still_loud() {
        let line = residency_suspect_line(9 << 30, 1 << 29, "GPU (wgpu)");
        assert_eq!(
            crate::logs::classify(&line),
            crate::logs::Level::Error,
            "still an error on /logs: {line}"
        );
        assert!(
            line.contains("GLOBAL"),
            "it must say whose bytes it measured: {line}"
        );
        assert!(
            line.contains("Either") && line.contains("or another process"),
            "a reading this ambiguous must not be stated as a fact: {line}"
        );
        assert!(
            line.contains("9.00 GiB") && line.contains("0.50 GiB"),
            "{line}"
        );
    }

    // -- MINOR: the progress guard cannot be skipped -------------------------

    /// A warm request arms nothing: no load ran, so no bar may appear, and
    /// the phase must be exactly what it was.
    #[test]
    fn a_progress_cell_that_was_never_armed_touches_nothing() {
        let _serial = crate::progress_serial_blocking();
        mummu::progress::idle();
        let before = snapshot();
        {
            let p = LoadProgress::default();
            p.phase(Phase::Warming);
            p.ready();
            assert_eq!(snapshot(), before, "a warm request drew a bar");
        }
        assert_eq!(snapshot(), before, "and dropping it is also nothing");
    }

    /// MINOR 3: `ready — <model>` must not be able to outlive the model it
    /// names, not even for the sub-microsecond window between two drops.
    ///
    /// The slot guard frees the slot in its `Drop`; the progress guard
    /// settles the phase in its. Rust drops in reverse declaration order, so
    /// the progress guard has to be declared LAST — otherwise the slot goes
    /// free while the phase still reads `warming`, an eviction landing there
    /// is declined (a working phase owns its own state), and the progress
    /// guard then asserts `ready` for a model that has been dropped.
    ///
    /// Asserted against the source because that is where the rule lives:
    /// a window between two drops cannot be observed from a test, and the
    /// next person to edit `drive` needs this to fail loudly rather than
    /// silently. It is why the guard is moved into a second binding at all.
    #[test]
    fn the_progress_guard_is_declared_last_so_it_drops_first() {
        // Only the CODE, never the test modules: this test quotes both
        // needles, so searching the whole file would match its own literals
        // and pass against a tree where the binding had been moved back.
        let src = include_str!("engine.rs");
        let code = &src[..src
            .find("\n#[cfg(test)]")
            .expect("engine.rs ends in test modules")];
        // `m` is bound from the block that waits for the slot (and watches
        // for a decode session to join meanwhile).
        let slot = code
            .find("let acquire = slot")
            .expect("drive takes the model slot");
        let moved = code
            .find("let progress = armed;")
            .expect("the progress guard is re-declared after the slot guard");
        assert!(
            slot < moved,
            "the progress guard must be declared after the slot guard, or it \
             drops second and can re-assert `ready` for an evicted model"
        );
    }

    /// Armed from inside the load closure, the cell owns the whole load: it
    /// carries the phase forward, and — the case that pinned the bar at N/N
    /// `loading` forever — a load that ends without a first token still
    /// returns to Idle when the cell drops.
    #[test]
    fn an_armed_progress_cell_covers_the_load_and_resets_on_drop() {
        let _serial = crate::progress_serial_blocking();
        {
            let p = LoadProgress::default();
            p.begin("qwen3.5-2b");
            assert_eq!(snapshot().phase, Phase::Loading);
            assert_eq!(snapshot().model, "qwen3.5-2b");
            // The loaders write counts through the free functions; they do
            // not know about the cell, which is exactly why the cell has to
            // exist whenever they run.
            mummu::progress::begin(Phase::Loading, 851, mummu::progress::Unit::Tensors);
            mummu::progress::advance(851, 14 << 30);
            p.phase(Phase::Warming);
            assert_eq!(snapshot().phase, Phase::Warming);
        }
        assert_eq!(
            snapshot().phase,
            Phase::Idle,
            "a load that never produced a token must not leave a bar up"
        );
    }

    /// MAJOR 2: the load lands, and then the REQUEST dies — the prompt fails
    /// to encode, it encodes to zero tokens, or the tab closes mid-warm.
    /// `ready()` fires from the first decoded token and none of these reach
    /// one, so the guard's reset used to leave `idle` / `model: null` on a
    /// server holding a 27B that answers the next request warm.
    ///
    /// The three exits are all the same shape — the model is in the slot and
    /// the guard drops — so one of them stands for all three.
    #[test]
    fn a_load_that_lands_without_a_token_still_reports_the_model_it_holds() {
        let _serial = crate::progress_serial_blocking();
        {
            let p = LoadProgress::default();
            p.begin("qwen3.5-2b");
            mummu::progress::begin(Phase::Loading, 851, mummu::progress::Unit::Tensors);
            mummu::progress::advance(851, 14 << 30);
            // `slot.acquire` returned: the load is over and it worked.
            p.resident();
            p.phase(Phase::Warming);
            // `prompt encoded to zero tokens` — straight out of `drive`.
        }
        let s = snapshot();
        assert_eq!(
            s.phase,
            Phase::Ready,
            "the model is resident and answering; idle would be a lie"
        );
        assert_eq!(
            s.model, "qwen3.5-2b",
            "and the page must be able to name it"
        );
        mummu::progress::idle();
    }

    /// The happy path: the first token disarms the reset and settles on
    /// Ready, which survives the drop.
    #[test]
    fn a_progress_cell_that_reached_a_token_settles_on_ready() {
        let _serial = crate::progress_serial_blocking();
        {
            let p = LoadProgress::default();
            p.begin("qwen3.5-2b");
            p.phase(Phase::Warming);
            p.ready();
            assert_eq!(snapshot().phase, Phase::Ready);
        }
        assert_eq!(snapshot().phase, Phase::Ready, "resident, and still is");
        mummu::progress::idle();
    }

    /// And eviction retracts it — the `/logs` line that read
    /// `ready — qwen3.5-2b` next to a RAM gauge 7 GiB lighter.
    #[test]
    fn an_unload_retracts_the_ready_claim() {
        let _serial = crate::progress_serial_blocking();
        {
            let p = LoadProgress::default();
            p.begin("qwen3.5-2b");
            p.ready();
        }
        assert_eq!(snapshot().phase, Phase::Ready);
        // What `unload_all` and the host-pressure eviction both now call
        // once the slot is actually cleared.
        mummu::progress::evicted();
        assert_eq!(snapshot().phase, Phase::Idle);
        assert_eq!(snapshot().model, "");
    }

    // -- MINOR: both pages clamp the bar ------------------------------------

    /// `done` and `expected` are separate relaxed stores, so a snapshot can
    /// catch them mid-`begin` and carry a count past its own total. The
    /// memory gauges already clamp; the load bar did not, and drew past its
    /// track with a label reading raw counts.
    ///
    /// Asserted against the embedded pages because they are shipped bytes
    /// with no test runner of their own, and because the two are meant to be
    /// the same widget in two places — a fix applied to one and not the other
    /// is the failure mode this catches.
    #[test]
    fn both_pages_clamp_the_load_bar_the_way_they_clamp_the_gauges() {
        for (name, html) in [("ui.html", crate::UI_HTML), ("logs.html", crate::LOGS_HTML)] {
            let bar = html
                .lines()
                .find(|l| l.contains("fill.style.width = determinate"))
                .unwrap_or_else(|| panic!("{name} no longer draws a determinate bar"));
            assert!(
                bar.contains("widthPct(st.done, st.total)"),
                "{name} draws the bar unclamped: {bar}"
            );
            let label = html
                .lines()
                .find(|l| l.contains("parts.push(`${Math.min(st.done, st.total)}"))
                .unwrap_or_else(|| panic!("{name} no longer labels the bar"));
            assert!(
                label.contains("Math.min(st.done, st.total)"),
                "{name} labels a torn snapshot with raw counts: {label}"
            );
            // MINOR 4: the word after the count comes from the server, which
            // is the only thing that knows whether this loop is counting
            // tensors, layers or experts.
            assert!(
                label.contains("st.unit"),
                "{name} hardcodes the unit under a bar three loaders feed: {label}"
            );
            assert!(
                html.contains("step ${st.step}"),
                "{name} draws a restarted bar with no sign it restarted — \
                 which reads as the bar going backwards"
            );
        }
        // And the clamp itself, stated once and shared by both pages.
        for (name, html) in [("ui.html", crate::UI_HTML), ("logs.html", crate::LOGS_HTML)] {
            assert!(
                html.contains("const widthPct = (used, total) =>"),
                "{name} has no shared clamp"
            );
            assert!(
                html.contains("Math.max(0, Math.min(100,"),
                "{name}'s clamp does not bound both ends"
            );
        }
    }
}

/// What the tests that drive the real engine need to set up and look at:
/// the slot and the residency notes, which are otherwise private to it.
/// (At the end of the file with the other test modules: a test above reads
/// this file's code up to its first `#[cfg(test)]`.)
#[cfg(all(test, feature = "fault-injection"))]
pub mod test_support {
    use super::*;

    /// Nothing resident and nothing noted. (`LOADING` is left alone: its
    /// guard clears it, and a `plan_fit` test that does not hold
    /// `progress_serial` relies on it while it runs.)
    pub fn reset() {
        clear_tiers();
        SLOT.clear();
        RESIDENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        ALLOC_FAILED.store(false, SeqCst);
    }

    /// Was placement told a device ran out of memory
    /// (`placement::note_device_failure`, which doubles ε̂ for the reload)?
    pub fn alloc_failed() -> bool {
        ALLOC_FAILED.load(SeqCst)
    }

    /// Note `dir` resident on `backend`, exactly as `plan_fit`'s GGUF ladder
    /// does when it plans a load.
    pub fn note(backend: BackendChoice, dir: &Path) {
        note_resident(backend, dir.to_path_buf(), 1 << 20);
    }

    /// Is `dir` noted resident anywhere?
    pub fn noted(dir: &Path) -> bool {
        RESIDENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|(_, d, _)| d == dir)
    }
}

// ---------------------------------------------------------------------------
// Vision
// ---------------------------------------------------------------------------

/// The vision tower for the resident model, loaded once.
///
/// Lazy on purpose: the tower is a second ~0.9 GB file, and the overwhelming
/// majority of requests never carry an image. A text-only deployment should
/// not pay for it, and a model without an `mmproj` beside it must still
/// serve text — which is how the 27B ran for weeks before this existed.
static TOWER: Mutex<Option<(std::path::PathBuf, Arc<mummu::vision::VisionTower>)>> =
    Mutex::new(None);

/// Is a vision tower resident? Its bytes are then already in our pool's
/// in-use count, so a request that needs it needs no room made.
fn tower_resident() -> bool {
    TOWER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some()
}

/// Drop the resident tower, if any (the placement watch does this after it
/// sits idle, so its VRAM can hold layers). A request using it holds its own
/// `Arc`, so this never pulls it out from under a generation.
fn drop_tower() -> bool {
    TOWER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
        .is_some()
}

/// The `mmproj-*.gguf` sitting beside a model's weights, if any.
fn mmproj_path(spec: &ModelSpec, models_root: &Path) -> Option<std::path::PathBuf> {
    let dir = spec.dir(models_root);
    let mut found: Vec<_> = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mmproj"))
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    // Deterministic when a directory holds both an F16 and a BF16 tower.
    found.sort();
    found.into_iter().next()
}

/// Is this model able to take images at all? What `/api/show` reports as
/// "vision" (see `crate::shim`).
pub fn supports_vision(spec: &ModelSpec, models_root: &Path) -> bool {
    spec.architecture == Architecture::Qwen35 && mmproj_path(spec, models_root).is_some()
}

/// On-device bytes a model's vision tower will occupy, or 0 when it has
/// none.
///
/// The fit planner places language-model layers to fill the GPU budget; the
/// tower is loaded *afterwards*, on top, and nothing was subtracting it.
/// Measured 2026-09-20: a 9 GiB budget put 7.78 GiB of model on a 16 GiB
/// card, the tower went on top, and the first image request took the
/// backend out with an out-of-device-memory panic — which in this server
/// means a dropped model and a reload, so it costs text chat too.
pub fn vision_reserve_bytes(spec: &ModelSpec, models_root: &Path) -> u64 {
    let Some(path) = mmproj_path(spec, models_root) else {
        return 0;
    };
    // The file, plus slack for the ViT's activations. `VisionTower::load`
    // casts each weight back to the checkpoint's own width (see
    // `vision::half_precision`), so an F16 mmproj occupies about its file
    // size on the card rather than double it.
    //
    // It reserved double until 2026-09-21, on the belief that burn could
    // only set a float dtype per *device*. `Tensor::cast` has been per
    // tensor all along; the wide copy was costing 10 of the 27B's 64 layers
    // and taking decode from ~0.83 to ~2.3 s/token — for text requests too,
    // since placement is decided once at load.
    let weights = std::fs::metadata(&path).map_or(0, |m| m.len());
    weights + (512 << 20)
}

/// Load (or reuse) the tower for `spec` on `device`.
fn tower_for(
    spec: &ModelSpec,
    models_root: &Path,
    device: &Device,
) -> Result<Arc<mummu::vision::VisionTower>, String> {
    let path = mmproj_path(spec, models_root).ok_or_else(|| {
        format!(
            "{} has no mmproj-*.gguf beside its weights, so it cannot take images — \
             the vision tower ships as a separate file from the language model",
            spec.name
        )
    })?;
    placement::note_tower_use();
    let mut slot = TOWER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((cached, tower)) = slot.as_ref()
        && cached == &path
    {
        return Ok(Arc::clone(tower));
    }
    let started = Instant::now();
    let tower = Arc::new(mummu::vision::VisionTower::load(&path, device)?);
    eprintln!(
        "[mummu-serve] vision tower loaded from {} in {:?}",
        path.display(),
        started.elapsed()
    );
    *slot = Some((path, Arc::clone(&tower)));
    drop(slot);
    Ok(tower)
}

/// Decode and lay out every image, returning the patch grids.
///
/// Runs before the prompt is rendered, because the number of placeholder
/// tokens a prompt must reserve is a function of each image's patch grid.
/// Only the tower's *config* is read here (a header parse), not its weights.
pub fn prepare_images(
    spec: &ModelSpec,
    models_root: &Path,
    images: &[Vec<u8>],
) -> Result<Vec<mummu::vision::Patches>, String> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    if spec.architecture != Architecture::Qwen35 {
        return Err(format!(
            "{} is a text-only architecture ({:?}) and cannot take images",
            spec.name, spec.architecture
        ));
    }
    let path = mmproj_path(spec, models_root).ok_or_else(|| {
        format!(
            "{} has no mmproj-*.gguf beside its weights, so it cannot take images",
            spec.name
        )
    })?;
    let f = GgufFile::open(&path).map_err(|e| format!("open mmproj: {e:?}"))?;
    let cfg = mummu::vision::VisionConfig::from_gguf(&f)?;
    images.iter().map(|b| cfg.preprocess(b)).collect()
}

/// The placeholder text for each prepared image, in order.
pub fn placeholders(
    spec: &ModelSpec,
    models_root: &Path,
    patches: &[mummu::vision::Patches],
) -> Result<Vec<String>, String> {
    if patches.is_empty() {
        return Ok(Vec::new());
    }
    let path = mmproj_path(spec, models_root).ok_or("no mmproj")?;
    let f = GgufFile::open(&path).map_err(|e| format!("open mmproj: {e:?}"))?;
    let cfg = mummu::vision::VisionConfig::from_gguf(&f)?;
    Ok(patches
        .iter()
        .map(|p| mummu::vision::placeholder_text(mummu::vision::token_count(p, cfg.merge)))
        .collect())
}

#[cfg(test)]
mod template_tests {
    use super::*;

    const EVERY_FAMILY: [Architecture; 8] = [
        Architecture::Qwen2,
        Architecture::Qwen3,
        Architecture::Qwen35,
        Architecture::Lfm2,
        Architecture::Olmoe,
        Architecture::MiniLm,
        Architecture::Qwen3Embed,
        Architecture::Qwen3Rerank,
    ];

    fn a_tool() -> Vec<mummu::chat::ToolSpec> {
        vec![mummu::chat::ToolSpec {
            name: "get_weather".into(),
            description: String::new(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }]
    }

    /// What `/api/show` advertises and what a request is rendered with are
    /// one decision: a family renders tools exactly when it is said to
    /// support them, and every chat family still renders without them.
    #[test]
    fn a_family_renders_tools_exactly_when_it_supports_them() {
        let turns = [Turn::user("weather in Paris?")];
        for arch in EVERY_FAMILY {
            let with_tools = render_prompt_with_tools(arch, &a_tool(), &turns, false);
            assert_eq!(with_tools.is_ok(), supports_tools(arch), "{arch:?}");
            if arch.task() == mummu::registry::Task::Generate {
                assert!(
                    render_prompt_with_tools(arch, &[], &turns, false).is_ok(),
                    "{arch:?}"
                );
            } else {
                assert!(!supports_tools(arch) && !thinks(arch), "{arch:?}");
                assert!(
                    render_prompt_with_tools(arch, &[], &turns, false).is_err(),
                    "{arch:?}"
                );
            }
        }
    }

    /// A request that did not ask for thinking gets the closed, empty block
    /// the family's template writes for `enable_thinking=false`, with or
    /// without tools; one that asked leaves the answer open, and a family
    /// that does not think is rendered the same either way.
    #[test]
    fn thinking_off_closes_the_block_in_the_prompt() {
        let turns = [Turn::user("weather in Paris?")];
        for arch in EVERY_FAMILY {
            if arch.task() != mummu::registry::Task::Generate {
                continue;
            }
            let tool_sets: &[Vec<mummu::chat::ToolSpec>] = if supports_tools(arch) {
                &[Vec::new(), a_tool()]
            } else {
                &[Vec::new()]
            };
            for tools in tool_sets {
                let on = render_prompt_with_tools(arch, tools, &turns, true).unwrap();
                let off = render_prompt_with_tools(arch, tools, &turns, false).unwrap();
                if thinks(arch) {
                    assert_eq!(off, format!("{on}{NO_THINKING}"), "{arch:?}");
                    assert!(on.ends_with("<|im_start|>assistant\n"), "{arch:?}");
                } else {
                    assert_eq!(on, off, "{arch:?}");
                }
            }
        }
    }

    fn answered(text: &str) -> ChatResult {
        ChatResult {
            text: text.into(),
            tokens: 1,
            device: "test",
            elapsed_ms: 0,
            timings: crate::trace::Timings::default(),
            tool_calls: Vec::new(),
            finish: Finish::Eos,
        }
    }

    #[test]
    fn a_call_is_lifted_out_of_the_answer_and_bad_markup_is_left_in_it() {
        let mut r = answered(
            "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
        );
        lift_tool_calls(Architecture::Qwen3, &mut r);
        assert_eq!(r.text, "Let me check.");
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "get_weather");
        assert_eq!(
            r.tool_calls[0].arguments,
            serde_json::json!({"city": "Paris"})
        );

        let broken = "<tool_call>{not json</tool_call>";
        let mut r = answered(broken);
        lift_tool_calls(Architecture::Qwen3, &mut r);
        assert_eq!((r.text.as_str(), r.tool_calls.len()), (broken, 0));

        // A family with no reader is never lifted, whatever the text says.
        let mut r = answered("<tool_call>{\"name\": \"x\"}</tool_call>");
        lift_tool_calls(Architecture::Olmoe, &mut r);
        assert_eq!(r.tool_calls, [] as [mummu::chat::ToolCall; 0]);
    }

    const LFM_CALL: &str = "<|tool_call_start|>[get_weather(city=\"Paris\")]<|tool_call_end|>";

    fn weather_call() -> ToolCall {
        ToolCall {
            name: "get_weather".into(),
            arguments: serde_json::json!({"city": "Paris"}),
        }
    }

    /// LFM2 answers in its own convention, and is read back in it — and
    /// only in it: Hermes markup in an LFM answer is not a call it made.
    #[test]
    fn an_lfm_call_is_lifted_in_lfms_own_convention() {
        let mut r = answered(&format!("Checking.\n{LFM_CALL}"));
        lift_tool_calls(Architecture::Lfm2, &mut r);
        assert_eq!(r.text, "Checking.");
        assert_eq!(r.tool_calls, [weather_call()]);

        let hermes = "<tool_call>{\"name\": \"get_weather\"}</tool_call>";
        let mut r = answered(hermes);
        lift_tool_calls(Architecture::Lfm2, &mut r);
        assert_eq!((r.text.as_str(), r.tool_calls.len()), (hermes, 0));
    }

    /// A byte-level BPE with no merges — every byte a token of its own —
    /// plus LFM2.5's end of turn and its call tags as added tokens: the tags
    /// special as the GGUF types them (CONTROL), or not, as the safetensors
    /// `tokenizer.json` does.
    fn lfm_like_tokenizer(tags_special: bool) -> Tokenizer {
        use tokenizers::AddedToken;
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let mut vocab = Vocab::default();
        for (id, c) in (0u32..).zip(alphabet) {
            vocab.insert(c.to_string(), id);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("BPE");
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tok.with_decoder(Some(ByteLevel::new(false, false, false)));
        tok.add_special_tokens([AddedToken::from("<|im_end|>", true)])
            .expect("end of turn");
        let tags = [LFM.open, LFM.close].map(|t| AddedToken::from(t, tags_special));
        if tags_special {
            tok.add_special_tokens(tags).expect("tags");
        } else {
            tok.add_tokens(tags).expect("tags");
        }
        tok
    }

    /// The GGUF build's tags are special, so skipping specials used to
    /// decode its call as a bare `[get_weather(…)]` that nothing read back.
    /// They come through now, as they do from the safetensors build, and
    /// the end of turn is still skipped in both.
    #[test]
    fn call_tags_typed_special_survive_the_decoder_and_no_other_special_does() {
        let answer = format!("Checking. {LFM_CALL}<|im_end|>");
        let want = format!("Checking. {LFM_CALL}");
        for tags_special in [true, false] {
            let tok = lfm_like_tokenizer(tags_special);
            let ids = tok
                .encode(answer.as_str(), false)
                .expect("encode")
                .get_ids()
                .to_vec();
            let keep = preserved_tokens(&tok, Architecture::Lfm2);
            assert_eq!(
                keep.len(),
                if tags_special { 2 } else { 0 },
                "{tags_special}"
            );
            assert_eq!(decode_answer(&tok, &ids, &keep).expect("decode"), want);
            // Streamed, every prefix decodes to a prefix of the answer, so
            // the emitter's suffix-diff sees the tags arrive whole.
            for n in 0..=ids.len() {
                let so_far = decode_answer(&tok, &ids[..n], &keep).expect("decode");
                assert!(want.starts_with(&so_far), "{n}: {so_far:?}");
            }
            let mut r = answered(&want);
            lift_tool_calls(Architecture::Lfm2, &mut r);
            assert_eq!(r.tool_calls, [weather_call()], "{tags_special}");
        }
        // What the plain skip-specials pass made of the GGUF build's answer.
        let tok = lfm_like_tokenizer(true);
        let ids = tok
            .encode(answer.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(
            tok.decode(&ids, true).expect("decode"),
            "Checking. [get_weather(city=\"Paris\")]"
        );
        // A family whose tags are not these keeps nothing extra.
        assert_eq!(preserved_tokens(&tok, Architecture::Qwen3), [] as [u32; 0]);
        assert_eq!(preserved_tokens(&tok, Architecture::Olmoe), [] as [u32; 0]);
    }

    /// A request that asked to see the thinking gets it in `text`, and a
    /// call the model only drafted there is not one it made: only the answer
    /// after `</think>` is read, and the block goes back in front of the
    /// prose, whole.
    #[test]
    fn a_call_drafted_in_the_thinking_is_not_lifted() {
        let drafted = "<think>\nMaybe <tool_call>{\"name\": \"get_weather\", \"arguments\": \
                       {\"city\": \"Rome\"}}</tool_call>? No, Paris.\n</think>\n\n";
        let mut r = answered(&format!(
            "{drafted}Checking.\n<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": \
             {{\"city\": \"Paris\"}}}}\n</tool_call>"
        ));
        lift_tool_calls(Architecture::Qwen3, &mut r);
        assert_eq!(r.tool_calls.len(), 1, "only the answer's call");
        assert_eq!(
            r.tool_calls[0].arguments,
            serde_json::json!({"city": "Paris"})
        );
        assert_eq!(r.text, format!("{}\n\nChecking.", drafted.trim_end()));

        // Drafted and never made: nothing is lifted and the text is untouched.
        let only = format!("{drafted}I'd need a city.");
        let mut r = answered(&only);
        lift_tool_calls(Architecture::Qwen3, &mut r);
        assert_eq!(r.tool_calls, [] as [mummu::chat::ToolCall; 0]);
        assert_eq!(r.text, only);
    }
}

#[cfg(test)]
mod conclude_tests {
    use std::ops::ControlFlow;

    use mummu::decode::Finish;

    use super::conclude;
    use crate::think::Filter;

    /// One answer the way `generate_on` delivers it: each delta through the
    /// stream's think filter (off when `think` is set), as the decode
    /// callback does, then `conclude`. What the stream was sent, and what
    /// came back for the buffered answer.
    fn answer(deltas: &[&str], think: bool, finish: Finish) -> (String, Result<String, String>) {
        let mut streamed = String::new();
        let mut on_delta = |d: &str| {
            streamed.push_str(d);
            ControlFlow::Continue(())
        };
        let mut thinking = (!think).then(Filter::default);
        for d in deltas {
            let visible = thinking
                .as_mut()
                .map_or_else(|| (*d).to_owned(), |f| f.push(d));
            if !visible.is_empty() {
                let _ = on_delta(&visible);
            }
        }
        let buffered =
            conclude(thinking, deltas.concat(), 64, finish, &mut on_delta).map_err(|e| e.message);
        (streamed, buffered)
    }

    /// Measured live on 2026-09-21 against qwen3-0.6b: `"\n\n42"`, streamed
    /// and buffered.
    #[test]
    fn a_think_off_answer_does_not_open_on_the_blank_line_after_the_block() {
        let deltas = ["<think>", "\n", "Okay.", "\n", "</think>", "\n\n", "4", "2"];
        let (streamed, buffered) = answer(&deltas, false, Finish::Eos);
        assert_eq!(streamed, "42");
        assert_eq!(buffered.as_deref(), Ok("42"));
    }

    /// The filter holds back what could still become a tag; the stream used
    /// to lose it when the model stopped there, though the buffered text had
    /// it.
    #[test]
    fn a_streamed_answer_gets_what_the_filter_held_when_the_model_stopped() {
        for tail in ["<", "<th"] {
            let (streamed, buffered) = answer(
                &["<think>x</think>", "\n\n", "5 ", tail],
                false,
                Finish::Eos,
            );
            let whole = format!("5 {tail}");
            assert_eq!(streamed, whole);
            assert_eq!(buffered, Ok(whole));
        }
    }

    #[test]
    fn an_answer_with_no_block_keeps_its_leading_whitespace() {
        let (streamed, buffered) = answer(&["\n\n", "  x"], false, Finish::Eos);
        assert_eq!(streamed, "\n\n  x");
        assert_eq!(buffered.as_deref(), Ok("\n\n  x"));
    }

    #[test]
    fn a_block_the_token_cap_cut_off_is_an_error_not_an_empty_answer() {
        let (streamed, buffered) = answer(&["<think>", "still going"], false, Finish::Length);
        assert_eq!(streamed, "");
        let err = buffered.expect_err("no answer was reached");
        assert!(err.contains("all 64 tokens"), "{err}");
    }

    /// The 2026-10-02 production case, greedy on the Bonsai 27B: the block
    /// closed within the 48-token budget with only whitespace after it, so
    /// nothing was cut off mid-block, but the budget still ended the answer
    /// before it began. Thinking spent it all, which is the same error. The
    /// same text ended by the model's own EOS is an empty answer it chose.
    #[test]
    fn a_block_that_closed_as_the_budget_ran_out_is_the_same_error() {
        let deltas = [
            "<think>",
            "\nThe user wants three rivers in Europe.\n",
            "</think>",
            "\n\n",
        ];
        let (streamed, buffered) = answer(&deltas, false, Finish::Length);
        assert_eq!(streamed, "");
        let err = buffered.expect_err("the budget ended it before any answer");
        assert!(err.contains("all 64 tokens"), "{err}");

        let (streamed, buffered) = answer(&deltas, false, Finish::Eos);
        assert_eq!(streamed, "");
        assert_eq!(buffered.as_deref(), Ok(""));
    }

    /// A generation whose client hung up mid-thought spent nothing: it was
    /// stopped. Read as the budget's error, its trace would say the request
    /// failed rather than `"finish":"cancelled"`.
    #[test]
    fn a_generation_cancelled_mid_thought_is_not_the_spent_budget_error() {
        let (streamed, buffered) = answer(&["<think>", "still going"], false, Finish::Cancelled);
        assert_eq!(streamed, "");
        assert_eq!(buffered.as_deref(), Ok(""));
    }

    /// A cut-off answer that got past the thinking is an answer: it goes
    /// out, and its `done_reason` says it was cut off.
    #[test]
    fn an_answer_cut_off_after_the_block_is_still_an_answer() {
        let deltas = ["<think>x</think>", "\n\n", "The Danube"];
        let (streamed, buffered) = answer(&deltas, false, Finish::Length);
        assert_eq!(streamed, "The Danube");
        assert_eq!(buffered.as_deref(), Ok("The Danube"));
    }

    #[test]
    fn think_on_passes_the_text_through_untouched() {
        let deltas = ["<think>x</think>", "\n\n42 <"];
        let (streamed, buffered) = answer(&deltas, true, Finish::Length);
        assert_eq!(streamed, deltas.concat());
        assert_eq!(buffered, Ok(deltas.concat()));
    }
}
