//! Captured decode: the decode step recorded once, replayed every token.
//!
//! Batch-1 decode is launch-bound on this stack: a Qwen2.5-1.5B token is 1289
//! kernel dispatches (`examples/decode-dispatch-count.rs`), and each launch
//! spends ~8-17 µs of CPU on pipeline lookup, binding resolution and uniform
//! upload before the GPU sees it (`examples/graph-capture-probe.rs`) — the GPU
//! sits idle in between, which is why a model resident on the card reads
//! well under half busy. [`burn::tensor::capture`] records a closure's
//! launches once and replays them with that work already done (a true CUDA
//! graph on CUDA; a software graph on wgpu).
//!
//! A replay re-runs the recorded kernels against the recorded buffers, so the
//! step must not move: [`StaticDecode::forward_static`] is the model's decode
//! step over preallocated state ([`crate::nn::static_kv`]), reading its
//! token and position from two small device buffers that [`generate`]
//! rewrites in place between replays. The prompt is prefilled on the
//! ordinary (dynamic) path and copied into the static state; from the first
//! generated token on, every step is a replay of the graph for its length
//! bucket.
//!
//! Measured on the RTX 4070 Ti SUPER (Vulkan, `tests/real_capture.rs`),
//! greedy, f16: Qwen3.5-2B 17.1 → 11.7 ms/token, Qwen3-0.6B 14.2 → 10.2. In
//! f32 the step is kernel-bound and capture buys 6-25 %. The same step over
//! several slots ([`generate_batch_greedy`]) is the other half: 16 slots of
//! the 2B decode 461 tokens/s together against 54 alone.
//!
//! # One thread
//!
//! cubecl keeps one stream per thread, and a graph replays on the stream it
//! was recorded on: refreshing an input from another thread is unordered
//! against the replay that reads it. The weights must be on that stream too
//! ([`crate::home`], which a server that answers on many threads uses).
//! Outside a home [`generate`] must therefore be polled on
//! one thread for its whole life — [`on_this_thread`] does that from inside
//! tokio. A multi-thread executor that moves the task between workers at an
//! `.await` breaks it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::constrain::Constraint;
use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::models::CausalLm;
use crate::nn::MAX_CONTEXT_TOKENS;
use crate::nn::early_read::{EarlyRead, Queued};
use crate::nn::static_kv::{BUCKET, bucket};
use crate::onboard::place::{TRIES, attempt, short_of_memory};

/// A causal LM with a fixed-shape decode step (see the module docs).
pub trait StaticDecode: CausalLm {
    /// What the step runs over: the preallocated KV cache, plus any state a
    /// recurrent layer carries.
    type State: StaticState + Send + 'static;

    /// Where the one-sequence driver keeps its captured session between
    /// requests ([`SessionSlot`]): a model without one re-allocates its
    /// state and re-records its graphs for every request.
    fn decode_session(&self) -> Option<&SessionSlot> {
        None
    }

    /// Whether the model, as loaded, can take the static path on `device`
    /// (not with a feature the static step does not implement) — the caller
    /// decodes on the ordinary path otherwise. A model may accept with some
    /// layers on the host; then its step runs op by op (see
    /// [`Self::static_capturable`]). Cheap: no allocation.
    fn static_supported(&self, device: &Device) -> bool;

    /// Whether the step can also be captured on `device`: every buffer it
    /// touches is a tensor there. Not when layers are elsewhere, or when the
    /// step keeps state in host memory. The batcher steps such a model op by
    /// op, and the one-sequence driver ([`generate`]) leaves it to the
    /// ordinary path.
    fn static_capturable(&self, device: &Device) -> bool {
        self.static_supported(device)
    }

    /// Changes whenever a step recorded before no longer does what one
    /// recorded now would: its weights moved, or other experts run.
    fn recording_stamp(&self) -> u64 {
        0
    }

    /// Whether [`Self::forward_static`] records its own pieces between what
    /// the host does, where the whole step cannot be recorded: worth taking
    /// for one sequence too, as [`StepMode::Static`].
    fn static_in_parts(&self, _device: &Device) -> bool {
        false
    }

    /// The bytes [`Self::static_state`] allocates for that shape on
    /// `device` — what a caller planning the card's memory charges a batch.
    fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64;

    /// A zeroed static state for `slots` sequences of up to `max_ctx`
    /// positions on `device`, which [`Self::static_supported`] accepted.
    fn static_state(&self, slots: usize, max_ctx: usize, device: &Device) -> Self::State;

    /// The context it was trained to, when known: a static cache is never
    /// sized past it.
    fn trained_context(&self) -> Option<usize>;

    /// One decode step for the state's first `k` slots: `tokens` `[k, 1]`
    /// at `positions` `[k]`, attending over a bucket of `len` keys. Returns
    /// the logits, `[k, vocab]`. Where [`Self::static_capturable`] holds it
    /// must touch nothing but device tensors (no uploads): it runs inside a
    /// capture window. Every buffer of `state` it advances it must advance
    /// in place.
    ///
    /// `host` is the caller's copy of the two inputs, per slot `(token,
    /// position)`: a node that keeps host state reads its slot's values
    /// there instead of reading the tensors back, which would wait for
    /// everything queued before it. Empty when the caller has no copy at
    /// hand — a recording's closure, whose buffers move as it runs; such a
    /// node reads back then. No recording contains one: a step that has
    /// one is not [`Self::static_capturable`].
    fn forward_static(
        &self,
        tokens: &Tensor<2, Int>,
        positions: &Tensor<1, Int>,
        host: &[(u32, usize)],
        state: &mut Self::State,
        len: usize,
    ) -> Tensor<2>;

    /// Copy a prefilled dynamic cache into `slot` of the static state.
    fn seed_static(&self, state: &mut Self::State, slot: usize, cache: &Self::Cache);

    /// A step found no memory: free some of what the model keeps on its
    /// device. `false`: there was nothing to free.
    fn make_room_after_failure(&self) -> bool {
        false
    }

    /// Steps over `state` record nothing any more (see
    /// [`Self::static_in_parts`]).
    fn stop_recording(&self, _state: &mut Self::State) {}
}

/// What the driver needs of a static state besides the step itself.
///
/// Capturing runs the step several times before recording it (to settle its
/// kernels and populate its buffers), and the recorded run is not the step
/// the driver wanted either: the replay after capture is. A KV write is an
/// assignment — the same row, the same values, however often it runs — but a
/// recurrent state advances every time. [`StaticState::mark`] copies it
/// before the capture, [`StaticState::rewind`] writes the copy back in place
/// after it.
pub trait StaticState {
    type Mark;
    fn mark(&self) -> Self::Mark;
    fn rewind(&mut self, mark: Self::Mark);

    /// Slots and positions the state holds.
    fn shape(&self) -> (usize, usize);

    /// Reshape to `slots` slots of `max_ctx` positions (`max_ctx` never
    /// shrinks), keeping every slot both shapes have. New buffers: every
    /// graph captured over the old ones must be dropped first.
    fn resize(&mut self, slots: usize, max_ctx: usize);

    /// Make room for `max_ctx` positions, keeping every slot's contents (see
    /// [`Self::resize`]).
    fn grow(&mut self, max_ctx: usize) {
        self.resize(self.shape().0, max_ctx);
    }

    /// Copy slot `from` over slot `to`, in place — the buffers a captured
    /// graph recorded stay the ones it reads. What keeps a batch's live
    /// sequences in its first slots when one ahead of them finishes.
    fn move_slot(&mut self, from: usize, to: usize);
}

/// Logical execution target used to select a [`CaptureBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceTarget {
    /// NVIDIA CUDA device.
    Cuda,
    /// Cross-vendor Vulkan (wgpu) device.
    Vulkan,
    /// Apple Metal (wgpu on macOS/iOS) device.
    Metal,
    /// AMD ROCm / HIP device.
    Rocm,
    /// Host CPU (`burn-flex`).
    Cpu,
}

/// Device-agnostic recorded-step backend selected from the active device kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaptureBackend {
    /// NVIDIA CUDA Graph capture and replay.
    CudaGraph,
    /// Pre-recorded Vulkan `VkCommandBuffer` replay.
    VulkanCommandBuffer,
    /// Apple Metal Indirect Command Buffer replay.
    MetalIndirectCommandBuffer,
    /// AMD ROCm HIP Graph capture and replay.
    HipGraph,
    /// Pre-planned static op tape on CPU (`burn-flex`).
    CpuStaticOpTape,
}

impl CaptureBackend {
    /// Auto-select the recorded-step backend for a live `burn::tensor::Device`.
    #[must_use]
    pub fn for_device(device: &Device) -> Self {
        if crate::backend::is_flex(device) {
            return Self::CpuStaticOpTape;
        }
        let dbg = format!("{device:?}");
        if let Some(selected) = Self::from_device_debug_opt(&dbg, cfg!(target_vendor = "apple")) {
            return selected;
        }
        match crate::backend::runtime_name(device) {
            "cuda" => Self::CudaGraph,
            "rocm" => Self::HipGraph,
            "wgpu" => {
                if cfg!(target_vendor = "apple") {
                    Self::MetalIndirectCommandBuffer
                } else {
                    Self::VulkanCommandBuffer
                }
            }
            _ => Self::CpuStaticOpTape,
        }
    }

    /// Select the recorded-step backend for an explicit [`DeviceTarget`].
    #[must_use]
    pub const fn from_target(target: DeviceTarget) -> Self {
        match target {
            DeviceTarget::Cuda => Self::CudaGraph,
            DeviceTarget::Vulkan => Self::VulkanCommandBuffer,
            DeviceTarget::Metal => Self::MetalIndirectCommandBuffer,
            DeviceTarget::Rocm => Self::HipGraph,
            DeviceTarget::Cpu => Self::CpuStaticOpTape,
        }
    }

    /// Classify a backend from a `Device`'s debug representation and platform.
    #[must_use]
    pub fn from_device_debug(debug_repr: &str, is_apple: bool) -> Self {
        Self::from_device_debug_opt(debug_repr, is_apple).unwrap_or(Self::CpuStaticOpTape)
    }

    fn from_device_debug_opt(debug_repr: &str, is_apple: bool) -> Option<Self> {
        let lower = debug_repr.to_ascii_lowercase();
        if lower.contains("cuda") {
            Some(Self::CudaGraph)
        } else if lower.contains("rocm") || lower.contains("hip") {
            Some(Self::HipGraph)
        } else if lower.contains("metal") {
            Some(Self::MetalIndirectCommandBuffer)
        } else if lower.contains("vulkan") {
            Some(Self::VulkanCommandBuffer)
        } else if lower.contains("wgpu") {
            Some(if is_apple {
                Self::MetalIndirectCommandBuffer
            } else {
                Self::VulkanCommandBuffer
            })
        } else if lower.contains("cpu") || lower.contains("flex") {
            Some(Self::CpuStaticOpTape)
        } else {
            None
        }
    }

    /// Whether this backend uses a hardware-recorded GPU command structure.
    #[must_use]
    pub const fn is_hardware(self) -> bool {
        !matches!(self, Self::CpuStaticOpTape)
    }

    /// Stable identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CudaGraph => "cuda-graph",
            Self::VulkanCommandBuffer => "vulkan-cmdbuf",
            Self::MetalIndirectCommandBuffer => "metal-icb",
            Self::HipGraph => "hip-graph",
            Self::CpuStaticOpTape => "cpu-static-op-tape",
        }
    }
}

/// Outcome of executing a recorded step with OOM-safe fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplayOutcome {
    /// Executed via the recorded backend handle or static op tape.
    Replayed,
    /// Recording or replay hit an out-of-memory error and fell back to an
    /// unrecorded execution after returning device pool memory.
    FallbackUnrecorded,
}

/// Execute `recorded`; if it fails with an out-of-memory error
/// ([`short_of_memory`]), return free device pool memory and execute
/// `fallback` unrecorded instead.
///
/// Non-OOM errors are propagated unchanged so genuine logic or kernel errors
/// are never masked.
///
/// # Errors
///
/// Returns the error from `recorded` when it is not an OOM failure, or the
/// error from `fallback` if the unrecorded fallback also fails.
pub fn oom_safe_replay<T>(
    device: &Device,
    recorded: impl FnOnce() -> Result<T, String>,
    fallback: impl FnOnce() -> Result<T, String>,
) -> Result<(T, ReplayOutcome), String> {
    match recorded() {
        Ok(value) => Ok((value, ReplayOutcome::Replayed)),
        Err(err) if short_of_memory(&err) => {
            crate::onboard::place::note_did_not_fit();
            crate::backend::return_memory(device);
            let value = fallback()?;
            Ok((value, ReplayOutcome::FallbackUnrecorded))
        }
        Err(err) => Err(err),
    }
}

/// How the decode steps after the prefill run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    /// The ordinary path: a growing cache, per-step uploads.
    Dynamic,
    /// The static step, executed op by op (the A/B arm that isolates what the
    /// fixed shape costs from what capture saves).
    Static,
    /// The static step, recorded once per bucket and replayed.
    Captured,
}

/// The mode real use runs: captured. Whether a model takes the static step
/// at all is auto's verdict per weights x machine
/// ([`crate::onboard::static_step::tune`], read through
/// [`StaticDecode::static_supported`] / [`StaticDecode::static_capturable`]),
/// not a process knob; [`StepMode::Dynamic`] / [`StepMode::Static`] remain
/// the A/B arms the races and tests pass explicitly.
#[must_use]
pub fn step_mode() -> StepMode {
    StepMode::Captured
}

/// Run `fut` to completion without leaving this thread (see the module
/// docs).
///
/// On a multi-thread tokio runtime the worker hands its other tasks
/// to the pool for the duration and polls `fut` itself (inside
/// `block_in_place` tokio's cooperative `yield_now` wakes at once, so
/// `pollster` can drive the decode loop); anywhere else — a current-thread
/// runtime, `pollster` — a future never changes thread, and is awaited.
pub async fn on_this_thread<T>(fut: impl Future<Output = T>) -> T {
    match tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(tokio::runtime::RuntimeFlavor::MultiThread) => {
            tokio::task::block_in_place(|| pollster::block_on(fut))
        }
        _ => fut.await,
    }
}

/// Rewrite a whole input buffer in place.
///
/// In place is load-bearing: the graph reads the buffer it recorded, so a
/// write that copied would leave the graph reading the stale value — a
/// replay that decodes the previous token forever, silently. A shared buffer
/// cannot be written in place, so that is a loud failure here, not a quiet
/// one later.
pub(crate) fn write_all<const D: usize>(
    slot: &Mutex<Tensor<D, Int>>,
    values: Vec<i32>,
    shape: [usize; D],
    device: &Device,
) {
    let mut t = lock(slot);
    assert!(
        t.can_mut(),
        "a captured decode input is shared, so it cannot be rewritten in place"
    );
    assert_eq!(t.dims(), shape, "input buffer shape");
    let new = Tensor::<D, Int>::from_data(
        TensorData::new(values, shape),
        (device, crate::backend::int_dtype(device)),
    );
    let at: [std::ops::Range<usize>; D] = core::array::from_fn(|d| 0..shape[d]);
    t.inplace(|x| x.slice_assign(at, new));
}

/// The end of a recorded step: its own argmax becomes the token input and
/// its position moves on by one, both in place, so a greedy sequence replays
/// step after step with nothing uploaded in between (the refresh cost 0.26 ms
/// a token on CUDA, against a step of 2.8-3.5 ms).
///
/// The position stops at `len - 1`, the bucket's last: recording runs the
/// step several times, and a row written past the bucket would land in
/// another head's cache. (Rows written between the position and there are
/// rewritten before any step attends to them.)
fn feed_forward(logits: &Tensor<2>, tokens: &Mutex<Tensor<2, Int>>, positions: &Mutex<Tensor<1, Int>>, len: usize) {
    let mut t = lock(tokens);
    let id = logits.clone().argmax(1).cast(t.dtype());
    t.inplace(|x| x.slice_assign([0..1, 0..1], id));
    let mut p = lock(positions);
    let next = p.clone().add_scalar(1).clamp_max(index(len - 1));
    p.inplace(|x| x.slice_assign([0..1], next));
}

/// The token input as the last replay left it: that step's argmax.
fn read_token(tokens: &Mutex<Tensor<2, Int>>) -> u32 {
    let data = lock(tokens).clone().into_data().convert::<i64>();
    let id = data.iter::<i64>().next().expect("one token");
    // Out of range (a NaN row's sentinel) is reported by the decode loop.
    u32::try_from(id).unwrap_or(u32::MAX)
}

pub(crate) fn index(v: impl TryInto<i32>) -> i32 {
    v.try_into()
        .unwrap_or_else(|_| panic!("token ids and positions fit i32"))
}

/// `Send` so that a generation's future is: the engine awaits it on a
/// current-thread runtime, where it cannot move (see [`on_this_thread`]).
pub(crate) type Step<'a> = Box<dyn FnMut() -> Tensor<2> + Send + 'a>;
type Graphs<'a> = HashMap<usize, burn::tensor::Graph<Tensor<2>, Step<'a>>>;

/// Ends the recording `device`'s stream is in when the step panics.
struct Open<'a>(&'a Device);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        use burn::backend::{Backend, Dispatch};
        if !std::thread::panicking() {
            return;
        }
        let d = self.0.as_dispatch();
        // Not open yet: it was only prepared, which takes a start to undo.
        if Dispatch::graph_stop_capture(d).is_err() && Dispatch::graph_start_capture(d).is_ok() {
            let _ = Dispatch::graph_stop_capture(d);
        }
        // What the refused work left behind is reported here, not to the
        // next step.
        let _ = Dispatch::sync(d);
    }
}

/// [`burn::tensor::capture`], which leaves the stream recording when `step`
/// panics: every later upload and read of the device then fails. The panic
/// goes on to the caller, the device is as before.
pub(crate) fn record<T, F: FnMut() -> T>(device: &Device, step: F) -> burn::tensor::Graph<T, F> {
    let _open = Open(device);
    burn::tensor::capture(device, step)
}

/// How many times a step runs uncaptured before it is recorded: the first
/// run compiles, autotunes and builds the fused kernels, the second takes the
/// cached fused path.
const PREWARM: usize = 2;

/// Record `step`, after running it uncaptured until its kernels settle.
///
/// Inside a capture window every allocation is an exact-fit slice of the
/// persistent pool, held until an explicit cleanup. The first run of a new
/// shape allocates for things the steady state never needs again (kernel
/// compilation, autotune trials, building a fused kernel); settled first,
/// the window holds only the step's own working set.
fn capture_step<'a>(
    device: &Device,
    mut step: Step<'a>,
) -> burn::tensor::Graph<Tensor<2>, Step<'a>> {
    for _ in 0..PREWARM {
        // Held across the sync: a lazy backend skips work whose result is
        // dropped before it drains.
        let out = step();
        crate::onboard::place::landed(device);
        drop(out);
    }
    let graph = record(device, step);
    crate::onboard::place::landed(device);
    graph
}

/// [`capture_step`] with the state rewound to before it (see
/// [`StaticState`]): the step runs several times while capturing, and the
/// replay that follows must start from the state the driver left.
pub(crate) fn capture_rewound<'a, S: StaticState>(
    state: &Mutex<S>,
    device: &Device,
    step: Step<'a>,
) -> burn::tensor::Graph<Tensor<2>, Step<'a>> {
    let mark = lock(state).mark();
    let graph = capture_step(device, step);
    lock(state).rewind(mark);
    // The rewind is queued work; the replay is not ordered after it.
    let _ = Device::sync(device);
    graph
}

/// What a step that found no memory did about it.
pub(crate) fn say_again(sequences: usize, sent: bool, e: &str) {
    crate::onboard::place::note_did_not_fit();
    let short: String = e.chars().take(160).collect();
    eprintln!("[mummu] a decode step did not fit beside the weights ({short}): {}{sequences} sequence(s) read again", if sent { "experts went home, " } else { "" });
}

/// Drop every graph and hand their memory back to the device.
///
/// A graph's buffers are exact-fit slices of the persistent pool; dropped,
/// they are free but stay reserved, reusable only by an allocation of the
/// same size — another graph of the same batch shape and bucket. A process
/// that sees many shapes would hold the sum of every shape's working set
/// (measured: Qwen3-0.6B at 1, 2, 4, 8 and then 16 slots ran the 16 GB card
/// out of memory). An explicit cleanup returns the free slices.
fn drop_graphs(graphs: &mut Graphs<'_>, device: &Device) {
    if graphs.is_empty() {
        return;
    }
    graphs.clear();
    crate::backend::return_memory(device);
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Positions a static state holds past the prompt at first. A generation
/// that outgrows them doubles the state (and recaptures): memory follows
/// what a request uses, as the dynamic cache's does, not what it may use —
/// a `max_tokens` of 32k would otherwise reserve its whole cache up front.
const INITIAL_ROOM: usize = 512;

/// The context a static state may grow to for `total` positions, or `None`
/// when that is past the model's trained context or the cache's limit.
fn ceiling<M: StaticDecode>(model: &M, total: usize) -> Option<usize> {
    let fits = model.trained_context().is_none_or(|t| total <= t);
    let rounded = total.div_ceil(BUCKET).saturating_mul(BUCKET);
    let ceiling = model.trained_context().map_or(rounded, |t| rounded.min(t));
    (fits && ceiling <= MAX_CONTEXT_TOKENS).then_some(ceiling)
}

/// The first size of a static state that must hold `start` positions.
pub(crate) fn initial_ctx(start: usize, ceiling: usize) -> usize {
    start
        .saturating_add(INITIAL_ROOM)
        .div_ceil(BUCKET)
        .saturating_mul(BUCKET)
        .min(ceiling)
}

/// Make sure position `pos` fits: double the state until it does,
/// dropping every graph over the old buffers first.
fn ensure_room<S: StaticState>(
    state: &Mutex<S>,
    graphs: &mut Graphs<'_>,
    max_ctx: &mut usize,
    pos: usize,
    ceiling: usize,
    device: &Device,
) {
    if pos < *max_ctx {
        return;
    }
    drop_graphs(graphs, device);
    while pos >= *max_ctx {
        *max_ctx = max_ctx.saturating_mul(2).min(ceiling);
    }
    lock(state).grow(*max_ctx);
}

/// The captured one-sequence decode a model keeps between requests.
///
/// Recording a step costs the prewarm runs, the backend's warm-up runs and
/// the recorded run (six steps), plus the static state's allocation — paid
/// per request and per bucket before this slot existed (60-650 ms a request
/// on CUDA). The slot keeps the static state, the two input buffers and the
/// graphs over them, so a later request whose bucket was already recorded
/// replays at once. It lives in the model, so no graph outlives the weights
/// it reads.
#[derive(Default)]
pub struct SessionSlot(Mutex<Option<Parked>>);

/// A session parked in its slot. Only used on the stream that recorded it
/// (`Session::stream`, checked in `take_session`), from any thread.
struct Parked(Box<dyn std::any::Any + Send>);

impl SessionSlot {
    /// Drop the kept session: what it recorded no longer holds.
    pub fn clear(&self) {
        drop(self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take());
    }
}

impl std::fmt::Debug for SessionSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionSlot")
    }
}

/// How many bucket graphs a session keeps. Each holds only its step's
/// working set (the static state is shared), and a server alternates
/// between a few prompt lengths.
const KEPT_GRAPHS: usize = 4;

/// The model behind a recorded step, erased so the step is `'static`.
#[derive(Clone, Copy)]
struct ModelPtr(*const ());
// SAFETY: only dereferenced by `forward_erased` while the model is borrowed
// by the running generation (see `Session::owner`).
unsafe impl Send for ModelPtr {}

fn forward_erased<M: StaticDecode>(
    model: ModelPtr,
    tokens: &Tensor<2, Int>,
    positions: &Tensor<1, Int>,
    state: &mut M::State,
    len: usize,
) -> Tensor<2> {
    // SAFETY: see `ModelPtr`: the step only runs inside `generate_reusing`,
    // which holds `&M` at the address the session recorded.
    let model = unsafe { &*model.0.cast::<M>() };
    // No host copy: this runs inside a recording, whose buffers move as it
    // runs (see `StaticDecode::forward_static`).
    model.forward_static(tokens, positions, &[], state, len)
}

struct Session<S> {
    /// The model's address when the session was made: a model that moved
    /// leaves its graphs' erased pointer stale, so the session is rebuilt.
    owner: usize,
    /// [`StaticDecode::recording_stamp`] of its graphs.
    stamp: u64,
    stream: u64,
    device: Device,
    kv: Arc<Mutex<S>>,
    tokens: Arc<Mutex<Tensor<2, Int>>>,
    positions: Arc<Mutex<Tensor<1, Int>>>,
    max_ctx: usize,
    graphs: Graphs<'static>,
}

impl<S> Drop for Session<S> {
    fn drop(&mut self) {
        drop_graphs(&mut self.graphs, &self.device);
    }
}

/// The model's parked session when it can serve this request (same model
/// address, same stream, same device), resized to hold `need` positions;
/// else a fresh one.
fn take_session<M: StaticDecode>(model: &M, need: usize, device: &Device) -> Session<M::State> {
    let owner = std::ptr::from_ref(model) as *const () as usize;
    let stream = crate::home::current_stream();
    let parked = model.decode_session().and_then(|slot| lock(&slot.0).take());
    if let Some(Parked(any)) = parked
        && let Ok(mut s) = any.downcast::<Session<M::State>>()
        && s.owner == owner
        && s.stream == stream
        && s.device == *device
    {
        let stamp = model.recording_stamp();
        if std::mem::replace(&mut s.stamp, stamp) != stamp {
            drop_graphs(&mut s.graphs, device);
        }
        if s.max_ctx < need {
            drop_graphs(&mut s.graphs, device);
            s.max_ctx = need;
            lock(&s.kv).grow(need);
        }
        return *s;
    }
    let int = crate::backend::int_dtype(device);
    Session {
        owner,
        stamp: model.recording_stamp(),
        stream,
        device: device.clone(),
        kv: Arc::new(Mutex::new(model.static_state(1, need, device))),
        tokens: Arc::new(Mutex::new(Tensor::<2, Int>::zeros([1, 1], (device, int)))),
        positions: Arc::new(Mutex::new(Tensor::<1, Int>::zeros([1], (device, int)))),
        max_ctx: need,
        graphs: HashMap::new(),
    }
}

/// Park `session` in the model's slot for the next request (a concurrent
/// request that parked first wins; this one is dropped).
fn park_session<M: StaticDecode>(model: &M, session: Session<M::State>) {
    if let Some(slot) = model.decode_session() {
        let mut held = lock(&slot.0);
        if held.is_none() {
            *held = Some(Parked(Box::new(session)));
        }
    }
}

/// One generation's parameters for [`generate`].
#[derive(Clone, Copy)]
pub struct DecodeRequest<'a> {
    pub prompt_ids: &'a [u32],
    pub max_tokens: usize,
    pub opts: &'a SamplerOptions,
    pub device: &'a Device,
    /// How the decode steps run (see [`step_mode`]).
    pub mode: StepMode,
}

static REPLAYS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Decode steps of one sequence answered by replaying a recording in this
/// process: a benchmark's proof of what it timed.
#[must_use]
pub fn replays() -> u64 {
    REPLAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`generate`] takes the static path for `req`, else the ordinary
/// one.
///
/// It needs a static mode, a model that supports it on the device, and a
/// request within the model's trained context. Allocates nothing — a caller that must arrange something for the static path (one
/// thread, see [`on_this_thread`]) asks first.
#[must_use]
pub fn applies<M: StaticDecode>(model: &M, req: &DecodeRequest<'_>) -> bool {
    req.mode != StepMode::Dynamic
        && ceiling(model, req.prompt_ids.len().saturating_add(req.max_tokens)).is_some()
        && (model.static_capturable(req.device) || model.static_in_parts(req.device))
}

/// Generate one sequence with the decode steps on the static path,
/// recorded and replayed when the mode is [`StepMode::Captured`].
///
/// Same contract as [`crate::models::generate_constrained`] (greedy: the
/// same tokens in f32; in f16 a different reduction order can tip a
/// near-tie). Falls back to the ordinary path when the model cannot take the static
/// path as placed or the request would not fit its trained context.
///
/// # Errors
///
/// Whatever the decode driver reports (a failed readback).
///
/// # Panics
///
/// See the module docs: polled on more than one thread, a replay can race
/// its input refresh; that is not detected. Also when a captured input turns
/// out shared (see `write_all`).
pub async fn generate<M: StaticDecode + Sync>(
    model: &M,
    req: DecodeRequest<'_>,
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    generate_reusing(model, req, None, on_token, constraint).await
}

/// [`generate`] with its prefill resumed from, and kept in, a prompt-reuse
/// store ([`crate::reuse`]). The prefill runs on the dynamic cache either
/// way; the captured steps start from it as before.
///
/// # Errors
/// As [`generate`].
///
/// # Panics
/// As [`generate`].
pub async fn generate_reusing<M: StaticDecode + Sync>(
    model: &M,
    req: DecodeRequest<'_>,
    reuse: Option<&crate::reuse::Store>,
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    generate_inner(model, req, reuse, &[], on_token, constraint).await
}

/// [`generate`] for a prompt carrying image rows: the prefill splices them
/// ([`crate::models::CausalLm::forward_placed`]), the decode steps after it
/// are plain tokens and record/replay as any other's. No prompt reuse: the
/// store keys on token ids, and an image is not in them. The caller checks
/// [`applies`] first — there is no ordinary-path fallback here, as the
/// generic driver cannot run a multimodal prefill it was not given.
///
/// # Errors
/// As [`generate`]; also when the static path does not apply, or the model
/// takes no placed rows.
///
/// # Panics
/// As [`generate`].
pub async fn generate_placed<M: StaticDecode + Sync>(
    model: &M,
    req: DecodeRequest<'_>,
    placed: &[crate::vision::Placed],
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    generate_inner(model, req, None, placed, on_token, constraint).await
}

async fn generate_inner<M: StaticDecode + Sync>(
    model: &M,
    req: DecodeRequest<'_>,
    reuse: Option<&crate::reuse::Store>,
    placed: &[crate::vision::Placed],
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    let DecodeRequest {
        prompt_ids,
        max_tokens,
        opts,
        device,
        mut mode,
    } = req;
    let prompt_len = prompt_ids.len();
    let ceiling = ceiling(model, prompt_len.saturating_add(max_tokens));
    let (true, Some(ceiling)) = (applies(model, &req), ceiling) else {
        if !placed.is_empty() {
            return Err("a prompt with image rows cannot take the recorded step here".into());
        }
        return crate::models::generate_reusing(
            model, reuse, prompt_ids, max_tokens, opts, device, on_token, constraint,
        )
        .await;
    };
    let mut session = take_session(model, initial_ctx(prompt_len, ceiling), device);
    let (session_kv, session_tokens, session_positions) =
        (Arc::clone(&session.kv), Arc::clone(&session.tokens), Arc::clone(&session.positions));
    let (kv, tokens, positions) = (&*session_kv, &*session_tokens, &*session_positions);
    let Session { max_ctx, graphs, .. } = &mut session;
    // Image rows are not in the reuse store's token key: never resume or
    // record a prompt that carries them.
    let reuse = if placed.is_empty() { reuse } else { None };
    let resumed = reuse.and_then(|r| r.resume_for(model, prompt_ids, device));
    let start = resumed.as_ref().map_or(0, |r| r.at);
    let mut dynamic = Some(resumed.map_or_else(|| model.new_cache(), |r| r.cache));
    let mut recorder = reuse.map(|r| r.recorder(prompt_len, crate::decode::prefill_chunk_len(), dynamic.as_ref().expect("set")));
    let piece = crate::reuse::prompt_piece(model, recorder.as_ref());
    // What the last replay left in the input buffers: its own argmax and
    // the next position ([`feed_forward`]). A step that is asked for just
    // that has nothing to upload.
    let mut fed: Option<(u32, usize)> = None;
    let greedy = opts.temperature == 0.0;
    // Nothing but the end of the answer comes between a step's own pick and
    // the next step: that one is submitted before the pick is read, and the
    // device does not wait for the host in between. `ahead`: the pick of a
    // step submitted so. The step past the last token is wasted.
    let runs_on = greedy && constraint.is_none() && !opts.adjusts_logits();
    let mut early: Option<EarlyRead> = None;
    let mut ahead: Option<Queued> = None;
    let last_fed = prompt_len.saturating_add(max_tokens).saturating_sub(2);
    // The tokens fed since the prompt, and whether the state is to be made
    // from them again (a step found no memory).
    let (mut seen, mut again) = (Vec::<u32>::new(), false);
    let step = |ids: &[u32], past: usize, need_logits: bool| -> Option<crate::decode::StepOut> {
        if past < prompt_len {
            let cache = dynamic
                .as_mut()
                .expect("prefill runs before the first decode step");
            let (ids, past) = crate::reuse::first_piece(model, recorder.as_mut(), ids, past, prompt_len, cache, device);
            let out = if placed.is_empty() {
                if need_logits {
                    Some(model.forward(ids, past, cache, device))
                } else {
                    model.forward_advance(ids, past, cache, device);
                    None
                }
            } else {
                // The splice is prefill-only; the steps after it record.
                let out = model.forward_placed(ids, past, cache, device, placed, need_logits);
                assert!(out.is_some() || !need_logits, "the model takes no placed rows");
                out
            };
            if let Some(r) = recorder.as_mut() {
                r.at(past + ids.len(), prompt_len, cache);
                if past + ids.len() == prompt_len
                    && let (Some(store), Some(r)) = (reuse, recorder.take())
                {
                    store.keep(prompt_ids, r.points());
                }
            }
            return out.map(Into::into);
        }
for left in (0..TRIES).rev() {
            let ran = attempt(device, || {
                // The state the failure left is gone: read what it held again.
                if again {
                    lock(kv).grow(initial_ctx(past, ceiling));
                    *max_ctx = lock(kv).shape().1;
                    let ids: Vec<u32> = prompt_ids.iter().chain(&seen).copied().collect();
                    let (mut cache, mut at) = (model.new_cache(), 0);
                    for part in ids.chunks(model.prompt_piece()) {
                        if placed.is_empty() || at >= prompt_len {
                            model.forward_advance(part, at, &mut cache, device);
                        } else {
                            // Rebuild the prompt as it was first read, image
                            // rows spliced at their places.
                            let _ = model.forward_placed(part, at, &mut cache, device, placed, false);
                        }
                        at += part.len();
                    }
                    dynamic = Some(cache);
                    fed = None;
                    if left == 0 {
                        mode = StepMode::Static;
                        model.stop_recording(&mut lock(kv));
                    }
                }
                if let Some(cache) = dynamic.take() {
                model.seed_static(&mut lock(kv), 0, &cache);
                // A long prompt may have sent routed experts home: their step
                // reads back, which nothing can record, and a graph recorded
                // before reads weights that are gone. (Or it never could be: the
                // step records its own pieces.)
                if !model.static_capturable(device) {
                    drop_graphs(graphs, device);
                    mode = StepMode::Static;
                }
            }
            debug_assert_eq!(ids.len(), 1, "decode steps are one token");
            ensure_room(kv, graphs, max_ctx, past, ceiling, device);
            let refresh = || {
                write_all(tokens, vec![index(ids[0])], [1, 1], device);
                write_all(positions, vec![index(past)], [1], device);
                // The refreshes are queued writes (fusion is lazy); the replay
                // below is a direct dispatch that does not wait for the queue.
                let _ = Device::sync(device);
            };
            let len = bucket(past, *max_ctx);
            if mode == StepMode::Static {
                refresh();
                let logits = model.forward_static(&lock(tokens), &lock(positions), &[(ids[0], past)], &mut lock(kv), len);
                let argmax = greedy.then(|| {
                    let id = logits.clone().argmax(1).into_data().convert::<i64>();
                    u32::try_from(id.iter::<i64>().next().expect("one row")).unwrap_or(u32::MAX)
                });
                return crate::decode::StepOut { logits, argmax };
            }
            // The buffers hold this very input when the pick was the argmax the
            // last replay fed forward and its position is still in the bucket.
            if fed.take() != Some((ids[0], past)) {
                assert!(ahead.is_none(), "a step ahead ran on another token");
                early = None;
                refresh();
            }
            // A few graphs at most: each keeps its working set on the card.
            if !graphs.contains_key(&len) && graphs.len() >= KEPT_GRAPHS {
                drop_graphs(graphs, device);
            }
            let recorded = graphs.contains_key(&len);
            if !recorded {
                // Recording writes the inputs in place.
                early = None;
            }
            let graph = graphs.entry(len).or_insert_with(|| {
                let (kv, tokens, positions) = (Arc::clone(&session_kv), Arc::clone(&session_tokens), Arc::clone(&session_positions));
                let erased = ModelPtr(std::ptr::from_ref(model).cast::<()>());
                let record: Step<'static> = Box::new(move || {
                    let logits = forward_erased::<M>(erased, &lock(&tokens), &lock(&positions), &mut lock(&kv), len);
                    feed_forward(&logits, &tokens, &positions, len);
                    logits
                });
                let started = std::time::Instant::now();
                let graph = capture_rewound(&*session_kv, device, record);
                eprintln!(
                    "[mummu] decode step captured for a {len}-key bucket in {:.0} ms ({})",
                    started.elapsed().as_secs_f64() * 1e3,
                    if graph.is_hardware() {
                        "replayed as a graph"
                    } else {
                        "this backend has no graphs: replay re-runs the step"
                    }
                );
                graph
            });
            if !recorded {
                // Recording ran the step, which moved its inputs forward.
                refresh();
            }
            // SAFETY: every buffer the graph touched is alive for its whole life
            // (the session owns the state and the two input buffers next to the
            // graphs, the model owns the session, and `ensure_room` /
            // `take_session` drop every graph before they replace a buffer);
            // nothing else uses them concurrently (one sequence, one thread); and
            // the refreshes above were issued — and synced — on this thread's
            // stream before the replay. See `burn::tensor::Graph::replay`.
            // A step ahead writes the same row a step fed that token would, over
            // the same bucket, and the state is seeded again for the next
            // request.
            if runs_on && early.is_none() && graph.is_hardware() {
                early = EarlyRead::of(&lock(tokens), device);
            }
            let logits;
            let argmax = if let Some(early) = &early {
                let mut run = || {
                    REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // SAFETY: as above.
                    let _ = unsafe { graph.replay() };
                    early.queue()
                };
                let this = ahead.take().unwrap_or_else(&mut run);
                if past + 1 < len && past < last_fed {
                    ahead = Some(run());
                }
                logits = graph.output().clone();
                Some(this.wait().map_or_else(|e| panic!("{e}"), |id| u32::try_from(id).unwrap_or(u32::MAX)))
            } else {
                REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                logits = unsafe { graph.replay() }.clone();
                greedy.then(|| read_token(tokens))
            };
            // `len - 1` is where the fed position stops ([`feed_forward`]).
            fed = argmax.filter(|_| past + 1 < len).map(|id| (id, past + 1));
                crate::decode::StepOut { logits, argmax }
            });
            let e = match ran {
                Ok(out) => {
                    seen.push(ids[0]);
                    again = false;
                    return Some(out);
                }
                Err(e) => e,
            };
            assert!(left > 0 && short_of_memory(&e), "{e}");
            (ahead, early) = (None, None);
            drop_graphs(graphs, device);
            dynamic = None;
            *lock(kv) = model.static_state(1, initial_ctx(1, ceiling), device);
            let sent = StaticDecode::make_room_after_failure(model);
            crate::backend::return_memory(device);
            say_again(1, sent, &e);
            again = true;
        }
        unreachable!("the last try returns or panics")
    };
    let out = crate::decode::generate_loop_from(
        step,
        prompt_ids,
        start,
        piece,
        max_tokens,
        opts,
        |id| model.is_eos(id),
        on_token,
        constraint,
    )
    .await;
    park_session(model, session);
    out
}

/// The real-use one-sequence decode: the captured static step where it
/// applies (a model wholly on the accelerator whose static step auto kept,
/// see [`crate::onboard::static_step::tune`]), the ordinary path everywhere
/// else (the host keeps its fused kernels). What `mummu-serve` and the
/// benches run.
///
/// # Errors
///
/// Whatever the decode driver reports.
pub async fn generate_auto<M: StaticDecode + Sync>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &Device,
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    let req = DecodeRequest { prompt_ids, max_tokens, opts, device, mode: step_mode() };
    if crate::backend::is_flex(device) || !applies(model, &req) {
        return crate::models::generate_constrained(model, prompt_ids, max_tokens, opts, device, on_token, constraint)
            .await;
    }
    // A graph replays on the stream of the thread that recorded it, so the
    // whole generation stays on this thread. Boxed: the captured driver's
    // state would otherwise sit inline in every caller's future.
    on_this_thread(Box::pin(generate(model, req, on_token, constraint))).await
}

/// Greedy-decode several prompts together: one slot each, every decode step
/// one dispatch for all of them — a [`crate::batch::Batcher`] that admits
/// them all and steps until each has stopped.
///
/// Each slot decodes what it would alone: the batch shares weight reads and
/// dispatches, not state — the gate in `tests/real_capture.rs` (exact in
/// f32).
///
/// # Errors
///
/// A failed readback, a request past the model's trained context, the
/// dynamic mode, or a model that cannot take the static path as placed (see
/// [`StaticDecode::static_supported`]).
///
/// # Panics
///
/// When `prompts` is empty or a prompt is empty; the single-thread contract
/// of the module docs applies.
pub fn generate_batch_greedy<M: StaticDecode + Sync + 'static>(
    model: &M,
    prompts: &[&[u32]],
    max_tokens: usize,
    device: &Device,
    mode: StepMode,
) -> Result<Vec<Vec<u32>>, String> {
    use crate::batch::{Admission, Batcher, Event};
    assert!(!prompts.is_empty(), "generate_batch_greedy: no prompts");
    let mut batch = Batcher::new(model, device, prompts.len(), mode)
        .ok_or_else(|| "this model cannot take the static decode path as placed".to_owned())?;
    let greedy = SamplerOptions::greedy();
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut ids = Vec::with_capacity(prompts.len());
    let take = |out: &mut Vec<Vec<u32>>, ids: &[crate::batch::SeqId], id, event| {
        if let (Some(i), Event::Token(t)) = (ids.iter().position(|&s| s == id), event) {
            out[i].push(t);
        }
    };
    for prompt in prompts {
        if !batch.fits(prompt.len(), max_tokens) {
            return Err("the batch would not fit the model's context".to_owned());
        }
        let (id, events) = batch.admit(
            model,
            Admission {
                prompt_ids: prompt,
                max_tokens,
                opts: &greedy,
                constraint: None,
                cancel: None,
                reuse: None,
            },
        )?;
        ids.push(id);
        for e in events {
            take(&mut out, &ids, id, e);
        }
    }
    let mut events = Vec::new();
    while batch.active() > 0 {
        batch.step_into(model, &mut events)?;
        for &(id, e) in &events {
            take(&mut out, &ids, id, e);
        }
    }
    batch.release();
    Ok(out)
}

/// [`generate`] greedy to completion on this thread, for tests.
#[cfg(test)]
pub(crate) fn greedy_decode<M: StaticDecode + Sync>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    device: &Device,
    mode: StepMode,
) -> Vec<u32> {
    let opts = SamplerOptions::greedy();
    let req = DecodeRequest {
        prompt_ids,
        max_tokens,
        opts: &opts,
        device,
        mode,
    };
    pollster::block_on(generate(
        model,
        req,
        |_| std::ops::ControlFlow::Continue(()),
        None,
    ))
    .expect("decodes")
    .ids
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three modes decode the same tokens on the toy Qwen3 (CPU, where
    /// capture falls back to re-running the closure — the static step and
    /// the driver are what is under test here; the GPU legs are in
    /// `tests/real_capture.rs`).
    #[test]
    fn every_mode_decodes_the_same_tokens() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let prompt = [3u32, 14, 15, 9, 26];
        let runs: Vec<Vec<u32>> = [StepMode::Dynamic, StepMode::Static, StepMode::Captured]
            .into_iter()
            .map(|mode| greedy_decode(&model, &prompt, 12, &device, mode))
            .collect();
        assert_eq!(runs[0].len(), 12);
        assert_eq!(runs[0], runs[1], "static step");
        assert_eq!(runs[0], runs[2], "captured step");
    }

    /// A prompt carrying image rows prefills spliced, then decodes on the
    /// recorded step: the same tokens as the ordinary multimodal path.
    /// The rows here are two tokens' own embeddings standing in for a
    /// tower's, spliced over the placeholder positions.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_picture_prompt_decodes_on_the_recorded_step() {
        let device = if crate::backend::inventory().has_gpu() {
            crate::backend::gpu_device()
        } else {
            return;
        };
        let model = crate::onboard::toys::served(&device);
        let prompt = [3u32, 14, 15, 9, 26];
        let rows = crate::disk::token_rows(&model, &[40, 41], &device).reshape([2, model.width()]);
        let placed = [crate::vision::Placed { rows, at: 1 }];
        let opts = SamplerOptions::greedy();
        let req = DecodeRequest { prompt_ids: &prompt, max_tokens: 12, opts: &opts, device: &device, mode: StepMode::Captured };
        assert!(applies(&model, &req), "the toy takes the recorded step");
        let recorded = pollster::block_on(generate_placed(&model, req, &placed, |_| std::ops::ControlFlow::Continue(()), None))
            .expect("decodes")
            .ids;
        let ordinary = pollster::block_on(crate::models::generate_multimodal(
            &model,
            &crate::models::MultimodalPrompt { ids: &prompt, placed: &placed, max_tokens: 12, opts: &opts, device: &device },
            |_| std::ops::ControlFlow::Continue(()),
            None,
        ))
        .expect("decodes")
        .ids;
        assert_eq!(recorded.len(), 12);
        assert_eq!(recorded, ordinary, "spliced prefill, recorded decode");
    }

    /// Each slot of a batch decodes what it decodes alone — different
    /// prompts, different lengths, one dispatch per step.
    #[test]
    fn a_batch_decodes_each_slot_as_it_would_alone() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let prompts: [&[u32]; 3] = [&[3, 14, 15], &[9, 26, 5, 35, 8, 9, 7], &[1]];
        for mode in [StepMode::Static, StepMode::Captured] {
            let batch = generate_batch_greedy(&model, &prompts, 10, &device, mode).unwrap();
            for (p, got) in prompts.iter().zip(&batch) {
                let alone = greedy_decode(&model, p, 10, &device, StepMode::Dynamic);
                assert_eq!(got, &alone, "{mode:?}: slot for prompt {p:?}");
            }
        }
    }

    /// A generation that crosses a bucket boundary (256 keys) keeps decoding
    /// the same tokens: the step re-captures at the larger bucket.
    #[test]
    fn crossing_a_bucket_boundary_changes_nothing() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let prompt: Vec<u32> = (0..250).map(|i| (i * 7 + 3) % 64).collect();
        let dynamic = greedy_decode(&model, &prompt, 12, &device, StepMode::Dynamic);
        let captured = greedy_decode(&model, &prompt, 12, &device, StepMode::Captured);
        assert_eq!(dynamic, captured);
    }
}
