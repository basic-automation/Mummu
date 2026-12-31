//! LFM2's double-gated causal short-convolution ("LIV") operator:
//! `in_proj` → split B/C/x → `B*x` → causal depthwise conv1d → `C*conv` →
//! `out_proj`, with a rolling `K-1` state so decode steps cost O(K) instead
//! of re-forwarding the sequence. The decode path was verified algebraically
//! equivalent to the padded conv in laurelane (greedy parity vs Ollama).

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig1d};
use burn::tensor::{Device, Tensor};

/// Rolling decode state: the last `K-1` gated inputs `[b, d, K-1]`, `None`
/// until the first forward.
pub type ConvState = Option<Tensor<3>>;

/// Double-gated causal short conv (LFM2 "LIV" block). Field names mirror the
/// HF checkpoint (`in_proj`/`conv`/`out_proj`).
#[derive(Module, Debug)]
pub struct ShortConv {
    pub in_proj: Linear,
    pub conv: Conv1d,
    pub out_proj: Linear,
}

/// Shape config for [`ShortConv`].
#[derive(Debug, Clone)]
pub struct ShortConvConfig {
    pub hidden_size: usize,
    /// Conv kernel length `K` (LFM2's `conv_L_cache`).
    pub kernel_len: usize,
}

impl ShortConvConfig {
    /// Initialize the module (random weights; real weights come from import).
    ///
    /// # Panics
    ///
    /// Panics if `hidden_size` is 0 or `kernel_len` is below 2.
    #[must_use]
    pub fn init(&self, device: &Device) -> ShortConv {
        let (d, k) = (self.hidden_size, self.kernel_len);
        assert!(d >= 1, "ShortConv: hidden_size must be >= 1");
        assert!(
            k >= 2,
            "ShortConv: kernel_len must be >= 2 (a 1-tap conv is a no-op gate)"
        );
        ShortConv {
            in_proj: LinearConfig::new(d, 3 * d).with_bias(false).init(device),
            conv: Conv1dConfig::new(d, d, k)
                .with_groups(d)
                .with_padding(PaddingConfig1d::Explicit(k - 1, k - 1))
                .with_bias(false)
                .init(device),
            out_proj: LinearConfig::new(d, d).with_bias(false).init(device),
        }
    }
}

impl ShortConv {
    /// Cache-aware forward. `x` is `[b, t, d]`: the whole prompt at prefill,
    /// one token per decode step after. Rolls `state` forward either way.
    ///
    /// # Panics
    ///
    /// Panics if `kernel_len` is below 2 or `x` has no positions (`t == 0`).
    pub fn forward(&self, x: Tensor<3>, kernel_len: usize, state: &mut ConvState) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let kk = kernel_len;
        assert!(kk >= 2, "ShortConv forward: kernel_len must be >= 2");
        assert!(t >= 1, "ShortConv forward: need at least one position");
        debug_assert!(
            state.as_ref().is_none_or(|s| s.dims() == [b, d, kk - 1]),
            "ShortConv forward: stale state shape"
        );

        let bcx = super::linear(&self.in_proj, x); // [b, t, 3d]
        // The host's one-pass kernel, else the tensor expression.
        let y = crate::flex::elementwise::gated_conv(&bcx, &self.conv.weight.val(), state)
            .unwrap_or_else(|| self.gated_middle(bcx, kk, state));
        super::linear(&self.out_proj, y) // the one linear path: packed weights
    }

    /// `C * conv(B * X)` of `bcx [b, t, 3d]`, as tensor ops; `state` rolled.
    pub(crate) fn gated_middle(&self, bcx: Tensor<3>, kk: usize, state: &mut ConvState) -> Tensor<3> {
        let d = bcx.dims()[2] / 3;
        let bb = bcx.clone().narrow(2, 0, d);
        let cc = bcx.clone().narrow(2, d, d);
        let xx = bcx.narrow(2, 2 * d, d);
        let bx = bb.mul(xx).swap_dims(1, 2); // input gate, channel-major [b, d, t]
        let conv_out = causal_conv(&self.conv, bx, kk, state);
        cc.mul(conv_out.swap_dims(1, 2)) // output gate, [b, t, d]
    }

    /// One decode step over the first `k` rows of a fixed `[slots, d, K-1]`
    /// window (the static decode): `x` is `[k, 1, d]`. The window is written
    /// in place, so a captured step reads and rolls the same buffer on every
    /// replay. The same weighted sum as [`causal_conv`]'s decode branch.
    /// `around`: what stands around the layer.
    pub fn forward_static(&self, x: Tensor<3>, kernel_len: usize, window: &mut Tensor<3>, around: super::Around<'_>) -> Tensor<3> {
        let [k, t, d] = x.dims();
        assert_eq!(t, 1, "ShortConv::forward_static: one token per slot");
        let kk = kernel_len;
        let taps = self.conv.weight.val();
        let out = |y: Tensor<2>, plus| super::framed_gpu::linear(&self.out_proj, y, None, plus).reshape([k, 1, d]);
        if k == 1 && [x.dtype(), taps.dtype()] == [burn::tensor::DType::F32; 2] && super::framed_gpu::conv_fits(&self.in_proj, window) {
            // From the norm to the gated sum in one launch.
            let mut y = None;
            window.inplace(|w| {
                let (out, rolled) = super::framed_gpu::conv(&self.in_proj, x.reshape([1, d]), around.norm, w, taps);
                y = Some(out);
                rolled
            });
            return out(y.expect("the step ran"), around.plus);
        }
        let x = match around.norm {
            Some(n) => super::kquant_gpu::rms_norm(n, x),
            None => x,
        };
        let bcx = super::linear(&self.in_proj, x); // [k, 1, 3d]
        if bcx.dtype() == burn::tensor::DType::F32
            && taps.dtype() == burn::tensor::DType::F32
            && super::step_gpu::conv_supported(&window.device(), window.dtype())
        {
            // The same sum in one kernel, the window rolled in place.
            let mut y = None;
            window.inplace(|w| {
                let (out, rolled) = super::step_gpu::conv_step(bcx.reshape([k, 3 * d]), w, taps);
                y = Some(out);
                rolled
            });
            return out(y.expect("the step ran"), around.plus);
        }
        let bb = bcx.clone().narrow(2, 0, d);
        let cc = bcx.clone().narrow(2, d, d);
        let xx = bcx.narrow(2, 2 * d, d);
        let bx = bb.mul(xx).swap_dims(1, 2); // [k, d, 1]
        let full = Tensor::cat(vec![window.clone().narrow(0, 0, k).cast(bx.dtype()), bx], 2); // [k, d, K]
        let taps = taps.reshape([1, d, kk]);
        let conv_out = full.clone().mul(taps).sum_dim(2); // [k, d, 1]
        super::static_kv::overwrite(window, full.narrow(2, 1, kk - 1));
        out(cc.mul(conv_out.swap_dims(1, 2)).reshape([k, d]), around.plus)
    }
}

/// The depthwise causal conv over `x_cm` `[b, d, t]` (channel-major), with
/// the rolling window `state` (`[b, d, K-1]`, the last `K-1` inputs) rolled
/// forward by `t` columns. Returns `[b, d, t]`. `conv` must be the depthwise
/// `Conv1d` with `K-1` explicit padding on both sides (outputs `0..t` of the
/// padded conv are the causal alignment). Shared by [`ShortConv`] and the
/// Gated `DeltaNet`.
///
/// # Panics
///
/// Panics if `kernel_len` is below 2.
pub fn causal_conv(
    conv: &Conv1d,
    x_cm: Tensor<3>,
    kernel_len: usize,
    state: &mut ConvState,
) -> Tensor<3> {
    let kk = kernel_len;
    assert!(kk >= 2, "causal_conv: kernel_len must be >= 2");
    let [b, d, t] = x_cm.dims();
    let device = x_cm.device();
    // The shared conv, depthwise (taps `[d, 1, K]`); the burn module only
    // holds the checkpoint weight.
    let taps = conv.weight.val();
    let spec = ConvSpec::new(kk).with_groups(d);
    let conv_out = if t > 1 {
        state.as_ref().map_or_else(
            // Fresh prefill: the padded depthwise Conv1d gives the full
            // causal output.
            || conv1d(x_cm.clone(), taps.clone(), None, &spec.with_pad(Pad::Causal)),
            // Continuation (a later prefill chunk, or a prompt after
            // decode): the first K-1 positions' windows reach into the
            // cached span. Convolve [cached | new] and take the outputs
            // aligned to the new span — the uninterrupted conv exactly.
            // (The fresh-start branch used to take every continuation too,
            // convolving those positions against zero history — wrong at
            // every chunk boundary.)
            |prev| {
                let ext = Tensor::cat(vec![prev.clone(), x_cm.clone()], 2);
                conv1d(ext, taps.clone(), None, &spec)
            },
        )
    } else {
        // Decode: weighted sum over the last K inputs = [cached (K-1), new
        // (1)], equivalent to the padded conv at the new position.
        let window = state.as_ref().map_or_else(
            || {
                let pad = Tensor::<3>::zeros([b, d, kk - 1], &device);
                Tensor::cat(vec![pad, x_cm.clone()], 2)
            },
            |prev| Tensor::cat(vec![prev.clone(), x_cm.clone()], 2),
        );
        conv1d(window, taps, None, &spec) // [b, d, 1]
    };
    // Roll the state forward: keep the last (K-1) inputs.
    *state = Some({
        let combined = match state.take() {
            Some(prev) => Tensor::cat(vec![prev, x_cm], 2),
            None => x_cm,
        };
        let len = combined.dims()[2];
        if len >= kk - 1 {
            let tail = combined.narrow(2, len - (kk - 1), kk - 1);
            // A narrow is a view: kept as the state, it pinned the whole span's
            // `[b, d, t]` input — 42 MB per DeltaNet layer at a 1024-token
            // chunk, ~2 GiB across the 27B's 48 when every layer is on the
            // card, from the first prefill chunk until decode replaced it
            // (measured 2026-10-10). Every state a chat is kept in would too.
            if t > 1 {
                super::static_kv::own(tail)
            } else {
                tail
            }
        } else {
            let pad = Tensor::<3>::zeros([b, d, (kk - 1) - len], &device);
            Tensor::cat(vec![pad, combined], 2)
        }
    });
    conv_out
}

// ------------------------------------------------------------ general conv
//
// The one 1-D convolution every model's convs go through: any kernel,
// dilation, stride, padding (causal / centred / explicit) and grouping
// (depthwise included), with bias. It runs as K accumulated *shifted GEMMs*
// through the shared linear path ([`super::linear::project`]): tap `j` reads
// the padded input `dil * j` steps along, so no im2col matrix is ever built.
// A size-3 dense conv may instead run Winograd F(2,3) ([`run_winograd`]):
// four half-length products for two outputs, a third fewer multiplies,
// transforms on both sides. It is a raced arm, never a default
// (`conv-winograd`, [`crate::flex::switches::winograd_knob`]): setting 0
// is the direct form below, and the judge scores the transform's rounding
// on the model's own sample before the arm can be picked. Float only —
// in int8 the transform error grows, so [`Conv`]'s int8 backend is
// untouched — and depthwise convs stay direct (no product to save).
// A transposed conv is lowered to an exact polyphase form: `stride` sub-convs
// over the *un-dilated* input, fused into one conv with `stride × co` output
// channels that a reshape interleaves. Weight-norm and batch-norm fold into
// the weights at load ([`fold_weight_norm`], [`fold_batch_norm`]). Int8
// ([`crate::flex::conv_i8`]) is a property of [`Conv`]: an
// [`crate::auto::QuantSite`] that calibrates and swaps in the int8 host
// kernel where it applies.

/// Padding of a 1-D conv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    /// All `dil * (k - 1)` on the left: output `i` sees inputs `..=i`.
    Causal,
    /// Centred (PyTorch `"same"`): the odd step goes on the right.
    Same,
    /// `(left, right)` zeros.
    Explicit(usize, usize),
}

/// Shape of a 1-D conv (everything but the channel counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvSpec {
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
    pub pad: Pad,
}

impl ConvSpec {
    /// Kernel `k`, stride 1, dilation 1, one group, no padding.
    #[must_use]
    pub const fn new(kernel: usize) -> Self {
        Self { kernel, stride: 1, dilation: 1, groups: 1, pad: Pad::Explicit(0, 0) }
    }
    #[must_use]
    pub const fn with_stride(mut self, s: usize) -> Self {
        self.stride = s;
        self
    }
    #[must_use]
    pub const fn with_dilation(mut self, d: usize) -> Self {
        self.dilation = d;
        self
    }
    #[must_use]
    pub const fn with_groups(mut self, g: usize) -> Self {
        self.groups = g;
        self
    }
    #[must_use]
    pub const fn with_pad(mut self, p: Pad) -> Self {
        self.pad = p;
        self
    }
    /// Input steps one output reads: `dil * (k - 1) + 1`.
    #[must_use]
    pub const fn span(&self) -> usize {
        self.dilation * (self.kernel - 1) + 1
    }
    /// `(left, right)` padding.
    #[must_use]
    pub const fn pads(&self) -> (usize, usize) {
        let total = self.span() - 1;
        match self.pad {
            Pad::Causal => (total, 0),
            Pad::Same => (total / 2, total - total / 2),
            Pad::Explicit(l, r) => (l, r),
        }
    }
    /// Output length for `t` input steps.
    #[must_use]
    pub const fn out_len(&self, t: usize) -> usize {
        let (l, r) = self.pads();
        out_len(t + l + r, self.span(), self.stride)
    }
}

const fn out_len(padded: usize, span: usize, stride: usize) -> usize {
    if padded < span { 0 } else { (padded - span) / stride + 1 }
}

/// Weight-norm (`g * v / ||v||`, norm over every dim but 0 — PyTorch's
/// default) folded into `v` in place; `v` holds `g.len()` equal rows.
///
/// # Panics
/// `v` is not `g.len()` rows.
pub fn fold_weight_norm(g: &[f32], v: &mut [f32]) {
    assert!(!g.is_empty() && v.len() % g.len() == 0, "weight-norm: {} rows of {}", g.len(), v.len());
    let per = v.len() / g.len();
    for (row, gr) in v.chunks_mut(per).zip(g) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let k = gr / norm;
        row.iter_mut().for_each(|x| *x *= k);
    }
}

/// An inference-mode batch-norm after a conv, folded into its weight
/// (`[co, ..]` rows) and bias: `w' = w·γ/√(σ²+ε)`, `b' = (b-μ)·γ/√(σ²+ε) + β`.
/// Returns the folded bias.
///
/// # Panics
/// Shapes disagree.
#[must_use]
pub fn fold_batch_norm(
    w: &mut [f32],
    bias: Option<&[f32]>,
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> Vec<f32> {
    let co = gamma.len();
    assert!(
        co > 0 && w.len() % co == 0 && [beta.len(), mean.len(), var.len()] == [co; 3],
        "batch-norm shapes"
    );
    let per = w.len() / co;
    (0..co)
        .map(|o| {
            let k = gamma[o] / (var[o] + eps).sqrt();
            w[o * per..(o + 1) * per].iter_mut().for_each(|x| *x *= k);
            (bias.map_or(0.0, |b| b[o]) - mean[o]).mul_add(k, beta[o])
        })
        .collect()
}

/// Prepared taps of a conv.
enum Taps {
    /// One input channel per group: tap `j` is a `[1, co, 1]` column (`mult`
    /// = outputs per input channel; the input is repeated that many times).
    Depthwise { taps: Vec<Tensor<3>>, mult: usize },
    /// `[ci/g, co/g]` matrices, index `g * k + j`. `wino` is the same
    /// weights under Winograd F(2,3)'s `G` (index `g * 4 + i`), prepared
    /// beside the taps when `k == 3` so a forward never transforms
    /// weights; it costs a third again of the tap memory.
    Dense { taps: Vec<Tensor<2>>, groups: usize, wino: Option<Vec<Tensor<2>>> },
}

impl Taps {
    /// From a PyTorch-layout weight `[co, ci/g, k]`.
    fn of(w: &Tensor<3>, groups: usize) -> Self {
        let [co, cig, k] = w.dims();
        assert!(groups >= 1 && co % groups == 0, "conv: {co} outputs in {groups} groups");
        let cog = co / groups;
        if cig == 1 {
            let taps = (0..k).map(|j| w.clone().narrow(2, j, 1).reshape([1, co, 1])).collect();
            return Self::Depthwise { taps, mult: cog };
        }
        let mut taps = Vec::with_capacity(groups * k);
        for g in 0..groups {
            let wg = w.clone().narrow(0, g * cog, cog);
            for j in 0..k {
                taps.push(wg.clone().narrow(2, j, 1).reshape([cog, cig]).transpose());
            }
        }
        // G·g for g = (w0, w1, w2): (w0, (w0+w1+w2)/2, (w0-w1+w2)/2, w2).
        let wino = (k == 3).then(|| {
            (0..groups)
                .flat_map(|g| {
                    let (w0, w1, w2) = (&taps[g * 3], &taps[g * 3 + 1], &taps[g * 3 + 2]);
                    [
                        w0.clone(),
                        (w0.clone() + w1.clone() + w2.clone()).mul_scalar(0.5),
                        (w0.clone().sub(w1.clone()) + w2.clone()).mul_scalar(0.5),
                        w2.clone(),
                    ]
                })
                .collect()
        });
        Self::Dense { taps, groups, wino }
    }

    /// Every tap in a buffer of its own (row-major), so each forward
    /// multiplies a contiguous matrix.
    fn materialised(self) -> Self {
        fn own<const D: usize>(t: Tensor<D>) -> Tensor<D> {
            let (device, dtype) = (t.device(), t.dtype());
            Tensor::<D>::from_data(t.into_data(), (&device, dtype))
        }
        match self {
            Self::Depthwise { taps, mult } => Self::Depthwise { taps: taps.into_iter().map(own).collect(), mult },
            Self::Dense { taps, groups, wino } => Self::Dense {
                taps: taps.into_iter().map(own).collect(),
                groups,
                wino: wino.map(|w| w.into_iter().map(own).collect()),
            },
        }
    }
}

/// Reads a conv's PyTorch-layout weight again from where it was loaded.
pub type Reload = std::sync::Arc<dyn Fn() -> Result<Tensor<3>, String> + Send + Sync>;

/// The float taps of a conv and all of its shallow copies. While the conv
/// runs in int8 nothing reads them, so they can be let go
/// ([`crate::auto::QuantSite::settle`]) if their file can give them back.
struct Floats {
    /// The taps, and how many times they were let go: a load that started
    /// before a `let_go` must not put them back after it.
    kept: std::sync::RwLock<(u64, Option<std::sync::Arc<Taps>>)>,
    reload: Option<Reload>,
    groups: usize,
    depthwise: bool,
}

impl Floats {
    fn new(w: &Tensor<3>, groups: usize, reload: Option<Reload>) -> std::sync::Arc<Self> {
        let taps = Taps::of(w, groups).materialised();
        let depthwise = matches!(taps, Taps::Depthwise { .. });
        std::sync::Arc::new(Self { kept: std::sync::RwLock::new((0, Some(std::sync::Arc::new(taps)))), reload, groups, depthwise })
    }

    /// Not read before something asks.
    fn unread(cig: usize, groups: usize, reload: Reload) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { kept: std::sync::RwLock::new((0, None)), reload: Some(reload), groups, depthwise: cig == 1 })
    }

    fn held(&self) -> Option<std::sync::Arc<Taps>> {
        self.kept.read().unwrap_or_else(std::sync::PoisonError::into_inner).1.clone()
    }

    fn from_file(&self) -> Tensor<3> {
        let load = self.reload.as_ref().expect("only taps that can be read again are let go");
        load().unwrap_or_else(|e| panic!("a conv's weights cannot be read: {e}"))
    }

    fn load(&self) -> std::sync::Arc<Taps> {
        std::sync::Arc::new(Taps::of(&self.from_file(), self.groups).materialised())
    }

    /// The taps for one look: read again if they were let go, not kept.
    fn read(&self) -> std::sync::Arc<Taps> {
        self.held().unwrap_or_else(|| self.load())
    }

    /// The taps, to run with: once read they stay. Read outside the lock:
    /// reading them back dequantizes, which is split among the pool's
    /// threads, and one that waits there may take up a chunk that needs
    /// these same taps — held across that, the lock is the freeze of
    /// 2026-12-25 (`Site::materialized`). Two that read at once waste the
    /// work, no more; a `let_go` during the read still wins.
    fn get(&self) -> std::sync::Arc<Taps> {
        let (epoch, held) = {
            let kept = self.kept.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            (kept.0, kept.1.clone())
        };
        if let Some(t) = held {
            return t;
        }
        let taps = self.load();
        let mut kept = self.kept.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        if kept.0 == epoch && kept.1.is_none() {
            kept.1 = Some(std::sync::Arc::clone(&taps));
        }
        kept.1.clone().unwrap_or(taps)
    }

    fn let_go(&self) {
        if self.reload.is_some() {
            let mut kept = self.kept.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            kept.0 += 1;
            kept.1 = None;
        }
    }
}

/// `x` with `l` / `r` zeros along `dim`.
fn pad_dim(x: Tensor<3>, dim: usize, l: usize, r: usize) -> Tensor<3> {
    if l == 0 && r == 0 {
        return x;
    }
    let (device, dtype) = (x.device(), x.dtype());
    let zeros = |n: usize| {
        let mut shape = x.dims();
        shape[dim] = n;
        Tensor::<3>::zeros(shape, (&device, dtype))
    };
    let mut parts = Vec::with_capacity(3);
    if l > 0 {
        parts.push(zeros(l));
    }
    let tail = (r > 0).then(|| zeros(r));
    parts.push(x);
    parts.extend(tail);
    Tensor::cat(parts, dim)
}

/// `x [b, c, t]` → `[b, t, c]`, fit to be multiplied. On an accelerator a
/// transposed view keeps rows of `t` values in memory. The backend's tuner
/// may pick a matrix kernel that copies rows by 16 bytes, which then refuses
/// rows that do not fill them (cubecl 0.11.0-pre.3; Kokoro on CUDA,
/// 2026-12-24). A `t` that does not fill 16 bytes is laid out anew.
pub(crate) fn time_major(x: Tensor<3>) -> Tensor<3> {
    let [b, c, t] = x.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let y = x.swap_dims(1, 2);
    if crate::backend::is_flex(&device) || t * dtype.size() % 16 == 0 {
        return y;
    }
    // A concatenation is the one view-free copy every backend makes.
    Tensor::cat(vec![y, Tensor::<3>::zeros([b, 1, c], (&device, dtype))], 1).narrow(1, 0, t)
}

/// The shifted-GEMM conv: `x [b, ci, t]` → `[b, co, n]`, padded `(l, r)`.
fn run(x: Tensor<3>, taps: &Taps, bias: Option<&Tensor<1>>, spec: &ConvSpec, (l, r): (usize, usize)) -> Tensor<3> {
    let [b, ci, t] = x.dims();
    let (s, dil, k) = (spec.stride, spec.dilation, spec.kernel);
    let padded = t + l + r;
    let n = out_len(padded, spec.span(), s);
    assert!(n > 0, "conv: input of {t} steps (+{l}/{r} pad) shorter than the kernel span {}", spec.span());
    // Round up to a multiple of the stride so tap rows come out of a reshape.
    let tp = padded.div_ceil(s) * s;
    let y = match taps {
        Taps::Depthwise { taps, mult } => {
            let co = ci * mult;
            let x = if *mult > 1 {
                x.unsqueeze_dim::<4>(2).repeat_dim(2, *mult).reshape([b, co, t])
            } else {
                x
            };
            let xp = pad_dim(x, 2, l, r + tp - padded);
            let mut acc: Option<Tensor<3>> = None;
            for (j, w) in taps.iter().enumerate() {
                let o = j * dil;
                let xs = if s == 1 {
                    xp.clone().narrow(2, o, n)
                } else {
                    xp.clone().reshape([b * co, tp / s, s]).narrow(1, o / s, n).narrow(2, o % s, 1).reshape([b, co, n])
                };
                let term = xs.mul(w.clone());
                acc = Some(match acc {
                    Some(a) => a + term,
                    None => term,
                });
            }
            acc.expect("kernel >= 1")
        }
        Taps::Dense { taps, groups, wino } => {
            if let Some(wino) = wino.as_ref().filter(|_| winograd_applies(spec, ci / groups, taps[0].dims()[1], n)) {
                run_winograd(x, wino, *groups, (l, r), n)
            } else {
            let cig = ci / groups;
            // Time-major, padded: tap j's rows are a contiguous run.
            let xp = pad_dim(time_major(x), 1, l, r + tp - padded);
            let ys: Vec<Tensor<3>> = (0..b)
                .map(|bi| {
                    let xb = xp.clone().narrow(0, bi, 1).reshape([tp / s, s * ci]);
                    let parts: Vec<Tensor<2>> = (0..*groups)
                        .map(|g| {
                            let mut acc: Option<Tensor<2>> = None;
                            for j in 0..k {
                                let o = j * dil;
                                let rows = xb.clone().narrow(0, o / s, n);
                                let rows = if s == 1 && *groups == 1 {
                                    rows
                                } else {
                                    rows.narrow(1, (o % s) * ci + g * cig, cig)
                                };
                                let term = super::linear::project(rows, taps[g * k + j].clone());
                                acc = Some(match acc {
                                    Some(a) => a + term,
                                    None => term,
                                });
                            }
                            acc.expect("kernel >= 1")
                        })
                        .collect();
                    let y = if parts.len() == 1 {
                        parts.into_iter().next().expect("one group")
                    } else {
                        Tensor::cat(parts, 1)
                    };
                    y.swap_dims(0, 1).unsqueeze_dim::<3>(0)
                })
                .collect();
            if ys.len() == 1 { ys.into_iter().next().expect("one batch") } else { Tensor::cat(ys, 0) }
            }
        }
    };
    match bias {
        Some(bv) => {
            let co = y.dims()[1];
            y + bv.clone().reshape([1, co, 1])
        }
        None => y,
    }
}

/// May this conv take the Winograd arm: the shape F(2,3) fits (dense
/// size-3, stride and dilation 1), the running model's judged pick says
/// so, and the products are wide enough that the multiplies saved
/// (`2·ci·co` a tile) outweigh the transform adds (`4·ci + 4·co` a tile)
/// twice over. The race decides per model; this gate only keeps shapes
/// the arithmetic cannot pay for on the direct form.
fn winograd_applies(spec: &ConvSpec, cig: usize, cog: usize, n: usize) -> bool {
    spec.kernel == 3 && spec.stride == 1 && spec.dilation == 1 && n >= 2 && cig * cog > 4 * (cig + cog) && crate::flex::switches::winograd_on()
}

/// Winograd F(2,3): `x [b, ci, t]` → `[b, co, n]` (no bias; the caller
/// adds it), padded `(l, r)`, `wino` the `G`-transformed weights of
/// [`Taps::Dense`] (index `g * 4 + i`). Tiles of two outputs read four
/// inputs `d`; `Bᵀd = (d0-d2, d1+d2, d2-d1, d1-d3)`, the four products
/// `m` come back through `Aᵀm = (m0+m1+m2, m1-m2-m3)`. An odd `n` pads
/// one extra zero input and drops the last output.
fn run_winograd(x: Tensor<3>, wino: &[Tensor<2>], groups: usize, (l, r): (usize, usize), n: usize) -> Tensor<3> {
    let [b, ci, t] = x.dims();
    let cig = ci / groups;
    let m = n.div_ceil(2);
    // Exactly the 2m+2 rows the tiles read (one past the padded input
    // when n is odd).
    let xp = pad_dim(time_major(x), 1, l, r + (2 * m + 2).saturating_sub(t + l + r));
    let ys: Vec<Tensor<3>> = (0..b)
        .map(|bi| {
            let xb = xp.clone().narrow(0, bi, 1).reshape([m + 1, 2, ci]);
            let even = xb.clone().narrow(1, 0, 1).reshape([m + 1, ci]);
            let odd = xb.narrow(1, 1, 1).reshape([m + 1, ci]);
            let (e0, e1) = (even.clone().narrow(0, 0, m), even.narrow(0, 1, m));
            let (o0, o1) = (odd.clone().narrow(0, 0, m), odd.narrow(0, 1, m));
            let v = [e0.sub(e1.clone()), o0.clone() + e1.clone(), e1.sub(o0.clone()), o0.sub(o1)];
            let parts: Vec<Tensor<2>> = (0..groups)
                .map(|g| {
                    let p: Vec<Tensor<2>> = (0..4)
                        .map(|i| {
                            let rows = if groups == 1 { v[i].clone() } else { v[i].clone().narrow(1, g * cig, cig) };
                            super::linear::project(rows, wino[g * 4 + i].clone())
                        })
                        .collect();
                    let cog = p[0].dims()[1];
                    let y0 = p[0].clone() + p[1].clone() + p[2].clone();
                    let y1 = p[1].clone().sub(p[2].clone()).sub(p[3].clone());
                    Tensor::cat(vec![y0.reshape([m, 1, cog]), y1.reshape([m, 1, cog])], 1).reshape([2 * m, cog]).narrow(0, 0, n)
                })
                .collect();
            let y = if parts.len() == 1 { parts.into_iter().next().expect("one group") } else { Tensor::cat(parts, 1) };
            y.swap_dims(0, 1).unsqueeze_dim::<3>(0)
        })
        .collect();
    if ys.len() == 1 { ys.into_iter().next().expect("one batch") } else { Tensor::cat(ys, 0) }
}

/// One-off conv over a PyTorch-layout weight `w [co, ci/g, k]`: `x [b, ci, t]`
/// → `[b, co, spec.out_len(t)]`. Hot layers hold a [`Conv`] instead (taps
/// prepared once).
///
/// # Panics
/// Shapes disagree with `spec`, or the padded input is shorter than the span.
pub fn conv1d(x: Tensor<3>, w: Tensor<3>, bias: Option<Tensor<1>>, spec: &ConvSpec) -> Tensor<3> {
    assert_eq!(w.dims()[2], spec.kernel, "conv1d: weight taps vs spec");
    assert_eq!(x.dims()[1], w.dims()[1] * spec.groups, "conv1d: input channels");
    run(x, &Taps::of(&w, spec.groups), bias.as_ref(), spec, spec.pads())
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}")).expect("conv readback")
}

/// A conv layer: [`ConvSpec`] + prepared taps + bias, with an optional int8
/// backend ([`crate::flex::conv_i8::QConv1d`] — stride 1, one group,
/// symmetric padding) switched on through [`crate::auto::QuantSite`].
pub struct Conv {
    spec: ConvSpec,
    ci: usize,
    co: usize,
    taps: std::sync::Arc<Floats>,
    bias: Option<Tensor<1>>,
    int8: Option<std::sync::Arc<crate::flex::conv_i8::QConv1d>>,
    /// While calibrating: running per-input-channel `max |x|`.
    calib: Option<std::sync::Mutex<Vec<f32>>>,
    /// Calibrated per-input-channel `max |x|` (kept for export).
    amax: Option<Vec<f32>>,
}

/// SmoothQuant migration strength of the int8 backend.
pub const SMOOTH_ALPHA: f32 = 0.5;

impl Conv {
    /// From a PyTorch-layout weight `[co, ci/g, k]` (weight-norm / batch-norm
    /// already folded) and bias `[co]`.
    ///
    /// # Panics
    /// The weight disagrees with `spec`.
    #[must_use]
    pub fn new(w: Tensor<3>, bias: Option<Tensor<1>>, spec: ConvSpec) -> Self {
        let [co, cig, k] = w.dims();
        assert_eq!(k, spec.kernel, "Conv: weight taps vs spec");
        Self {
            spec,
            ci: cig * spec.groups,
            co,
            taps: Floats::new(&w, spec.groups, None),
            bias,
            int8: None,
            calib: None,
            amax: None,
        }
    }

    /// `reload` reads the same weight again: the float copy can then be let
    /// go while the conv runs in int8.
    #[must_use]
    pub fn with_reload(mut self, reload: Reload) -> Self {
        if let Some(f) = std::sync::Arc::get_mut(&mut self.taps) {
            f.reload = Some(reload);
        }
        self
    }

    /// A conv of weight `[co, ci/g, k]` that `reload` reads once something
    /// asks: one that goes straight to int8 never holds its floats beside
    /// the other layers'. [`crate::auto::QuantSite::settle`] reads those of
    /// one that stays in full precision.
    #[must_use]
    pub fn unread([co, cig]: [usize; 2], bias: Option<Tensor<1>>, spec: ConvSpec, reload: Reload) -> Self {
        Self { spec, ci: cig * spec.groups, co, taps: Floats::unread(cig, spec.groups, reload), bias, int8: None, calib: None, amax: None }
    }

    /// Are the float weights in memory?
    #[must_use]
    pub fn holds_floats(&self) -> bool {
        self.taps.held().is_some()
    }

    #[must_use]
    pub const fn spec(&self) -> &ConvSpec {
        &self.spec
    }

    /// `[b, ci, t]` → `[b, co, spec.out_len(t)]`.
    ///
    /// # Panics
    /// The input is shorter than the kernel span.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        if let Some(m) = &self.calib {
            let [_, ci, t] = x.dims();
            let h = host(x.clone());
            let mut m = m.lock().expect("calib lock");
            for (row, v) in h.chunks(t).enumerate() {
                let c = row % ci;
                m[c] = v.iter().fold(m[c], |a, v| a.max(v.abs()));
            }
        }
        if let Some(q) = &self.int8 {
            let (device, dtype) = (x.device(), x.dtype());
            let [b, ci, t] = x.dims();
            let n = q.out_len(t);
            let h = host(x);
            let y: Vec<f32> = h.chunks(ci * t).flat_map(|xb| q.forward(xb, t)).collect();
            return Tensor::<1>::from_data(burn::tensor::TensorData::new(y, [b * self.co * n]), (&device, dtype))
                .reshape([b, self.co, n]);
        }
        run(x, &self.taps.get(), self.bias.as_ref(), &self.spec, self.spec.pads())
    }

    /// Float forward path, ignoring any attached int8 weights (used when a
    /// stack falls back to float because another conv or stack lacks int8).
    #[must_use]
    pub fn forward_float(&self, x: Tensor<3>) -> Tensor<3> {
        if let Some(m) = &self.calib {
            let [_, ci, t] = x.dims();
            let h = host(x.clone());
            let mut m = m.lock().expect("calib lock");
            for (row, v) in h.chunks(t).enumerate() {
                let c = row % ci;
                m[c] = v.iter().fold(m[c], |a, v| a.max(v.abs()));
            }
        }
        run(x, &self.taps.get(), self.bias.as_ref(), &self.spec, self.spec.pads())
    }

    /// A copy sharing the weights (tensors are reference counted).
    pub(crate) fn shallow(&self) -> Self {
        Self {
            spec: self.spec,
            ci: self.ci,
            co: self.co,
            taps: std::sync::Arc::clone(&self.taps),
            bias: self.bias.clone(),
            int8: self.int8.clone(),
            calib: None,
            amax: None,
        }
    }

    /// Output channel `ranges` only (ascending, disjoint), concatenated:
    /// `[b, ci, t]` → `[b, Σ len, n]`. The grouped executor of a subset of
    /// the layer's experts: ONE kernel call over the layer's own weights
    /// (views, no copies kept), every output channel the same arithmetic as
    /// in [`Self::forward`] — the same bits on the processor; on a card the
    /// narrower product tiles differently, so a channel agrees with the
    /// whole layer's only to rounding. Grouped convs take whole groups.
    ///
    /// # Panics
    /// A range splits a group (grouped convs) or an int8 lane group.
    pub fn forward_channels(&self, x: Tensor<3>, ranges: &[std::ops::Range<usize>]) -> Tensor<3> {
        let sel: usize = ranges.iter().map(std::ops::Range::len).sum();
        if ranges.len() == 1 && ranges[0] == (0..self.co) {
            return self.forward(x);
        }
        let [b, ci, t] = x.dims();
        let (device, dtype) = (x.device(), x.dtype());
        if let Some(q) = &self.int8 {
            use crate::flex::conv_i8::{CHUNK, LANE, Plan};
            let mut mask = 0u64;
            for r in ranges {
                assert!(r.start % LANE == 0 && (r.end % LANE == 0 || r.end == self.co), "int8 channels: whole lane groups");
                for g in r.start / LANE..r.end.div_ceil(LANE) {
                    mask |= 1 << g;
                }
            }
            let (n, cop) = (q.out_len(t), q.co_padded());
            let masks = vec![mask; n.div_ceil(CHUNK)];
            let plan = Plan { out_groups: Some(&masks), out_group: LANE, ..Plan::default() };
            let h = host(x);
            let mut v = Vec::with_capacity(b * sel * n);
            for xb in h.chunks(ci * t) {
                let (xq, xs) = q.quantise_tm(t, |step, row| {
                    for (c, val) in row.iter_mut().enumerate().take(ci) {
                        *val = xb[c * t + step];
                    }
                });
                let mut y = vec![0.0f32; n * cop];
                let _ = q.conv_plan(&xq, &xs, t, &mut y, false, &plan);
                for c in ranges.iter().flat_map(Clone::clone) {
                    v.extend((0..n).map(|s| y[s * cop + c]));
                }
            }
            return Tensor::<1>::from_data(burn::tensor::TensorData::new(v, [b * sel * n]), (&device, dtype)).reshape([b, sel, n]);
        }
        let cat = |parts: Vec<Tensor<3>>, dim: usize| if parts.len() == 1 { parts.into_iter().next().expect("one") } else { Tensor::cat(parts, dim) };
        let bias = self.bias.as_ref().map(|bv| {
            let p: Vec<Tensor<1>> = ranges.iter().map(|r| bv.clone().narrow(0, r.start, r.len())).collect();
            if p.len() == 1 { p.into_iter().next().expect("one") } else { Tensor::cat(p, 0) }
        });
        let g = self.spec.groups;
        let cog = self.co / g;
        match &*self.taps.get() {
            Taps::Depthwise { taps, mult } => {
                // Per channel: elementwise, so a subset is the same math.
                let inputs: Vec<Tensor<3>> = ranges
                    .iter()
                    .map(|r| {
                        let (c0, c1) = (r.start / mult, (r.end - 1) / mult + 1);
                        let xi = x.clone().narrow(1, c0, c1 - c0);
                        let xi = if *mult > 1 { xi.unsqueeze_dim::<4>(2).repeat_dim(2, *mult).reshape([b, (c1 - c0) * mult, t]) } else { xi };
                        xi.narrow(1, r.start - c0 * mult, r.len())
                    })
                    .collect();
                let sub = Taps::Depthwise {
                    taps: taps.iter().map(|w| cat(ranges.iter().map(|r| w.clone().narrow(1, r.start, r.len())).collect(), 1)).collect(),
                    mult: 1,
                };
                run(cat(inputs, 1), &sub, bias.as_ref(), &self.spec.with_groups(sel), self.spec.pads())
            }
            Taps::Dense { taps, groups, wino } if *groups > 1 => {
                let k = self.spec.kernel;
                let cig = ci / groups;
                let mut gs = Vec::new();
                for r in ranges {
                    assert!(r.start % cog == 0 && r.end % cog == 0, "grouped conv channels: whole groups");
                    gs.extend(r.start / cog..r.end / cog);
                }
                let sub = Taps::Dense {
                    taps: gs.iter().flat_map(|&gi| taps[gi * k..(gi + 1) * k].iter().cloned()).collect(),
                    groups: gs.len(),
                    wino: wino.as_ref().map(|w| gs.iter().flat_map(|&gi| w[gi * 4..(gi + 1) * 4].iter().cloned()).collect()),
                };
                let xi = cat(gs.iter().map(|&gi| x.clone().narrow(1, gi * cig, cig)).collect(), 1);
                run(xi, &sub, bias.as_ref(), &self.spec.with_groups(gs.len()), self.spec.pads())
            }
            Taps::Dense { taps, wino, .. } => {
                let cols = |w: &Tensor<2>| {
                    let p: Vec<Tensor<2>> = ranges.iter().map(|r| w.clone().narrow(1, r.start, r.len())).collect();
                    if p.len() == 1 { p.into_iter().next().expect("one") } else { Tensor::cat(p, 1) }
                };
                let sub = Taps::Dense {
                    taps: taps.iter().map(cols).collect(),
                    groups: 1,
                    wino: wino.as_ref().map(|w| w.iter().map(cols).collect()),
                };
                run(x, &sub, bias.as_ref(), &self.spec, self.spec.pads())
            }
        }
    }

    /// Input / output channels.
    #[must_use]
    pub const fn channels(&self) -> (usize, usize) {
        (self.ci, self.co)
    }

    /// The PyTorch-layout weight `[co, ci/g, k]` as a tensor.
    #[must_use]
    pub fn weight(&self) -> Tensor<3> {
        let taps = self.taps.read();
        let (device, dtype) = match &*taps {
            Taps::Depthwise { taps, .. } => (taps[0].device(), taps[0].dtype()),
            Taps::Dense { taps, .. } => (taps[0].device(), taps[0].dtype()),
        };
        let cig = self.ci / self.spec.groups;
        Tensor::<1>::from_data(
            burn::tensor::TensorData::new(self.host_of(&taps), [self.co * cig * self.spec.kernel]),
            (&device, dtype),
        )
        .reshape([self.co, cig, self.spec.kernel])
    }

    /// The bias `[co]`.
    #[must_use]
    pub fn bias(&self) -> Option<Tensor<1>> {
        self.bias.clone()
    }

    /// Calibrated per-input-channel `max |x|`, if any.
    #[must_use]
    pub fn amax(&self) -> Option<&[f32]> {
        self.amax.as_deref()
    }

    /// Replace weight `[co, ci/g, k]` and bias (same shape); drops the int8
    /// form (re-quantise through [`crate::auto::QuantSite`]).
    ///
    /// # Panics
    /// The weight's shape differs.
    pub fn set_weights(&mut self, w: Tensor<3>, bias: Option<Tensor<1>>) {
        assert_eq!(w.dims(), [self.co, self.ci / self.spec.groups, self.spec.kernel], "Conv::set_weights shape");
        self.taps = Floats::new(&w, self.spec.groups, None);
        self.bias = bias;
        self.int8 = None;
    }

    /// The int8 kernel, once quantised.
    #[must_use]
    pub fn int8(&self) -> Option<&crate::flex::conv_i8::QConv1d> {
        self.int8.as_deref()
    }

    /// The int8 kernel, shared (its experts hold it too).
    #[must_use]
    pub fn int8_shared(&self) -> Option<std::sync::Arc<crate::flex::conv_i8::QConv1d>> {
        self.int8.clone()
    }

    /// The PyTorch-layout weight `[co, ci/g, k]` on the host.
    fn weight_host(&self) -> Vec<f32> {
        match self.taps.held() {
            Some(t) => self.host_of(&t),
            None => host(self.taps.from_file()),
        }
    }

    fn host_of(&self, taps: &Taps) -> Vec<f32> {
        let (co, k) = (self.co, self.spec.kernel);
        match taps {
            Taps::Depthwise { taps, .. } => {
                let cols: Vec<Vec<f32>> = taps.iter().map(|t| host(t.clone())).collect();
                (0..co * k).map(|i| cols[i % k][i / k]).collect()
            }
            Taps::Dense { taps, groups, .. } => {
                let (cig, cog) = (self.ci / groups, co / groups);
                let mats: Vec<Vec<f32>> = taps.iter().map(|t| host(t.clone())).collect();
                let mut w = vec![0.0; co * cig * k];
                for o in 0..co {
                    let (g, ol) = (o / cog, o % cog);
                    for c in 0..cig {
                        for j in 0..k {
                            w[(o * cig + c) * k + j] = mats[g * k + j][c * cog + ol];
                        }
                    }
                }
                w
            }
        }
    }

    /// Whether the int8 backend covers this conv (stride 1, one group,
    /// symmetric padding).
    #[must_use]
    pub fn int8_capable(&self) -> bool {
        let (l, r) = self.spec.pads();
        self.spec.stride == 1 && self.spec.groups == 1 && l == r && !self.taps.depthwise
    }

    fn set_int8(&mut self) {
        self.int8 = None;
        if let Some(m) = self.calib.take() {
            self.amax = Some(m.into_inner().expect("calib lock"));
        }
        if !self.int8_capable() {
            return;
        }
        let (co, ci, k) = (self.co, self.ci, self.spec.kernel);
        let w = self.weight_host();
        let b = self.bias.clone().map(host);
        let (dil, pad) = (self.spec.dilation, self.spec.pads().0);
        self.int8 = Some(std::sync::Arc::new(match &self.amax {
            Some(a) if a.iter().any(|v| *v > 0.0) => {
                crate::flex::conv_i8::QConv1d::new_smoothed(&w, b.as_deref(), co, ci, k, dil, pad, a, SMOOTH_ALPHA)
            }
            _ => crate::flex::conv_i8::QConv1d::new(&w, b.as_deref(), co, ci, k, dil, pad),
        }));
    }
}

impl crate::auto::QuantSite for Conv {
    fn begin_calibration(&mut self) {
        self.calib = Some(std::sync::Mutex::new(vec![0.0; self.ci]));
    }

    fn quantise(&mut self, amax: Option<Vec<f32>>) -> Result<(), String> {
        if amax.is_some() {
            self.amax = amax;
        }
        self.set_int8();
        Ok(())
    }

    fn quantise_packed(&mut self, amax: Option<Vec<f32>>, key: Option<&str>) -> Result<(), String> {
        if amax.is_some() {
            self.amax = amax;
        }
        // The packed layout from a past load of these weights: reading it
        // back is the whole saving (rebuilding it is ~1.15 s of a Kokoro
        // load). It is only taken when its shape is this conv's; the key
        // already names the weights file and site, and the form carries a
        // checksum, so a stale or torn file falls through to a rebuild.
        // The layout depends on the calibration it was smoothed with, so
        // the key does too: a retune rebuilds instead of reading stale.
        let key = key.map(|key| {
            let amax: Vec<u8> = self.amax.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            format!("{key}-{:016x}", crate::known::stable_hash(&[&amax]))
        });
        if self.int8_capable()
            && let Some(key) = &key
            && let Some(q) = crate::persist::read_bytes(key).and_then(|b| crate::flex::conv_i8::QConv1d::decode(&b))
            && q.shape() == (self.co, self.ci, self.spec.kernel, self.spec.dilation, self.spec.pads().0)
        {
            if let Some(m) = self.calib.take() {
                self.amax = Some(m.into_inner().expect("calib lock"));
            }
            self.int8 = Some(std::sync::Arc::new(q));
            return Ok(());
        }
        self.set_int8();
        // After a fresh calibration the amax only exists now; key the
        // stored form by the calibration actually used.
        let key = key.map(|key| {
            let amax: Vec<u8> = self.amax.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            let base = key.rsplit_once('-').map_or(key.as_str(), |(b, _)| b);
            format!("{base}-{:016x}", crate::known::stable_hash(&[&amax]))
        });
        if let (Some(key), Some(q)) = (&key, &self.int8) {
            crate::persist::write_bytes(key, &q.encode());
        }
        Ok(())
    }

    fn calibration(&self) -> Option<Vec<f32>> {
        self.amax.clone()
    }

    fn fits(&self, amax: &[f32]) -> bool {
        amax.len() == self.channels().0 && amax.iter().all(|a| a.is_finite() && *a >= 0.0)
    }

    fn release(&mut self) {
        self.int8 = None;
    }

    fn settle(&mut self) {
        if self.int8.is_some() {
            self.taps.let_go();
        } else {
            drop(self.taps.get());
        }
    }
}

/// A transposed conv (`ConvTranspose1d`, dilation 1), lowered exactly to
/// polyphase form: output step `s·m + r` only meets taps `j ≡ r (mod s)`, so
/// the `s` phases are stride-1 convs over the input itself with `⌈k/s⌉`
/// (flipped) taps. They run as one [`Conv`] with output channel `o·s + r`; a
/// reshape interleaves them.
pub struct ConvT {
    inner: Conv,
    /// PyTorch-layout weight `[ci, co/g, k]` and bias, as loaded.
    w: Tensor<3>,
    b: Option<Tensor<1>>,
    groups: usize,
    co: usize,
    k: usize,
    stride: usize,
    pad: usize,
    out_pad: usize,
}

impl ConvT {
    /// From a PyTorch-layout weight `[ci, co/g, k]` and bias `[co]`.
    ///
    /// # Panics
    /// `ci` is not a multiple of `groups`, or `stride` is 0.
    #[must_use]
    pub fn new(w: Tensor<3>, bias: Option<Tensor<1>>, stride: usize, pad: usize, out_pad: usize, groups: usize) -> Self {
        let [ci, cog, k] = w.dims();
        assert!(
            stride >= 1 && groups >= 1 && ci % groups == 0,
            "ConvT: {ci} inputs, {groups} groups, stride {stride}"
        );
        let (s, cig, co) = (stride, ci / groups, cog * groups);
        let u = k.div_ceil(s);
        let (device, dtype) = (w.device(), w.dtype());
        let (w_orig, b_orig) = (w.clone(), bias.clone());
        let wt = host(w);
        // W'[o·s + r, c_local, v] = w[c, o_local, r + s·(u-1-v)].
        let mut wp = vec![0.0f32; co * s * cig * u];
        for o in 0..co {
            let (g, ol) = (o / cog, o % cog);
            for r in 0..s {
                for cl in 0..cig {
                    let c = g * cig + cl;
                    for v in 0..u {
                        let j = r + s * (u - 1 - v);
                        if j < k {
                            wp[((o * s + r) * cig + cl) * u + v] = wt[(c * cog + ol) * k + j];
                        }
                    }
                }
            }
        }
        let wp = Tensor::<3>::from_data(burn::tensor::TensorData::new(wp, [co * s, cig, u]), (&device, dtype));
        let bias = bias.map(|b| b.unsqueeze_dim::<2>(1).repeat_dim(1, s).reshape([co * s]));
        let inner = Conv::new(wp, bias, ConvSpec::new(u).with_groups(groups));
        Self { inner, w: w_orig, b: b_orig, groups, co, k, stride, pad, out_pad }
    }

    /// A copy sharing the weights (tensors are reference counted).
    pub(crate) fn shallow(&self) -> Self {
        Self {
            inner: self.inner.shallow(),
            w: self.w.clone(),
            b: self.b.clone(),
            groups: self.groups,
            co: self.co,
            k: self.k,
            stride: self.stride,
            pad: self.pad,
            out_pad: self.out_pad,
        }
    }

    /// Output length for `t` input steps (PyTorch's formula, dilation 1).
    #[must_use]
    pub const fn out_len(&self, t: usize) -> usize {
        (t - 1) * self.stride + self.k + self.out_pad - 2 * self.pad
    }

    /// The PyTorch-layout weight `[ci, co/g, k]`.
    #[must_use]
    pub fn weight(&self) -> Tensor<3> {
        self.w.clone()
    }

    /// The bias `[co]`.
    #[must_use]
    pub fn bias(&self) -> Option<Tensor<1>> {
        self.b.clone()
    }

    /// `(stride, pad, out_pad, groups)`.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize, usize, usize) {
        (self.stride, self.pad, self.out_pad, self.groups)
    }

    /// `[b, ci, t]` → `[b, co, out_len(t)]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_channels(x, &[0..self.co])
    }

    /// Output channel `ranges` only, concatenated (see
    /// [`Conv::forward_channels`]): the polyphase rows `o·s..(o+1)·s` of
    /// every selected channel `o`, in one call.
    pub fn forward_channels(&self, x: Tensor<3>, ranges: &[std::ops::Range<usize>]) -> Tensor<3> {
        let [b, _, t] = x.dims();
        let (s, u) = (self.stride, self.inner.spec.kernel);
        let len = self.out_len(t);
        let m = (self.pad + len).div_ceil(s);
        let sel: usize = ranges.iter().map(std::ops::Range::len).sum();
        let z = if sel == self.co {
            run(x, &self.inner.taps.get(), self.inner.bias.as_ref(), &self.inner.spec, (u - 1, m.saturating_sub(t)))
        } else {
            let inner: Vec<std::ops::Range<usize>> = ranges.iter().map(|r| r.start * s..r.end * s).collect();
            let x = pad_dim(x, 2, u - 1, m.saturating_sub(t));
            let spec = ConvSpec { pad: Pad::Explicit(0, 0), ..self.inner.spec };
            let sub = Conv { spec, ..self.inner.shallow() };
            sub.forward_channels(x, &inner)
        };
        let z = z.narrow(2, 0, m); // [b, sel·s, m]
        z.reshape([b, sel, s, m]).swap_dims(2, 3).reshape([b, sel, m * s]).narrow(2, self.pad, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    type Dev = burn::tensor::Device;

    const D: usize = 6;
    const K: usize = 3;

    fn conv(device: &Dev) -> ShortConv {
        ShortConvConfig {
            hidden_size: D,
            kernel_len: K,
        }
        .init(device)
    }

    fn input(t: usize, seed: f32, device: &Dev) -> Tensor<3> {
        let data: Vec<f32> = (0..t * D)
            .map(|i| ((mummu_num::f32_from_usize(i) + seed) * 0.9).cos())
            .collect();
        Tensor::<2>::from_data(TensorData::new(data, [t, D]), device).reshape([1, t, D])
    }

    /// The load-bearing invariant: prefill + one-token-at-a-time decode via
    /// the rolling state must equal one full prefill over the same tokens.
    #[test]
    fn rolling_state_decode_matches_full_prefill() {
        let device = crate::backend::cpu_device();
        let c = conv(&device);
        let x = input(7, 5.0, &device);

        // Reference: all 7 positions through the padded conv.
        let mut ref_state: ConvState = None;
        let full = c
            .forward(x.clone(), K, &mut ref_state)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Cached: prefill 4, then decode 5th..7th one at a time.
        let mut state: ConvState = None;
        let _ = c.forward(x.clone().narrow(1, 0, 4), K, &mut state);
        for pos in 4..7 {
            let out = c
                .forward(x.clone().narrow(1, pos, 1), K, &mut state)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let expect = &full[pos * D..(pos + 1) * D];
            for (i, (got, want)) in out.iter().zip(expect).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "pos {pos} elem {i}: cached {got} vs full {want}"
                );
            }
        }
    }

    /// Chunked prefill equivalence: feeding the prompt in t > 1 slices
    /// must reproduce the one-shot forward — the continuation branch reads
    /// the cached window, so a chunk boundary is invisible. (This is the
    /// test that would have caught the zero-history boundary bug.)
    #[test]
    fn chunked_prefill_matches_one_shot() {
        let device = crate::backend::cpu_device();
        let c = conv(&device);
        let x = input(9, 2.0, &device);

        let mut ref_state: ConvState = None;
        let full = c
            .forward(x.clone(), K, &mut ref_state)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Chunks of 4 + 3 + 2, all t > 1.
        let mut state: ConvState = None;
        let mut got = Vec::new();
        for (start, len) in [(0usize, 4usize), (4, 3), (7, 2)] {
            got.extend(
                c.forward(x.clone().narrow(1, start, len), K, &mut state)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
        }
        assert_eq!(got.len(), full.len());
        for (i, (g, f)) in got.iter().zip(&full).enumerate() {
            assert!((g - f).abs() < 1e-5, "elem {i}: chunked {g} vs full {f}");
        }
    }

    /// The conv is causal: a future token cannot change an earlier output.
    #[test]
    fn conv_is_causal() {
        let device = crate::backend::cpu_device();
        let c = conv(&device);
        let x1 = input(5, 1.0, &device);
        let x2 = Tensor::cat(vec![x1.clone().narrow(1, 0, 4), input(1, 77.0, &device)], 1);
        let mut s1: ConvState = None;
        let mut s2: ConvState = None;
        let o1 = c
            .forward(x1, K, &mut s1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let o2 = c
            .forward(x2, K, &mut s2)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for i in 0..4 * D {
            assert!((o1[i] - o2[i]).abs() < 1e-6, "past row changed at {i}");
        }
    }

    /// Decode from a fresh (None) state equals a length-1 prefill: the
    /// zero-pad seeding path.
    #[test]
    fn first_decode_step_seeds_state_like_prefill() {
        let device = crate::backend::cpu_device();
        let c = conv(&device);
        let x = input(1, 2.0, &device);

        let mut s_decode: ConvState = None;
        let via_decode = c
            .forward(x.clone(), K, &mut s_decode)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Same single token inside a longer prefill whose first position it is.
        let longer = Tensor::cat(vec![x, input(2, 50.0, &device)], 1);
        let mut s_pre: ConvState = None;
        let via_prefill = c
            .forward(longer, K, &mut s_pre)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        for i in 0..D {
            assert!(
                (via_decode[i] - via_prefill[i]).abs() < 1e-5,
                "elem {i}: decode {} vs prefill {}",
                via_decode[i],
                via_prefill[i]
            );
        }
        // State must exist and have the rolling shape after either path.
        assert_eq!(s_decode.unwrap().dims(), [1, D, K - 1]);
        assert_eq!(s_pre.unwrap().dims(), [1, D, K - 1]);
    }

    #[test]
    #[should_panic(expected = "kernel_len must be >= 2")]
    fn init_rejects_degenerate_kernel() {
        let device = crate::backend::cpu_device();
        let _ = ShortConvConfig {
            hidden_size: D,
            kernel_len: 1,
        }
        .init(&device);
    }
}

#[cfg(test)]
mod general_tests {
    use super::*;
    use burn::tensor::TensorData;

    fn rand(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                #[allow(clippy::cast_precision_loss)]
                let u = (s >> 40) as f32 / (1u64 << 24) as f32;
                2.0f32.mul_add(u, -1.0)
            })
            .collect()
    }

    fn t3(v: &[f32], shape: [usize; 3]) -> Tensor<3> {
        Tensor::<3>::from_data(TensorData::new(v.to_vec(), shape), &crate::backend::cpu_device())
    }

    fn t1(v: &[f32]) -> Tensor<1> {
        Tensor::<1>::from_data(TensorData::new(v.to_vec(), [v.len()]), &crate::backend::cpu_device())
    }

    fn vec3(t: Tensor<3>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}")).unwrap()
    }

    /// Direct definition, f64 accumulation: `x [b, ci, t]`, `w [co, ci/g, k]`.
    #[allow(clippy::too_many_arguments)]
    fn naive(x: &[f32], b: usize, ci: usize, t: usize, w: &[f32], co: usize, bias: &[f32], spec: &ConvSpec) -> Vec<f32> {
        let (k, g) = (spec.kernel, spec.groups);
        let (cig, cog) = (ci / g, co / g);
        let (l, _) = spec.pads();
        let n = spec.out_len(t);
        let mut y = vec![0.0f32; b * co * n];
        for bi in 0..b {
            for o in 0..co {
                for i in 0..n {
                    let mut acc = f64::from(bias[o]);
                    for cl in 0..cig {
                        let c = (o / cog) * cig + cl;
                        for j in 0..k {
                            let p = (i * spec.stride + j * spec.dilation).wrapping_sub(l);
                            if p < t {
                                acc += f64::from(x[(bi * ci + c) * t + p]) * f64::from(w[(o * cig + cl) * k + j]);
                            }
                        }
                    }
                    y[(bi * co + o) * n + i] = acc as f32;
                }
            }
        }
        y
    }

    /// Scatter definition of `ConvTranspose1d`: `w [ci, co/g, k]`.
    #[allow(clippy::too_many_arguments)]
    fn naive_t(
        x: &[f32],
        ci: usize,
        t: usize,
        w: &[f32],
        cog: usize,
        k: usize,
        bias: &[f32],
        (s, pad, out_pad, g): (usize, usize, usize, usize),
    ) -> Vec<f32> {
        let co = cog * g;
        let cig = ci / g;
        let len = (t - 1) * s + k + out_pad - 2 * pad;
        let mut y: Vec<f64> = (0..co * len).map(|i| f64::from(bias[i / len])).collect();
        for c in 0..ci {
            for ol in 0..cog {
                let o = (c / cig) * cog + ol;
                for i in 0..t {
                    for j in 0..k {
                        let p = (i * s + j).wrapping_sub(pad);
                        if p < len {
                            y[o * len + p] += f64::from(x[c * t + i]) * f64::from(w[(c * cog + ol) * k + j]);
                        }
                    }
                }
            }
        }
        y.into_iter().map(|v| v as f32).collect()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "{what} [{i}]: {g} vs {w}");
        }
    }

    #[test]
    fn conv_matches_naive_over_configs() {
        let mut seed = 1;
        for &k in &[1usize, 3, 7, 11] {
            for &dil in &[1usize, 3, 5] {
                for &stride in &[1usize, 2, 3] {
                    for &(ci, co, g) in &[(6usize, 4usize, 1usize), (6, 6, 6), (6, 12, 3), (4, 8, 4), (8, 6, 2)] {
                        for pad in [Pad::Causal, Pad::Same, Pad::Explicit(2, 1)] {
                            let spec = ConvSpec::new(k).with_dilation(dil).with_stride(stride).with_groups(g).with_pad(pad);
                            let (b, t) = (2, spec.span() + 9);
                            seed += 1;
                            let x = rand(b * ci * t, seed);
                            let w = rand(co * (ci / g) * k, seed + 1000);
                            let bias = rand(co, seed + 2000);
                            let want = naive(&x, b, ci, t, &w, co, &bias, &spec);
                            let tag = format!("k{k} d{dil} s{stride} ci{ci} co{co} g{g} {pad:?}");
                            let free = conv1d(t3(&x, [b, ci, t]), t3(&w, [co, ci / g, k]), Some(t1(&bias)), &spec);
                            assert_eq!(free.dims(), [b, co, spec.out_len(t)], "{tag}");
                            close(&vec3(free), &want, &tag);
                            let layer = Conv::new(t3(&w, [co, ci / g, k]), Some(t1(&bias)), spec);
                            close(&vec3(layer.forward(t3(&x, [b, ci, t]))), &want, &tag);
                        }
                    }
                }
            }
        }
    }

    /// Winograd F(2,3) is a raced arm: off by default, and where the
    /// pick turns it on it matches the definition to transform rounding
    /// (well above the 20 dB floor the roadmap item names), for odd and
    /// even lengths, every padding, grouped, and through channel subsets.
    /// Shapes it does not fit stay on the direct form bit for bit.
    #[test]
    fn winograd_matches_naive_where_it_applies() {
        let profile = std::sync::Arc::new(crate::flex::switches::Profile::default());
        let (_, set) = crate::flex::switches::winograd_knob(&profile);
        set(1);
        crate::flex::switches::scoped(Some(profile), || {
            assert!(crate::flex::switches::winograd_on());
            let mut seed = 400;
            for &(ci, co, g) in &[(32usize, 32usize, 1usize), (32, 48, 2), (64, 16, 1)] {
                for pad in [Pad::Causal, Pad::Same, Pad::Explicit(1, 1), Pad::Explicit(0, 0), Pad::Explicit(2, 0)] {
                    for t in [37usize, 38] {
                        seed += 1;
                        let spec = ConvSpec::new(3).with_groups(g).with_pad(pad);
                        let (b, x, w, bias) = (2, rand(2 * ci * t, seed), rand(co * (ci / g) * 3, seed + 100), rand(co, seed + 200));
                        let want = naive(&x, b, ci, t, &w, co, &bias, &spec);
                        let layer = Conv::new(t3(&w, [co, ci / g, 3]), Some(t1(&bias)), spec);
                        let got = vec3(layer.forward(t3(&x, [b, ci, t])));
                        let (mut sig, mut err) = (0f64, 0f64);
                        for (a, c) in got.iter().zip(&want) {
                            sig += f64::from(*c) * f64::from(*c);
                            err += f64::from(a - c) * f64::from(a - c);
                        }
                        let db = 10.0 * (sig / err.max(1e-30)).log10();
                        assert!(db > 30.0, "ci{ci} co{co} g{g} {pad:?} t{t}: {db:.1} dB");
                    }
                }
            }
            // A channel subset takes the same arm over its own columns.
            let (ci, co, t) = (32usize, 32usize, 37usize);
            let spec = ConvSpec::new(3).with_pad(Pad::Same);
            let (x, w, bias) = (rand(ci * t, 501), rand(co * ci * 3, 502), rand(co, 503));
            let want = naive(&x, 1, ci, t, &w, co, &bias, &spec);
            let layer = Conv::new(t3(&w, [co, ci, 3]), Some(t1(&bias)), spec);
            let got = vec3(layer.forward_channels(t3(&x, [1, ci, t]), &[0..16, 24..32]));
            let n = spec.out_len(t);
            let sliced: Vec<f32> = (0..16).chain(24..32).flat_map(|o| want[o * n..(o + 1) * n].iter().copied()).collect();
            close(&got, &sliced, "winograd channels");
            // Too small to pay, strided, dilated: direct, bit for bit.
            for (ci, co, spec) in [
                (8usize, 8usize, ConvSpec::new(3).with_pad(Pad::Same)),
                (32, 32, ConvSpec::new(3).with_stride(2).with_pad(Pad::Same)),
                (32, 32, ConvSpec::new(3).with_dilation(2).with_pad(Pad::Same)),
            ] {
                let (x, w) = (rand(ci * 37, 601), rand(co * ci * 3, 602));
                let layer = Conv::new(t3(&w, [co, ci, 3]), None, spec);
                let on = vec3(layer.forward(t3(&x, [1, ci, 37])));
                set(0);
                let off = vec3(layer.forward(t3(&x, [1, ci, 37])));
                set(1);
                assert_eq!(on, off, "ci{ci} {spec:?} stays direct");
            }
        });
        assert!(!crate::flex::switches::winograd_on(), "the pick does not leak");
    }

    /// Whatever matrix kernel the tuner picks must run every length, whether
    /// or not its rows fill 16 bytes (Kokoro crashed on CUDA at 161 frames,
    /// 2026-12-24).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_convs_run_every_length() {
        let (ci, co, k) = (256, 256, 3);
        let spec = ConvSpec::new(k).with_pad(Pad::Same);
        let w = t3(&rand(co * ci * k, 5), [co, ci, k]);
        let up = t3(&rand(ci * 64 * 10, 6), [ci, 64, 10]);
        let card = crate::backend::cuda_device();
        let (a, b) = (Conv::new(w.clone(), None, spec), Conv::new(w.to_device(&card), None, spec));
        let (ua, ub) = (ConvT::new(up.clone(), None, 5, 2, 1, 1), ConvT::new(up.to_device(&card), None, 5, 2, 1, 1));
        // The card may round both factors to 16 bits: half a unit in the last
        // place each, over ci·k products of mean size 1/4. Wrong rows are off by ~10.
        let limit = (ci * k) as f32 / 4.0 * 2.0 * 2.0f32.powi(-11);
        let close = |what: &str, t: usize, p: Tensor<3>, q: Tensor<3>| {
            assert_eq!(p.dims(), q.dims(), "{what}, {t} steps");
            let (p, q) = (vec3(p), vec3(q));
            let worst = p.iter().zip(&q).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
            let rms = (p.iter().zip(&q).map(|(p, q)| (p - q).powi(2)).sum::<f32>() / p.len() as f32).sqrt();
            eprintln!("{what}, {t} steps: worst error {worst:.2e}, rms {rms:.2e}");
            assert!(worst < limit, "{what}, {t} steps: off by {worst}, limit {limit}");
        };
        for t in [160, 161, 162, 163, 511, 512] {
            let x = t3(&rand(ci * t, t as u64), [1, ci, t]);
            let y = x.clone().to_device(&card);
            close("conv", t, a.forward(x.clone()), b.forward(y.clone()));
            close("transposed conv", t, ua.forward(x), ub.forward(y));
        }
        // The very shape that crashed: one tap, 514 to 1024 channels, 161 steps.
        let (ci, co, t) = (514, 1024, 161);
        let w = t3(&rand(co * ci, 7), [co, ci, 1]);
        let x = t3(&rand(ci * t, 8), [1, ci, t]);
        let (a, b) = (Conv::new(w.clone(), None, ConvSpec::new(1)), Conv::new(w.to_device(&card), None, ConvSpec::new(1)));
        close("one-tap conv", t, a.forward(x.clone()), b.forward(x.to_device(&card)));
    }

    #[test]
    fn conv_transpose_matches_naive_over_configs() {
        let mut seed = 77;
        // (k, stride, pad, out_pad, ci, cog, groups) — incl. Kokoro's
        // upsamplers (20/10/5, 12/6/3) and its depthwise pool (3/2/1/1).
        for &(k, s, pad, op, ci, cog, g) in &[
            (3usize, 2usize, 1usize, 1usize, 6usize, 1usize, 6usize),
            (20, 10, 5, 0, 4, 3, 1),
            (12, 6, 3, 0, 5, 2, 1),
            (4, 2, 1, 0, 4, 2, 2),
            (5, 3, 0, 2, 3, 3, 1),
            (7, 1, 3, 0, 4, 4, 1),
            (2, 4, 0, 0, 2, 3, 1),
        ] {
            for t in [1usize, 2, 9] {
                seed += 1;
                let co = cog * g;
                let x = rand(ci * t, seed);
                let w = rand(ci * cog * k, seed + 500);
                let bias = rand(co, seed + 900);
                let want = naive_t(&x, ci, t, &w, cog, k, &bias, (s, pad, op, g));
                let ct = ConvT::new(t3(&w, [ci, cog, k]), Some(t1(&bias)), s, pad, op, g);
                let got = ct.forward(t3(&x, [1, ci, t]));
                assert_eq!(got.dims(), [1, co, ct.out_len(t)]);
                close(&vec3(got), &want, &format!("convT k{k} s{s} p{pad} op{op} ci{ci} cog{cog} g{g} t{t}"));
            }
        }
    }

    #[test]
    fn folds_are_exact() {
        // Weight-norm: every row ends with norm |g|.
        let g = [2.0f32, -0.5];
        let mut v = rand(2 * 3 * 4, 9);
        fold_weight_norm(&g, &mut v);
        for (row, gr) in v.chunks(12).zip(g) {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - gr.abs()).abs() < 1e-5);
        }
        // Batch-norm: conv then BN == folded conv.
        let (ci, co, k, t) = (3, 4, 3, 10);
        let spec = ConvSpec::new(k).with_pad(Pad::Same);
        let x = rand(ci * t, 1);
        let mut w = rand(co * ci * k, 2);
        let bias = rand(co, 3);
        let (gamma, beta, mean) = (rand(co, 4), rand(co, 5), rand(co, 6));
        let var: Vec<f32> = rand(co, 7).iter().map(|v| v.abs() + 0.1).collect();
        let y = naive(&x, 1, ci, t, &w, co, &bias, &spec);
        let n = y.len() / co;
        let want: Vec<f32> =
            (0..y.len()).map(|i| (y[i] - mean[i / n]) * gamma[i / n] / (var[i / n] + 1e-5).sqrt() + beta[i / n]).collect();
        let b2 = fold_batch_norm(&mut w, Some(&bias), &gamma, &beta, &mean, &var, 1e-5);
        close(&naive(&x, 1, ci, t, &w, co, &b2, &spec), &want, "bn fold");
    }

    /// The old `causal_conv` math (burn's padded depthwise `Conv1d`, first
    /// `t` outputs) and the shared conv agree.
    #[test]
    fn causal_depthwise_matches_burn_conv() {
        let device = crate::backend::cpu_device();
        let (d, k, t) = (5, 4, 11);
        let c = burn::nn::conv::Conv1dConfig::new(d, d, k)
            .with_groups(d)
            .with_padding(burn::nn::PaddingConfig1d::Explicit(k - 1, k - 1))
            .with_bias(false)
            .init(&device);
        let x = t3(&rand(2 * d * t, 3), [2, d, t]);
        let old = vec3(c.forward(x.clone()).narrow(2, 0, t));
        let mut st: ConvState = None;
        close(&vec3(causal_conv(&c, x, k, &mut st)), &old, "causal");
    }

    /// Int8 is a property of the shared conv: calibrate, quantise, and the
    /// output stays near float; release returns the float path.
    /// Settled in int8, a conv and its experts' copies hold no floats; back
    /// in full precision they compute what they did.
    #[test]
    fn floats_leave_and_come_back() {
        use crate::auto::QuantSite;
        let w = t3(&rand(8 * 8 * 3, 5), [8, 8, 3]);
        let x = t3(&rand(8 * 40, 6), [1, 8, 40]);
        let spec = ConvSpec::new(3).with_pad(Pad::Same);
        let again = w.clone();
        let mut c = Conv::new(w.clone(), None, spec).with_reload(std::sync::Arc::new(move || Ok(again.clone())));
        let copy = c.shallow();
        let full = vec3(c.forward(x.clone()));
        c.settle();
        assert!(c.holds_floats(), "still used in full precision");
        c.quantise(None).unwrap();
        let int8 = vec3(c.forward(x.clone()));
        c.settle();
        assert!(!c.holds_floats() && !copy.holds_floats());
        assert_eq!(vec3(c.forward(x.clone())), int8);
        assert_eq!(vec3(c.weight()), vec3(w.clone()));
        assert!(!c.holds_floats(), "a look does not bring them back");
        c.quantise(None).unwrap();
        assert_eq!(vec3(c.forward(x.clone())), int8);
        c.release();
        assert_eq!(vec3(c.forward(x.clone())), full);
        assert!(copy.holds_floats());
        // One that was never read is the same conv, and settles either way.
        let again = w.clone();
        let mut c = Conv::unread([8, 8], None, spec, std::sync::Arc::new(move || Ok(again.clone())));
        assert!(!c.holds_floats() && c.int8_capable());
        c.quantise(None).unwrap();
        assert!(!c.holds_floats());
        assert_eq!(vec3(c.forward(x.clone())), int8);
        c.release();
        c.settle();
        assert!(c.holds_floats());
        assert_eq!(vec3(c.forward(x.clone())), full);
        // Without a way to read them again they stay.
        let mut c = Conv::new(w, None, spec);
        c.quantise(None).unwrap();
        c.settle();
        assert!(c.holds_floats());
    }

    /// Reading the taps back happens outside their lock: while one thread
    /// is stuck in the reload, `let_go` still answers, and the late load
    /// does not put the taps back after it (the lock-across-the-pool
    /// freeze shape, 2026-12-25).
    #[test]
    fn a_slow_reload_neither_blocks_nor_undoes_let_go() {
        let w = t3(&rand(8 * 8 * 3, 5), [8, 8, 3]);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release = std::sync::Mutex::new(release_rx);
        let floats = Floats::unread(8, 1, std::sync::Arc::new(move || {
            let _ = entered_tx.send(());
            let _ = release.lock().expect("release").recv();
            Ok(w.clone())
        }));
        let getting = {
            let floats = std::sync::Arc::clone(&floats);
            std::thread::spawn(move || floats.get())
        };
        entered_rx.recv_timeout(std::time::Duration::from_secs(20)).expect("the reload starts");
        // Neither waits for the reload.
        assert!(floats.held().is_none());
        floats.let_go();
        let _ = release_tx.send(());
        let taps = getting.join().expect("the load finishes");
        assert!(floats.held().is_none(), "let_go during the load wins");
        drop(taps);
    }

    #[test]
    fn int8_quant_site_round_trip() {
        use crate::auto::QuantSite;
        let (ci, co, k, t) = (40, 24, 7, 50);
        let spec = ConvSpec::new(k).with_dilation(3).with_pad(Pad::Same);
        let w = rand(co * ci * k, 11);
        let bias = rand(co, 12);
        let x = t3(&rand(ci * t, 13), [1, ci, t]);
        let mut c = Conv::new(t3(&w, [co, ci, k]), Some(t1(&bias)), spec);
        let f = vec3(c.forward(x.clone()));
        c.begin_calibration();
        let _ = c.forward(x.clone());
        c.quantise(None).unwrap();
        assert!(c.int8().is_some() && c.calibration().is_some_and(|a| a.len() == ci));
        let q = vec3(c.forward(x.clone()));
        let scale = f.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (a, b) in q.iter().zip(&f) {
            assert!((a - b).abs() < 0.03 * scale, "int8 {a} vs {b}");
        }
        c.release();
        close(&vec3(c.forward(x)), &f, "released");
        // Strided convs stay float.
        let mut s = Conv::new(t3(&w, [co, ci, k]), None, spec.with_stride(2));
        s.quantise(None).unwrap();
        assert!(s.int8().is_none());
    }

    #[test]
    fn packed_int8_is_read_back_not_rebuilt() {
        use crate::auto::QuantSite;
        let (ci, co, k, t) = (40, 24, 7, 50);
        let spec = ConvSpec::new(k).with_dilation(3).with_pad(Pad::Same);
        let w = rand(co * ci * k, 21);
        let x = t3(&rand(ci * t, 23), [1, ci, t]);
        let key = format!("packed-test-{}", std::process::id());
        crate::persist::remove(&key);
        let mut c = Conv::new(t3(&w, [co, ci, k]), None, spec);
        c.quantise_packed(None, Some(&key)).unwrap();
        let built = vec3(c.forward(x.clone()));
        assert!(crate::persist::read_bytes(&format!("{key}-{:016x}", crate::known::stable_hash(&[&[] as &[u8]]))).is_some(), "the packed form is kept");
        // A conv whose float weights differ answers with the packed form:
        // proof the layout came from disk, not a rebuild.
        let mut d = Conv::new(t3(&rand(co * ci * k, 99), [co, ci, k]), None, spec);
        d.quantise_packed(None, Some(&key)).unwrap();
        assert_eq!(vec3(d.forward(x.clone())), built);
        // A packed form of another shape is refused and rebuilt over.
        let mut e = Conv::new(t3(&rand(co * ci * 3, 31), [co, ci, 3]), None, ConvSpec::new(3).with_pad(Pad::Same));
        e.quantise_packed(None, Some(&key)).unwrap();
        assert_eq!(e.int8().map(|q| q.shape().2), Some(3));
        crate::persist::remove(&key);
    }
}
