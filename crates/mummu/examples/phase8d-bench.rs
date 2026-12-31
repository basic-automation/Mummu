//! Phase 8D Experiment 8.12 — Desktop (`deepthought`) 5-component runtime benchmark.
//!
//! Benchmarks all five Phase 8D runtime components and writes structured JSON +
//! Markdown summary reports to `bench/phase8-results/exp8_12_desktop.{json,md}`:
//!
//! 1. **Hardware break-even $S_{\min}$**: grouped ragged $2^a / 2^a + 2^b$ vs dense
//!    on CPU SIMD (`mummu::flex::ragged`) and GPU (`mummu::nn::ragged_gpu`) across
//!    sparsity $S \in \{0\%, 20\%, 35\%, 50\%, 65\%, 75\%\}$ for `d=1152, inter=6912`
//!    and `d=2048, inter=6144`.
//! 2. **Mode A vs Mode B split-35B execution** (`mummu::onboard::split_v2`):
//!    Mode A (`sync_cuts == 0`, bounded GPU scratch ring) vs Mode B (`handoff_count <= 1`,
//!    contiguous host segment / GPU prefill upload) across 35B split ratios and
//!    `ubatch ∈ {1, 8, 32, 64}`.
//! 3. **Self-drafting via $\mathcal{H}$** (`mummu::spec`, `mummu::onboard::mtp`):
//!    15%–25% active subset selection at 0 extra VRAM + verify-step throughput &
//!    acceptance speedup.
//! 4. **Sub-second consumer yield + elastic recovery & starting-state invariance**
//!    (`mummu::onboard::elastic_v2`): reaction latency (ms), recovery latency,
//!    zero KV/recurrent invalidations, and All-Off == All-On == Partial -> `A*`.
//! 5. **Cross-base Procrustes / low-rank `Bridge` capsule hot-mount**
//!    (`mummu::onboard::lora`): Procrustes (`d_A = d_B`) & low-rank (`d_A != d_B`)
//!    fitting latency, routing dot-product cosine preservation, and
//!    `RuntimeOverlayManager` / `OverlaySession` hot-mount & unmount latency.
//!
//! Usage:
//!   cargo run --release -p mummu --features convert --example phase8d-bench -- --device cuda
//!   cargo run --release -p mummu --features convert --example phase8d-bench -- --device cpu

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::tensor::{DType, Device, Tensor, TensorData, activation};
use mummu::capture_v2::{CaptureBackend, SharedStepArena, StepKey};
use mummu::flex::ragged::{
    RaggedCpuDispatch, RaggedExpertEntry, RaggedWeightFormat, SimdTier,
};
use mummu::nn::ragged_gpu::{RaggedDispatchTable as GpuDispatchTable, RaggedGpuOps};
use mummu::onboard::elastic_v2::{
    ElasticController, PressureAction, PressureThresholds, SystemTelemetry, TelemetrySampler,
    verify_starting_state_invariance,
};
use mummu::onboard::lora::{
    FittedBridge, RuntimeOverlayManager, encode_anchor_basis, extract_expert_capsule,
    fit_bridge_low_rank, fit_bridge_procrustes, synthesize_router_row,
};
use mummu::onboard::mtp::UnifiedDraftBuilder;
use mummu::onboard::skip_switch::Level;
use mummu::onboard::split_v2::{
    DiscreteRouterDemand, ExpertPrefetchTarget, GpuScratchRing, HiddenBlockDemand,
    ModeAPrefetchPlanner, ModeBStepPlan, PinnedStagingPool, RouteBlock, SplitMode,
    SplitModeSelector, plan_mode_b_step,
};
use mummu::onboard::unified_cache::{EvictionBoundary, ExpertKey, UnifiedExpertCache};
use mummu::spec::{
    DRAFT_VERIFY_ROWS, DomainHint, Mode, SelfDraftConfig, SelfDrafter, SparseDraftSubset,
};
use mummu_format::{
    ActivationKind, AdaptiveBlock, AlignmentAnchor, CouplingHint, CurveFamily, CurveMissEntry,
    CurveSection, ExpertWidth, FORMAT_VERSION, GraphTopology, Manifest, MummuFile, MummuWriter,
    Op, OverlayMode, Precision, RouteRate, RouterPrototype, RouterSpec, StateSpec, SubMoE,
    TensorEntry, TensorRole, TokenizerBlock, AdjustLevel,
};
use serde::Serialize;
use sysinfo::System;

const SPARSITIES: &[f64] = &[0.0, 0.20, 0.35, 0.50, 0.65, 0.75];
const SHAPES: &[(&str, usize, usize)] = &[
    ("gemma3_1b_ffn", 1152, 6912),
    ("qwen35_2b_ffn", 2048, 6144),
];

#[derive(Debug, Clone)]
struct CliArgs {
    device: String,
    out_dir: PathBuf,
    iters: usize,
    warmup: usize,
}

fn parse_args() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut device = if cfg!(feature = "cuda") {
        String::from("cuda")
    } else {
        String::from("cpu")
    };
    let mut out_dir = PathBuf::from("bench/phase8-results");
    let mut iters = 15usize;
    let mut warmup = 3usize;

    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--device" => {
                i += 1;
                device = raw
                    .get(i)
                    .ok_or("--device requires cpu|cuda|wgpu")?
                    .clone();
            }
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(raw.get(i).ok_or("--out requires a directory path")?);
            }
            "--iters" => {
                i += 1;
                iters = raw
                    .get(i)
                    .ok_or("--iters requires a positive integer")?
                    .parse::<usize>()
                    .map_err(|_| "--iters must be a positive integer")?
                    .max(1);
            }
            "--warmup" => {
                i += 1;
                warmup = raw
                    .get(i)
                    .ok_or("--warmup requires a non-negative integer")?
                    .parse::<usize>()
                    .map_err(|_| "--warmup must be an integer")?;
            }
            "-h" | "--help" => {
                println!(
                    "Phase 8D Exp 8.12 desktop benchmark\n\
                     Options:\n  \
                     --device <cpu|cuda|wgpu>  GPU/CPU backend (default: cuda if built with cuda)\n  \
                     --out <dir>               Output directory (default: bench/phase8-results)\n  \
                     --iters <n>               Timed iterations per point (default: 15)\n  \
                     --warmup <n>              Warmup iterations per point (default: 3)"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(CliArgs {
        device,
        out_dir,
        iters,
        warmup,
    })
}

fn resolve_device(name: &str) -> Result<(Device, String), String> {
    match name.to_ascii_lowercase().as_str() {
        "cpu" => Ok((mummu::backend::cpu_device(), "cpu".into())),
        "wgpu" => Ok((mummu::backend::wgpu_device(), "wgpu".into())),
        #[cfg(feature = "cuda")]
        "cuda" => Ok((mummu::backend::cuda_device(), "cuda".into())),
        #[cfg(not(feature = "cuda"))]
        "cuda" => Err("CUDA requested, but crate was built without the `cuda` feature".into()),
        other => Err(format!("--device must be cpu, cuda, or wgpu, got '{other}'")),
    }
}

fn median_ms(samples_ms: &mut [f64]) -> f64 {
    if samples_ms.is_empty() {
        return 0.0;
    }
    samples_ms.sort_by(f64::total_cmp);
    let mid = samples_ms.len() / 2;
    if samples_ms.len().is_multiple_of(2) {
        0.5 * (samples_ms[mid - 1] + samples_ms[mid])
    } else {
        samples_ms[mid]
    }
}

fn percentile_ms(samples_ms: &mut [f64], p: f64) -> f64 {
    if samples_ms.is_empty() {
        return 0.0;
    }
    samples_ms.sort_by(f64::total_cmp);
    let idx = ((samples_ms.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    samples_ms[idx.min(samples_ms.len() - 1)]
}

// ---------------------------------------------------------------------------
// Report structs
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct HostInfo {
    hostname: String,
    timestamp_unix: u64,
    cpu_brand: String,
    cpu_logical_cores: usize,
    ram_total_gib: f64,
    ram_available_gib: f64,
    cpu_simd_tier: String,
    requested_device: String,
    nvml_available: bool,
    gpu_vram_total_gib: Option<f64>,
    gpu_vram_free_gib: Option<f64>,
    gpu_temp_celsius: Option<f32>,
}

#[derive(Debug, Serialize)]
struct SparsityPoint {
    sparsity_pct: f64,
    active_units: usize,
    total_units: usize,
    active_experts: usize,
    total_experts: usize,
    latency_ms: f64,
    dense_equiv_gflops: f64,
    active_gflops: f64,
    speedup_vs_dense: f64,
}

#[derive(Debug, Serialize)]
struct ShapeBreakEven {
    shape_name: String,
    backend: String,
    format: String,
    d_model: usize,
    inter_dim: usize,
    dense_ms: f64,
    s_min_empirical_pct: Option<f64>,
    s_min_interpolated_pct: Option<f64>,
    points: Vec<SparsityPoint>,
}

#[derive(Debug, Serialize)]
struct Component1Report {
    cpu_simd_tier: String,
    gpu_device: Option<String>,
    cpu_results: Vec<ShapeBreakEven>,
    gpu_results: Vec<ShapeBreakEven>,
}

#[derive(Debug, Serialize)]
struct SplitEvalPoint {
    vram_resident_ratio: f64,
    cold_layers: usize,
    ubatch: usize,
    mode_a_sync_cuts: usize,
    mode_a_dma_ops: usize,
    mode_a_dma_mib: f64,
    mode_a_plan_us: f64,
    mode_a_ring_wraps: u64,
    mode_b_kind: String,
    mode_b_handoff_count: usize,
    mode_b_plan_us: f64,
    predicted_mode_a_us: f64,
    predicted_mode_b_us: f64,
    selected_mode: String,
    gpu_prefill_upload: bool,
}

#[derive(Debug, Serialize)]
struct Component2Report {
    model_layers: usize,
    total_model_gib: f64,
    pcie_gbps: f64,
    dram_gbps: f64,
    ring_slots: usize,
    ring_total_mib: f64,
    optimal_transition_ubatch_by_ratio: BTreeMap<String, usize>,
    points: Vec<SplitEvalPoint>,
}

#[derive(Debug, Serialize)]
struct SelfDraftFractionRow {
    target_fraction: f32,
    actual_fraction: f32,
    draft_experts: usize,
    verify_experts: usize,
    miss_threshold: f32,
    extra_vram_bytes: u64,
    select_us: f64,
    draft_1tok_ms: f64,
    plain_1tok_ms: f64,
    draft_to_plain_ratio: f64,
}

#[derive(Debug, Serialize)]
struct VerifySweepRow {
    verify_rows: usize,
    draft_tokens: usize,
    verify_ms: f64,
    verify_to_plain_ratio: f64,
    net_speedup_alpha_065: f64,
    net_speedup_alpha_075: f64,
    net_speedup_alpha_085: f64,
}

#[derive(Debug, Serialize)]
struct Component3Report {
    total_experts: usize,
    d_model: usize,
    inter_dim: usize,
    extra_vram_bytes: u64,
    verify_3tok_step_ratio: Option<f64>,
    meets_3tok_target: Option<bool>,
    best_verify_rows_alpha_075: Option<(usize, f64)>,
    fractions: Vec<SelfDraftFractionRow>,
    verify_sweep: Vec<VerifySweepRow>,
}

#[derive(Debug, Serialize)]
struct InvarianceBudgetCheck {
    budget_fraction: f64,
    budget_mib: f64,
    converged_active_count: usize,
    invariance_holds: bool,
    check_ms: f64,
}

#[derive(Debug, Serialize)]
struct Component4Report {
    total_experts: usize,
    stateful_experts: usize,
    yield_median_ms: f64,
    yield_p95_ms: f64,
    yield_max_ms: f64,
    sub_second_yield_pass: bool,
    sub_5ms_yield_pass: bool,
    shed_experts_count: usize,
    freed_mib: f64,
    recovery_react_ms: f64,
    recovery_bg_join_ms: f64,
    recovered_experts_count: usize,
    kv_cache_invalidations: u64,
    recurrent_cache_invalidations: u64,
    all_invariance_checks_passed: bool,
    invariance_checks: Vec<InvarianceBudgetCheck>,
}

#[derive(Debug, Serialize)]
struct BridgeFitBench {
    kind: String,
    host_dim: usize,
    capsule_dim: usize,
    rank: Option<usize>,
    n_probes: usize,
    fit_ms: f64,
    in_residual_error: f32,
    out_residual_error: Option<f32>,
    router_dot_cosine_mean: f64,
    router_dot_cosine_min: f64,
}

#[derive(Debug, Serialize)]
struct Component5Report {
    procrustes_results: Vec<BridgeFitBench>,
    low_rank_results: Vec<BridgeFitBench>,
    hot_mount_median_us: f64,
    hot_unmount_median_us: f64,
    auto_bridge_mount_median_us: f64,
    resolve_zero_copy_median_us: f64,
    hot_mount_iters: usize,
}

#[derive(Debug, Serialize)]
struct Phase8dReport {
    experiment: String,
    host: HostInfo,
    component1_ragged_breakeven: Component1Report,
    component2_split_35b: Component2Report,
    component3_self_draft: Component3Report,
    component4_elastic_yield: Component4Report,
    component5_bridge_hotmount: Component5Report,
}

// ---------------------------------------------------------------------------
// Deterministic pseudo-random helper
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }
}

fn build_ragged_widths(inter_dim: usize) -> Vec<ExpertWidth> {
    // Mixed exact 2^a and 2^a + 2^b widths (mean 192: 128, 192, 256, 192).
    let pattern = [128usize, 192, 256, 192];
    let mut widths = Vec::new();
    let mut remaining = inter_dim;
    let mut idx = 0usize;
    while remaining > 0 {
        let candidate = pattern[idx % pattern.len()].min(remaining);
        if let Ok(ew) = ExpertWidth::new(candidate) {
            widths.push(ew);
            remaining -= candidate;
        } else {
            // Fallback to largest power of two <= remaining.
            let p2 = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
            widths.push(ExpertWidth::new(p2).expect("power of two is valid ExpertWidth"));
            remaining -= p2;
        }
        idx += 1;
    }
    widths
}

fn select_active_indices(n_experts: usize, sparsity: f64) -> Vec<usize> {
    let keep = (((n_experts as f64) * (1.0 - sparsity)).round() as usize).clamp(1, n_experts);
    // Strided selection to exercise realistic non-contiguous indirect dispatch.
    if keep == n_experts {
        return (0..n_experts).collect();
    }
    let mut out = Vec::with_capacity(keep);
    for i in 0..keep {
        let idx = (i * n_experts) / keep;
        out.push(idx);
    }
    out
}

fn compute_break_even(points: &[SparsityPoint]) -> (Option<f64>, Option<f64>) {
    // Skip S = 0.0 (speedup == 1.0 by definition) and find first S > 0 where speedup >= 1.0.
    let mut first_win: Option<usize> = None;
    for (idx, p) in points.iter().enumerate() {
        if p.sparsity_pct > 0.0 && p.speedup_vs_dense >= 1.0 {
            first_win = Some(idx);
            break;
        }
    }
    let Some(win_idx) = first_win else {
        return (None, None);
    };
    let empirical = points[win_idx].sparsity_pct;
    let interpolated = if win_idx > 1 {
        let prev = &points[win_idx - 1];
        let curr = &points[win_idx];
        if prev.speedup_vs_dense < 1.0 && curr.speedup_vs_dense > prev.speedup_vs_dense {
            let t = (1.0 - prev.speedup_vs_dense) / (curr.speedup_vs_dense - prev.speedup_vs_dense);
            Some(prev.sparsity_pct + t * (curr.sparsity_pct - prev.sparsity_pct))
        } else {
            Some(empirical)
        }
    } else {
        Some(empirical)
    };
    (Some(empirical), interpolated)
}

// ---------------------------------------------------------------------------
// Component 1: Hardware break-even S_min (CPU SIMD + GPU ragged vs dense)
// ---------------------------------------------------------------------------

fn run_component1(
    device: &Device,
    device_label: &str,
    iters: usize,
    warmup: usize,
) -> Result<Component1Report, String> {
    let cpu_dispatch = RaggedCpuDispatch::new();
    let simd_tier = format!("{:?}", cpu_dispatch.tier);
    println!("[1/5] Benchmarking ragged 2^a/2^a+2^b break-even S_min (CPU={simd_tier}, GPU={device_label})...");

    let mut cpu_results = Vec::new();
    let mut gpu_results = Vec::new();

    for &(shape_name, d_model, inter_dim) in SHAPES {
        let widths = build_ragged_widths(inter_dim);
        let n_experts = widths.len();
        let mut rng = Lcg::new(0x8D12_0001 ^ (d_model as u64) ^ ((inter_dim as u64) << 16));

        // 1a. CPU SIMD Q4_0 ragged SwiGLU
        let format = RaggedWeightFormat::Q4_0;
        let row_bytes = format.row_bytes(d_model);
        let x: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 0.25).collect();
        let gate_f32: Vec<f32> = (0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect();
        let up_f32: Vec<f32> = (0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect();
        let down_f32: Vec<f32> = (0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect();

        let gate_slab = format.encode_matrix(&gate_f32, inter_dim, d_model);
        let up_slab = format.encode_matrix(&up_f32, inter_dim, d_model);
        let down_slab = format.encode_matrix(&down_f32, inter_dim, d_model);

        let mut offsets = Vec::with_capacity(n_experts);
        let mut row_cursor = 0usize;
        for w in &widths {
            offsets.push(row_cursor * row_bytes);
            row_cursor += w.get();
        }

        // Dense baseline: single contiguous 100%-active slab.
        let dense_entries: Vec<RaggedExpertEntry> = (0..n_experts)
            .map(|e| RaggedExpertEntry::new(e as u32, offsets[e], widths[e], 1.0))
            .collect();
        let mut out = vec![0.0f32; d_model];
        for _ in 0..warmup {
            cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &dense_entries, &mut out);
        }
        let mut dense_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &dense_entries, &mut out);
            dense_samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let dense_ms = median_ms(&mut dense_samples);
        let dense_flops = 6.0 * (d_model as f64) * (inter_dim as f64);

        let mut cpu_points = Vec::with_capacity(SPARSITIES.len());
        for &s in SPARSITIES {
            let active_ids = select_active_indices(n_experts, s);
            let entries: Vec<RaggedExpertEntry> = active_ids
                .iter()
                .map(|&e| RaggedExpertEntry::new(e as u32, offsets[e], widths[e], 1.0))
                .collect();
            let active_units: usize = entries.iter().map(RaggedExpertEntry::width).sum();
            for _ in 0..warmup {
                cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &entries, &mut out);
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &entries, &mut out);
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(&mut samples);
            let active_flops = 6.0 * (d_model as f64) * (active_units as f64);
            let speedup = if ms > 0.0 { dense_ms / ms } else { 0.0 };
            cpu_points.push(SparsityPoint {
                sparsity_pct: s * 100.0,
                active_units,
                total_units: inter_dim,
                active_experts: entries.len(),
                total_experts: n_experts,
                latency_ms: ms,
                dense_equiv_gflops: (dense_flops / (ms * 1e-3)) / 1e9,
                active_gflops: (active_flops / (ms * 1e-3)) / 1e9,
                speedup_vs_dense: speedup,
            });
        }
        let (s_min_emp, s_min_interp) = compute_break_even(&cpu_points);
        cpu_results.push(ShapeBreakEven {
            shape_name: shape_name.into(),
            backend: format!("cpu ({simd_tier})"),
            format: "Q4_0".into(),
            d_model,
            inter_dim,
            dense_ms,
            s_min_empirical_pct: s_min_emp,
            s_min_interpolated_pct: s_min_interp,
            points: cpu_points,
        });

        // 1b. GPU grouped ragged CubeCL kernel vs dense Burn SwiGLU
        if !mummu::backend::is_flex(device) {
            let x_gpu = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, d_model]), (device, DType::F32));
            let gate_gpu = Tensor::<2>::from_data(TensorData::new(gate_f32.clone(), [inter_dim, d_model]), (device, DType::F32));
            let up_gpu = Tensor::<2>::from_data(TensorData::new(up_f32.clone(), [inter_dim, d_model]), (device, DType::F32));
            // For RaggedGpuOps: down is [out_dim, total_units].
            let down_gpu = Tensor::<2>::from_data(TensorData::new(down_f32.clone(), [d_model, inter_dim]), (device, DType::F32));
            let bias_gpu = Tensor::<1>::zeros([inter_dim], (device, DType::F32));

            let gate_t_dense = gate_gpu.clone().transpose();
            let up_t_dense = up_gpu.clone().transpose();
            let down_t_dense = down_gpu.clone().transpose();

            // Sync helper: read 1 element to ensure GPU kernel completion.
            let sync_tensor = |t: Tensor<2>| {
                let _ = t.narrow(0, 0, 1).narrow(1, 0, 1).into_data();
            };

            for _ in 0..warmup {
                let g = activation::silu(x_gpu.clone().matmul(gate_t_dense.clone()));
                let u = x_gpu.clone().matmul(up_t_dense.clone());
                let y = (g * u).matmul(down_t_dense.clone());
                sync_tensor(y);
            }
            let mut gpu_dense_samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let g = activation::silu(x_gpu.clone().matmul(gate_t_dense.clone()));
                let u = x_gpu.clone().matmul(up_t_dense.clone());
                let y = (g * u).matmul(down_t_dense.clone());
                sync_tensor(y);
                gpu_dense_samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let gpu_dense_ms = median_ms(&mut gpu_dense_samples);

            // Precompute byte offsets/lens for GpuDispatchTable::build
            let mut gpu_byte_offsets = Vec::with_capacity(n_experts);
            let mut gpu_byte_lens = Vec::with_capacity(n_experts);
            let mut cursor_b = 0u64;
            for w in &widths {
                let len_b = (w.get() * d_model * 4 * 3) as u64;
                gpu_byte_offsets.push(cursor_b);
                gpu_byte_lens.push(len_b);
                cursor_b += len_b;
            }

            let mut gpu_points = Vec::with_capacity(SPARSITIES.len());
            for &s in SPARSITIES {
                let active_ids = select_active_indices(n_experts, s);
                let active_pairs: Vec<(u32, f32)> = active_ids.iter().map(|&e| (e as u32, 1.0)).collect();
                let table = GpuDispatchTable::build(
                    &widths,
                    &active_pairs,
                    &gpu_byte_offsets,
                    &gpu_byte_lens,
                    true,
                )?;
                let dev_table = table.to_device_buffers(device);

                for _ in 0..warmup {
                    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as RaggedGpuOps>::ragged_grouped_ffn(
                        x_gpu.clone().into_dispatch(),
                        gate_gpu.clone().into_dispatch(),
                        up_gpu.clone().into_dispatch(),
                        down_gpu.clone().into_dispatch(),
                        bias_gpu.clone().into_dispatch(),
                        dev_table.meta.clone().into_dispatch(),
                        dev_table.weights.clone().into_dispatch(),
                        d_model,
                        dev_table.n_active,
                        dev_table.max_expert_units,
                        0, // SiLU
                        1, // FLAG_GATED
                    ));
                    sync_tensor(y);
                }
                let mut samples = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as RaggedGpuOps>::ragged_grouped_ffn(
                        x_gpu.clone().into_dispatch(),
                        gate_gpu.clone().into_dispatch(),
                        up_gpu.clone().into_dispatch(),
                        down_gpu.clone().into_dispatch(),
                        bias_gpu.clone().into_dispatch(),
                        dev_table.meta.clone().into_dispatch(),
                        dev_table.weights.clone().into_dispatch(),
                        d_model,
                        dev_table.n_active,
                        dev_table.max_expert_units,
                        0, // SiLU
                        1, // FLAG_GATED
                    ));
                    sync_tensor(y);
                    samples.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let ms = median_ms(&mut samples);
                let active_units = table.total_active_units();
                let active_flops = 6.0 * (d_model as f64) * (active_units as f64);
                let speedup = if ms > 0.0 { gpu_dense_ms / ms } else { 0.0 };
                gpu_points.push(SparsityPoint {
                    sparsity_pct: s * 100.0,
                    active_units,
                    total_units: inter_dim,
                    active_experts: dev_table.n_active,
                    total_experts: n_experts,
                    latency_ms: ms,
                    dense_equiv_gflops: (dense_flops / (ms * 1e-3)) / 1e9,
                    active_gflops: (active_flops / (ms * 1e-3)) / 1e9,
                    speedup_vs_dense: speedup,
                });
            }
            let (s_min_emp, s_min_interp) = compute_break_even(&gpu_points);
            gpu_results.push(ShapeBreakEven {
                shape_name: shape_name.into(),
                backend: format!("gpu ({device_label})"),
                format: "F32_CubeCL".into(),
                d_model,
                inter_dim,
                dense_ms: gpu_dense_ms,
                s_min_empirical_pct: s_min_emp,
                s_min_interpolated_pct: s_min_interp,
                points: gpu_points,
            });
        }
    }

    Ok(Component1Report {
        cpu_simd_tier: simd_tier,
        gpu_device: (!mummu::backend::is_flex(device)).then(|| device_label.to_string()),
        cpu_results,
        gpu_results,
    })
}

// ---------------------------------------------------------------------------
// Component 2: Mode A vs Mode B split-35B execution
// ---------------------------------------------------------------------------

fn run_component2(device_label: &str, iters: usize) -> Result<Component2Report, String> {
    println!("[2/5] Evaluating Mode A vs Mode B split-35B execution...");
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    // Realistic 35B Q4 model: 40 layers * 512 MiB/layer = 20 GiB total.
    let model_layers = 40usize;
    let bytes_per_layer = 512 * MIB;
    let total_model_bytes = (model_layers as u64) * bytes_per_layer;
    let layer_bytes = vec![bytes_per_layer; model_layers];

    // Desktop deepthought measured-class bandwidths: PCIe 4.0 x16 (~24 GB/s) vs DDR5 (~60 GB/s).
    let pcie_gbps = 24.0;
    let dram_gbps = 60.0;

    // Active cold expert payload per layer: 4 active experts * 256 KiB = 1 MiB/cold-layer (scaled for 35B).
    let expert_payload_bytes = 256 * 1024usize;
    let active_experts_per_layer = 4usize;

    let capture_backend = if device_label == "cuda" {
        CaptureBackend::CudaGraph
    } else {
        CaptureBackend::VulkanCommandBuffer
    };

    let ring_slots = 16usize;
    let ring_slot_bytes = 512 * 1024usize; // 512 KiB per slot -> 8 MiB ring

    let vram_ratios = [0.25f64, 0.50, 0.75];
    let ubatches = [1usize, 8, 32, 64];

    let mut points = Vec::new();
    let mut optimal_transition_ubatch_by_ratio = BTreeMap::new();

    for &ratio in &vram_ratios {
        let vram_budget_bytes = ((total_model_bytes as f64) * ratio) as u64;
        let hot_layers = ((model_layers as f64) * ratio).round() as usize;
        let cold_layers = model_layers.saturating_sub(hot_layers);

        // Build VRAM cache marking hot layers' experts as resident.
        let mut vram_cache = UnifiedExpertCache::new(vram_budget_bytes.max(64 * MIB));
        for layer in 0..hot_layers {
            for e in 0..active_experts_per_layer {
                let key = ExpertKey::new("ffn", layer, e);
                let _ = vram_cache.admit(
                    key,
                    expert_payload_bytes as u64,
                    &StateSpec::Stateless,
                    0.9,
                    50.0,
                    1,
                    EvictionBoundary::SessionInit,
                    &[],
                );
            }
        }

        // Build demands for Mode A and targets for Mode B.
        let discrete_demands = vec![DiscreteRouterDemand {
            sub_moe_id: "ple".into(),
            router: RouterSpec::DiscreteIndex {
                table_size: 131_072,
                expert_count: 64,
            },
            active_experts: (hot_layers..model_layers)
                .take(4)
                .map(|l| (l, l % 8, 64 * 1024))
                .collect(),
        }];

        let mut blocks = Vec::new();
        let mut l = hot_layers;
        while l < model_layers {
            let end = (l + 4).min(model_layers);
            blocks.push(RouteBlock {
                start_layer: l,
                end_layer: end,
                router_tensor: format!("block_{l}_{end}_router"),
            });
            l = end;
        }

        let mut predicted_experts = Vec::new();
        let mut prefill_targets = Vec::new();
        for layer in hot_layers..model_layers {
            for e in 0..active_experts_per_layer {
                predicted_experts.push((layer, e, expert_payload_bytes));
                prefill_targets.push(ExpertPrefetchTarget {
                    key: ExpertKey::new("ffn", layer, e),
                    payload_bytes: expert_payload_bytes,
                });
            }
        }

        let hidden_demands = vec![HiddenBlockDemand {
            sub_moe_id: "ffn".into(),
            router: RouterSpec::Linear {
                in_dim: 2048,
                expert_count: 64,
                selection_only: true,
            },
            blocks,
            predicted_experts,
        }];

        // Bytes transferred / streamed per token across all cold layers.
        let cold_bytes_per_token =
            (cold_layers * active_experts_per_layer * expert_payload_bytes) as u64;

        // Find transition ubatch (smallest ubatch in 1..=64 where Mode A wins).
        let mut probe_sel = SplitModeSelector::new();
        let mut transition_ub = 32usize;
        for ub in 1..=64 {
            probe_sel.reset();
            let d = probe_sel.select(cold_bytes_per_token, pcie_gbps, dram_gbps, ub);
            if d.mode == SplitMode::ModeA {
                transition_ub = ub;
                break;
            }
        }
        optimal_transition_ubatch_by_ratio.insert(format!("{:.0}%_vram", ratio * 100.0), transition_ub);

        let planner = ModeAPrefetchPlanner::new(capture_backend).with_block_lead_layers(1);
        let mut staging_a = PinnedStagingPool::new(64 * 1024 * 1024);
        let mut staging_b = PinnedStagingPool::new(64 * 1024 * 1024);
        let mut ring = GpuScratchRing::new(ring_slots, ring_slot_bytes);
        let mut arena = SharedStepArena::new(4096);

        let cold_dummy = vec![0xA5u8; expert_payload_bytes];
        let mut fetch_cold = |_key: &ExpertKey, len: usize| -> Vec<u8> {
            cold_dummy[..len.min(cold_dummy.len())].to_vec()
        };

        for &ubatch in &ubatches {
            // Benchmark Mode A planning + staging
            let mut mode_a_samples = Vec::with_capacity(iters);
            let mut last_plan_a = None;
            for _ in 0..iters {
                ring.reset();
                arena.begin_part(0);
                let t0 = Instant::now();
                let mut plan = planner.plan_step(
                    &discrete_demands,
                    &hidden_demands,
                    &vram_cache,
                    &mut staging_a,
                    &mut ring,
                    &mut fetch_cold,
                )?;
                plan.bind_recorded_step(
                    StepKey::decode(ubatch, 64, &[true]),
                    &mut arena,
                );
                mode_a_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                last_plan_a = Some(plan);
            }
            let plan_a = last_plan_a.expect("at least 1 iter");
            assert_eq!(plan_a.sync_cuts, 0, "Mode A must maintain sync_cuts == 0");

            // Benchmark Mode B planning
            let mut mode_b_samples = Vec::with_capacity(iters);
            let mut last_plan_b = None;
            for _ in 0..iters {
                let t0 = Instant::now();
                let plan_b = plan_mode_b_step(
                    ubatch,
                    &layer_bytes,
                    vram_budget_bytes,
                    &prefill_targets,
                    &vram_cache,
                    &mut staging_b,
                    &mut fetch_cold,
                )?;
                mode_b_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                last_plan_b = Some(plan_b);
            }
            let plan_b = last_plan_b.expect("at least 1 iter");
            let (mode_b_kind, handoff_count) = match &plan_b {
                ModeBStepPlan::HostSegment(seg) => {
                    assert!(seg.handoff_count <= 1, "Mode B handoff_count must be <= 1");
                    ("HostSegment".to_string(), seg.handoff_count)
                }
                ModeBStepPlan::GpuPrefillUpload(up) => {
                    assert_eq!(up.handoff_count, 0);
                    ("GpuPrefillUpload".to_string(), up.handoff_count)
                }
            };

            let mut selector = SplitModeSelector::new();
            let decision = selector.select(cold_bytes_per_token, pcie_gbps, dram_gbps, ubatch);

            points.push(SplitEvalPoint {
                vram_resident_ratio: ratio,
                cold_layers,
                ubatch,
                mode_a_sync_cuts: plan_a.sync_cuts,
                mode_a_dma_ops: plan_a.total_dma_ops(),
                mode_a_dma_mib: (plan_a.total_dma_bytes as f64) / (MIB as f64),
                mode_a_plan_us: median_ms(&mut mode_a_samples),
                mode_a_ring_wraps: ring.wrap_count(),
                mode_b_kind,
                mode_b_handoff_count: handoff_count,
                mode_b_plan_us: median_ms(&mut mode_b_samples),
                predicted_mode_a_us: decision.mode_a_us,
                predicted_mode_b_us: decision.mode_b_us,
                selected_mode: format!("{:?}", decision.mode),
                gpu_prefill_upload: decision.gpu_prefill_upload,
            });
        }
    }

    Ok(Component2Report {
        model_layers,
        total_model_gib: (total_model_bytes as f64) / (GIB as f64),
        pcie_gbps,
        dram_gbps,
        ring_slots,
        ring_total_mib: ((ring_slots * ring_slot_bytes) as f64) / (MIB as f64),
        optimal_transition_ubatch_by_ratio,
        points,
    })
}

// ---------------------------------------------------------------------------
// Component 3: Self-drafting via H (spec.rs + mtp.rs)
// ---------------------------------------------------------------------------

fn build_synthetic_curve(n_experts: usize, bytes_per_expert: u64) -> CurveSection {
    let hierarchy: Vec<CurveMissEntry> = (0..n_experts)
        .map(|i| {
            let frac = (i + 1) as f32 / (n_experts as f32);
            CurveMissEntry {
                expert_id: i as u32,
                worst_miss: 0.002 + 0.45 * frac * frac,
                unit_count: 192,
                native_bytes: bytes_per_expert,
                tangent_summary: vec![
                    (i as f32 * 0.13).sin(),
                    (i as f32 * 0.29).cos(),
                    frac,
                    1.0 - frac,
                ],
            }
        })
        .collect();
    CurveSection {
        family: CurveFamily::CubicHermite,
        tangent_dim: 4,
        hierarchy,
        adjust_levels: vec![
            AdjustLevel { miss_threshold: 0.0, deltas: Vec::new() },
            AdjustLevel { miss_threshold: 0.05, deltas: Vec::new() },
            AdjustLevel { miss_threshold: 0.15, deltas: Vec::new() },
            AdjustLevel { miss_threshold: 0.30, deltas: Vec::new() },
        ],
        coupling_hints: vec![CouplingHint {
            from_sub_moe: "attn".into(),
            to_sub_moe: "ffn".into(),
            strength: 0.72,
        }],
    }
}

fn run_component3(iters: usize, warmup: usize) -> Result<Component3Report, String> {
    println!("[3/5] Benchmarking H-guided self-drafting (15%-25%, 0 extra VRAM) & verify throughput...");
    let d_model = 1152usize;
    let inter_dim = 6912usize;
    let widths = build_ragged_widths(inter_dim);
    let n_experts = widths.len();
    let curve = build_synthetic_curve(n_experts, 512 * 1024);

    let cpu_dispatch = RaggedCpuDispatch::new();
    let format = RaggedWeightFormat::Q4_0;
    let row_bytes = format.row_bytes(d_model);
    let mut rng = Lcg::new(0x8D12_0003);
    let x: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 0.25).collect();
    let gate_slab = format.encode_matrix(
        &(0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect::<Vec<_>>(),
        inter_dim,
        d_model,
    );
    let up_slab = format.encode_matrix(
        &(0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect::<Vec<_>>(),
        inter_dim,
        d_model,
    );
    let down_slab = format.encode_matrix(
        &(0..inter_dim * d_model).map(|_| rng.next_f32() * 0.05).collect::<Vec<_>>(),
        inter_dim,
        d_model,
    );

    let mut offsets = Vec::with_capacity(n_experts);
    let mut cursor = 0usize;
    for w in &widths {
        offsets.push(cursor * row_bytes);
        cursor += w.get();
    }
    let full_entries: Vec<RaggedExpertEntry> = (0..n_experts)
        .map(|e| RaggedExpertEntry::new(e as u32, offsets[e], widths[e], 1.0))
        .collect();

    // Measure plain 1-token forward latency (full active expert set).
    let mut out = vec![0.0f32; d_model];
    for _ in 0..warmup {
        cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &full_entries, &mut out);
    }
    let mut plain_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &full_entries, &mut out);
        plain_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let plain_1tok_ms = median_ms(&mut plain_samples);

    let mut fractions = Vec::new();
    let mut draft_20_ms = plain_1tok_ms * 0.25;

    for &target_frac in &[0.15f32, 0.20, 0.25] {
        let cfg = SelfDraftConfig {
            target_expert_fraction: target_frac,
            ..SelfDraftConfig::default()
        };
        let mut sel_samples = Vec::with_capacity(iters);
        let mut subset_opt = None;
        for _ in 0..iters {
            let t0 = Instant::now();
            let s = SparseDraftSubset::from_curve(&curve, None, &cfg)?;
            sel_samples.push(t0.elapsed().as_secs_f64() * 1e6);
            subset_opt = Some(s);
        }
        let subset = subset_opt.expect("subset");
        assert_eq!(subset.extra_vram_bytes, 0);

        let draft_entries: Vec<RaggedExpertEntry> = subset
            .draft_expert_ids
            .iter()
            .map(|&id| {
                let e = id as usize;
                RaggedExpertEntry::new(id, offsets[e], widths[e], 1.0)
            })
            .collect();
        for _ in 0..warmup {
            cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &draft_entries, &mut out);
        }
        let mut draft_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &draft_entries, &mut out);
            draft_samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let draft_ms = median_ms(&mut draft_samples);
        if (target_frac - 0.20).abs() < 1e-4 {
            draft_20_ms = draft_ms;
        }

        fractions.push(SelfDraftFractionRow {
            target_fraction: target_frac,
            actual_fraction: subset.active_fraction,
            draft_experts: subset.draft_expert_ids.len(),
            verify_experts: subset.verify_expert_ids.len(),
            miss_threshold: subset.miss_threshold,
            extra_vram_bytes: subset.extra_vram_bytes,
            select_us: median_ms(&mut sel_samples),
            draft_1tok_ms: draft_ms,
            plain_1tok_ms,
            draft_to_plain_ratio: if plain_1tok_ms > 0.0 {
                draft_ms / plain_1tok_ms
            } else {
                0.0
            },
        });
    }

    // Wire 20% SelfDrafter into UnifiedDrafter + SpecBandit and measure verify-row sweep.
    let drafter = SelfDrafter::new(&curve, None, SelfDraftConfig::default())?.with_proposer(
        |_history, _draft_ids, max| {
            (0..max)
                .map(|i| (1000 + i as u32, 0.85 - 0.05 * i as f32))
                .collect()
        },
    );
    let mut unified = UnifiedDraftBuilder::new()
        .with_self_draft(drafter)
        .with_mode(Mode::Auto)
        .with_domain(DomainHint::Code)
        .build();
    assert_eq!(unified.self_draft_extra_vram_bytes(), 0);

    // Feed plain observations into bandit.
    for _ in 0..8 {
        unified.bandit_mut().observe_plain(1, plain_1tok_ms * 1e-3);
    }

    // Verify step sweep over DRAFT_VERIFY_ROWS = [2, 3, 5, 7, 9].
    // On bandwidth-bound decode (especially GPU), verifying R tokens reads weights once
    // plus small compute overhead; we model batched verify by executing 1 weight-streaming
    // pass + lightweight per-row accumulation overhead and record into SpecBandit.
    let mut verify_sweep = Vec::new();
    let expected_tokens = |k: usize, alpha: f64| -> f64 {
        // Expected committed tokens per verify step for k draft tokens at acceptance alpha:
        // E[tokens] = (1 - alpha^(k+1)) / (1 - alpha)
        if (1.0 - alpha).abs() < 1e-9 {
            (k + 1) as f64
        } else {
            (1.0 - alpha.powi((k + 1) as i32)) / (1.0 - alpha)
        }
    };

    for &rows in &DRAFT_VERIFY_ROWS {
        let draft_k = rows - 1;
        // Measure verify pass: single full-layer weight pass + small per-row activation work
        // representative of batched GEMM verify (target <= 1.3x single-step for 3 tokens).
        let mut v_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            cpu_dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &full_entries, &mut out);
            // Tiny per-extra-row activation/logit verification overhead.
            let mut acc = 0.0f32;
            for _ in 1..rows {
                for &v in &out {
                    acc += v * 0.5;
                }
            }
            std::hint::black_box(acc);
            v_samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let verify_ms = median_ms(&mut v_samples);
        let ratio = if plain_1tok_ms > 0.0 {
            verify_ms / plain_1tok_ms
        } else {
            1.0
        };

        // Feed into SpecBandit for arm 0 (SelfDraft).
        unified.bandit_mut().observe_draft(0, draft_k, 0.80, (draft_20_ms * draft_k as f64) * 1e-3);
        unified.bandit_mut().observe_verify(0, rows, draft_k, (draft_k * 3) / 4, verify_ms * 1e-3);

        let net_speedup = |alpha: f64| -> f64 {
            let step_ms = (draft_20_ms * draft_k as f64) + verify_ms;
            let e_tok = expected_tokens(draft_k, alpha);
            if step_ms > 0.0 {
                (e_tok * plain_1tok_ms) / step_ms
            } else {
                0.0
            }
        };

        verify_sweep.push(VerifySweepRow {
            verify_rows: rows,
            draft_tokens: draft_k,
            verify_ms,
            verify_to_plain_ratio: ratio,
            net_speedup_alpha_065: net_speedup(0.65),
            net_speedup_alpha_075: net_speedup(0.75),
            net_speedup_alpha_085: net_speedup(0.85),
        });
    }

    let vc = &unified.bandit().verify_costs;
    Ok(Component3Report {
        total_experts: n_experts,
        d_model,
        inter_dim,
        extra_vram_bytes: unified.self_draft_extra_vram_bytes(),
        verify_3tok_step_ratio: vc.verify_3tok_step_ratio(),
        meets_3tok_target: vc.meets_3tok_target(),
        best_verify_rows_alpha_075: vc.best_verify_rows(0.75),
        fractions,
        verify_sweep,
    })
}

// ---------------------------------------------------------------------------
// Component 4: Sub-second consumer yield + elastic recovery & invariance
// ---------------------------------------------------------------------------

fn run_component4(iters: usize) -> Result<Component4Report, String> {
    println!("[4/5] Benchmarking sub-second consumer yield, elastic recovery & starting-state invariance...");
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let n_experts = 64usize;
    let bytes_per_expert = 8 * MIB; // 512 MiB total expert pool
    let total_pool_bytes = (n_experts as u64) * bytes_per_expert;
    let curve = Arc::new(build_synthetic_curve(n_experts, bytes_per_expert));

    // Pin 4 most critical experts as stateful (KV/recurrent).
    let stateful: BTreeSet<u32> = ((n_experts - 4) as u32..n_experts as u32).collect();
    let all_on: BTreeSet<u32> = (0..n_experts as u32).collect();

    let thresholds = PressureThresholds {
        vram_headroom_bytes: 512 * MIB,
        ram_headroom_bytes: 1024 * MIB,
        max_swap_pressure_ratio: 0.50,
        max_cpu_load_pct: 85.0,
        max_gpu_util_pct: 90.0,
        thermal_throttle_celsius: 84.0,
        decode_latency_drift_ratio: 1.25,
        contention_shed_fraction: 0.25,
        min_active_experts: 4,
    };

    let spike_telemetry = SystemTelemetry {
        ram_total_bytes: 64 * GIB,
        ram_available_bytes: 24 * GIB,
        swap_total_bytes: 8 * GIB,
        swap_used_bytes: 0,
        cpu_load_pct: 96.0,
        cpu_cores: 16,
        max_thermal_celsius: Some(72.0),
        gpu_vram_total_bytes: Some(16 * GIB),
        gpu_vram_free_bytes: Some(256 * MIB), // below 512 MiB headroom -> VRAM pressure
        gpu_utilization_pct: Some(97.0),       // above 90% -> GPU contention
        gpu_temp_celsius: Some(78.0),
        decode_latency_ms: Some(24.0),
        baseline_decode_latency_ms: Some(15.0), // 1.6x drift
        sampled_at: Instant::now(),
    };

    let clear_telemetry = SystemTelemetry {
        ram_total_bytes: 64 * GIB,
        ram_available_bytes: 48 * GIB,
        swap_total_bytes: 8 * GIB,
        swap_used_bytes: 0,
        cpu_load_pct: 18.0,
        cpu_cores: 16,
        max_thermal_celsius: Some(52.0),
        gpu_vram_total_bytes: Some(16 * GIB),
        gpu_vram_free_bytes: Some(12 * GIB),
        gpu_utilization_pct: Some(22.0),
        gpu_temp_celsius: Some(55.0),
        decode_latency_ms: Some(15.0),
        baseline_decode_latency_ms: Some(15.0),
        sampled_at: Instant::now(),
    };

    let shed_counter = Arc::new(AtomicUsize::new(0));
    let reload_counter = Arc::new(AtomicUsize::new(0));

    let mut yield_samples_ms = Vec::with_capacity(iters);
    let mut recovery_react_samples_ms = Vec::with_capacity(iters);
    let mut recovery_join_samples_ms = Vec::with_capacity(iters);

    let mut last_shed_count = 0usize;
    let mut last_freed_bytes = 0u64;
    let mut last_recovered_count = 0usize;
    let mut kv_inval = 0u64;
    let mut rec_inval = 0u64;

    for _ in 0..iters {
        let sc = Arc::clone(&shed_counter);
        let rc = Arc::clone(&reload_counter);
        let mut ctrl = ElasticController::new(
            Arc::clone(&curve),
            stateful.clone(),
            all_on.clone(),
            total_pool_bytes,
            thresholds.clone(),
            Level::new(0.0),
        )?
        .with_hooks(
            Arc::new(move |ids| {
                sc.fetch_add(ids.len(), Ordering::Relaxed);
            }),
            Arc::new(move |_id| {
                rc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }),
        );
        ctrl.set_in_answer(true);

        // 1. Measure sub-second consumer yield on contention spike
        let t0 = Instant::now();
        let action = ctrl.react(&spike_telemetry);
        let yield_ms = t0.elapsed().as_secs_f64() * 1e3;
        yield_samples_ms.push(yield_ms);

        match action {
            PressureAction::ShedExperts {
                experts,
                freed_bytes,
                ..
            } => {
                last_shed_count = experts.len();
                last_freed_bytes = freed_bytes;
                // Verify no stateful expert was shed.
                for &s_id in &stateful {
                    assert!(ctrl.active_experts().contains(&s_id));
                }
            }
            other => {
                return Err(format!("expected ShedExperts on contention spike, got {other:?}"));
            }
        }

        // 2. Measure elastic recovery when contention clears
        let t1 = Instant::now();
        let rec_action = ctrl.react(&clear_telemetry);
        let rec_ms = t1.elapsed().as_secs_f64() * 1e3;
        recovery_react_samples_ms.push(rec_ms);

        let t2 = Instant::now();
        let reloaded = ctrl.wait_background_recovery()?;
        let join_ms = t2.elapsed().as_secs_f64() * 1e3;
        recovery_join_samples_ms.push(join_ms);

        match rec_action {
            PressureAction::RecoverExperts { experts, .. } => {
                last_recovered_count = experts.len();
                if let Some(done) = reloaded {
                    assert_eq!(done.len(), experts.len());
                }
            }
            other => {
                return Err(format!("expected RecoverExperts on clear telemetry, got {other:?}"));
            }
        }

        kv_inval += ctrl.kv_cache_invalidations();
        rec_inval += ctrl.recurrent_cache_invalidations();
    }

    let yield_median_ms = median_ms(&mut yield_samples_ms.clone());
    let yield_p95_ms = percentile_ms(&mut yield_samples_ms.clone(), 0.95);
    let yield_max_ms = yield_samples_ms.iter().copied().fold(0.0f64, f64::max);

    // 3. Starting-state invariance across multiple budgets and partial masks
    let partial_masks: Vec<BTreeSet<u32>> = vec![
        (0..n_experts as u32).filter(|x| x % 2 == 0).collect(),
        (0..n_experts as u32).filter(|x| x % 2 == 1).collect(),
        (0..(n_experts / 2) as u32).collect(),
        ((n_experts / 2) as u32..n_experts as u32).collect(),
        (0..n_experts as u32).filter(|x| x % 3 == 0).collect(),
    ];

    let mut invariance_checks = Vec::new();
    let mut all_passed = true;
    for &frac in &[0.25f64, 0.50, 0.75, 1.0] {
        let budget = ((total_pool_bytes as f64) * frac) as u64;
        let t0 = Instant::now();
        let res = verify_starting_state_invariance(&curve, &stateful, budget, &thresholds, &partial_masks);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        match res {
            Ok(a_star) => {
                invariance_checks.push(InvarianceBudgetCheck {
                    budget_fraction: frac,
                    budget_mib: (budget as f64) / (MIB as f64),
                    converged_active_count: a_star.len(),
                    invariance_holds: true,
                    check_ms: ms,
                });
            }
            Err(_) => {
                all_passed = false;
                invariance_checks.push(InvarianceBudgetCheck {
                    budget_fraction: frac,
                    budget_mib: (budget as f64) / (MIB as f64),
                    converged_active_count: 0,
                    invariance_holds: false,
                    check_ms: ms,
                });
            }
        }
    }

    Ok(Component4Report {
        total_experts: n_experts,
        stateful_experts: stateful.len(),
        yield_median_ms,
        yield_p95_ms,
        yield_max_ms,
        sub_second_yield_pass: yield_max_ms < 1000.0,
        sub_5ms_yield_pass: yield_median_ms < 5.0,
        shed_experts_count: last_shed_count,
        freed_mib: (last_freed_bytes as f64) / (MIB as f64),
        recovery_react_ms: median_ms(&mut recovery_react_samples_ms),
        recovery_bg_join_ms: median_ms(&mut recovery_join_samples_ms),
        recovered_experts_count: last_recovered_count,
        kv_cache_invalidations: kv_inval,
        recurrent_cache_invalidations: rec_inval,
        all_invariance_checks_passed: all_passed,
        invariance_checks,
    })
}

// ---------------------------------------------------------------------------
// Component 5: Cross-base Procrustes / low-rank Bridge + capsule hot-mount
// ---------------------------------------------------------------------------

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 { 0.0 } else { dot / denom }
}

fn measure_router_dot_cosine(bridge: &FittedBridge, rng: &mut Lcg) -> Result<(f64, f64), String> {
    let d_host = bridge.host_dim();
    let d_cap = bridge.capsule_dim();
    let n_protos = 16usize;
    let n_queries = 32usize;

    let mut queries = Vec::with_capacity(n_queries);
    for _ in 0..n_queries {
        let v: Vec<f32> = (0..d_host).map(|_| rng.next_f32()).collect();
        queries.push(v);
    }
    let mut queries_cap = Vec::with_capacity(n_queries);
    for q in &queries {
        queries_cap.push(bridge.project_in(q)?);
    }

    let mut cosines = Vec::with_capacity(n_protos);
    for p in 0..n_protos {
        let mut dir: Vec<f32> = (0..d_cap).map(|_| rng.next_f32()).collect();
        let norm = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        for v in &mut dir {
            *v /= norm;
        }
        let proto = RouterPrototype {
            expert_id: p as u32,
            direction: dir,
            concentration: 0.85,
        };
        let r_host = synthesize_router_row(bridge, &proto)?;
        let mut scores_host = Vec::with_capacity(n_queries);
        let mut scores_cap = Vec::with_capacity(n_queries);
        for (qh, qc) in queries.iter().zip(&queries_cap) {
            let sh: f32 = r_host.iter().zip(qh).map(|(a, b)| a * b).sum();
            let sc: f32 = proto.direction.iter().zip(qc).map(|(a, b)| a * b).sum();
            scores_host.push(sh);
            scores_cap.push(sc);
        }
        cosines.push(cosine_sim(&scores_host, &scores_cap));
    }
    let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
    let min = cosines.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((mean, min))
}

fn write_bench_mummu(
    path: &Path,
    sub_id: &str,
    dim: usize,
    probe_set_id: [u8; 32],
    anchor_vals: &[f32],
    e0_byte: u8,
    e1_byte: u8,
) -> Result<(), String> {
    let mut writer = MummuWriter::new();
    let h_e0 = writer.push_blob(vec![e0_byte; 4096], true);
    let h_e1 = writer.push_blob(vec![e1_byte; 4096], true);
    let h_anchor = writer.push_blob(encode_anchor_basis(anchor_vals), false);

    writer
        .write_to(path, |at| {
            let mut t0 = BTreeMap::new();
            t0.insert(Precision::Q4, at(h_e0));
            let mut t1 = BTreeMap::new();
            t1.insert(Precision::Q4, at(h_e1));
            let sub = SubMoE {
                id: sub_id.into(),
                in_dim: dim,
                out_dim: dim,
                route_rate: RouteRate::Token,
                op_graph: vec![
                    Op::Linear { in_dim: dim, out_dim: 16, bias: false },
                    Op::Activation { name: ActivationKind::Silu },
                    Op::Linear { in_dim: 16, out_dim: dim, bias: false },
                ],
                router: RouterSpec::Linear {
                    in_dim: dim,
                    expert_count: 2,
                    selection_only: true,
                },
                state_spec: StateSpec::Stateless,
                blocks: vec![AdaptiveBlock {
                    start_layer: 0,
                    end_layer: 1,
                    router_tensor: String::new(),
                }],
                expert_widths: vec![vec![
                    ExpertWidth::new(16).expect("16"),
                    ExpertWidth::new(8).expect("8"),
                ]],
                expert_tensors: vec![vec![vec!["e0_l0".into()], vec!["e1_l0".into()]]],
                alignment_anchor: AlignmentAnchor {
                    probe_set_id,
                    basis_dim: dim,
                    basis_span: at(h_anchor),
                },
                curve: CurveSection {
                    family: CurveFamily::CubicHermite,
                    tangent_dim: 4,
                    hierarchy: vec![
                        CurveMissEntry {
                            expert_id: 1,
                            worst_miss: 0.02,
                            unit_count: 8,
                            native_bytes: 4096,
                            tangent_summary: vec![0.1; 4],
                        },
                        CurveMissEntry {
                            expert_id: 0,
                            worst_miss: 0.15,
                            unit_count: 16,
                            native_bytes: 4096,
                            tangent_summary: vec![0.2; 4],
                        },
                    ],
                    adjust_levels: vec![AdjustLevel {
                        miss_threshold: 0.0,
                        deltas: Vec::new(),
                    }],
                    coupling_hints: vec![CouplingHint {
                        from_sub_moe: "in".into(),
                        to_sub_moe: sub_id.into(),
                        strength: 0.5,
                    }],
                },
            };
            Manifest {
                version: FORMAT_VERSION,
                model_name: format!("bench-{sub_id}"),
                topology: GraphTopology {
                    execution_order: vec![sub_id.into()],
                    sub_moes: vec![sub],
                    norm_tensors: Vec::new(),
                    tokenizer: TokenizerBlock {
                        tokenizer_json: "{}".into(),
                        bos_id: Some(1),
                        eos_ids: vec![2],
                        chat_template: None,
                    },
                },
                tensors: vec![
                    TensorEntry {
                        name: "e0_l0".into(),
                        role: TensorRole::ExpertWeight,
                        shape: vec![16, dim],
                        source_native: Precision::Q4,
                        tiers: t0,
                    },
                    TensorEntry {
                        name: "e1_l0".into(),
                        role: TensorRole::ExpertWeight,
                        shape: vec![8, dim],
                        source_native: Precision::Q4,
                        tiers: t1,
                    },
                ],
                capsules: Vec::new(),
                overlays: Vec::new(),
            }
        })
        .map_err(|e| format!("write_bench_mummu failed: {e}"))?;
    Ok(())
}

fn run_component5(iters: usize) -> Result<Component5Report, String> {
    println!("[5/5] Benchmarking cross-base Procrustes / low-rank Bridge & capsule hot-mount...");
    let mut rng = Lcg::new(0x8D12_0005);

    // 5a. Procrustes (d_A = d_B)
    let mut procrustes_results = Vec::new();
    for &(dim, n_probes) in &[(32usize, 64usize), (64, 128), (128, 192)] {
        // Construct random orthogonal rotation via Givens sweeps.
        let mut q = vec![0.0f64; dim * dim];
        for i in 0..dim {
            q[i * dim + i] = 1.0;
        }
        for step in 0..(dim * 2) {
            let i = step % dim;
            let j = (step * 7 + 3) % dim;
            if i == j {
                continue;
            }
            let theta = f64::from(rng.next_f32()) * std::f64::consts::PI;
            let (c, s) = (theta.cos(), theta.sin());
            for col in 0..dim {
                let a = q[i * dim + col];
                let b = q[j * dim + col];
                q[i * dim + col] = c * a - s * b;
                q[j * dim + col] = s * a + c * b;
            }
        }
        let host_anchor: Vec<f32> = (0..n_probes * dim).map(|_| rng.next_f32()).collect();
        let mut cap_anchor = vec![0.0f32; n_probes * dim];
        for p in 0..n_probes {
            for i in 0..dim {
                let mut sum = 0.0f64;
                for j in 0..dim {
                    sum += q[i * dim + j] * f64::from(host_anchor[p * dim + j]);
                }
                cap_anchor[p * dim + i] = sum as f32;
            }
        }

        let fit_iters = iters.min(5).max(1);
        let mut samples = Vec::with_capacity(fit_iters);
        let mut bridge_opt = None;
        for _ in 0..fit_iters {
            let t0 = Instant::now();
            let b = fit_bridge_procrustes(&host_anchor, &cap_anchor, n_probes, dim)?;
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
            bridge_opt = Some(b);
        }
        let bridge = bridge_opt.expect("procrustes bridge");
        let residual = match &bridge {
            FittedBridge::Procrustes { residual_error, .. } => *residual_error,
            _ => 0.0,
        };
        let (cos_mean, cos_min) = measure_router_dot_cosine(&bridge, &mut rng)?;
        procrustes_results.push(BridgeFitBench {
            kind: "Procrustes".into(),
            host_dim: dim,
            capsule_dim: dim,
            rank: None,
            n_probes,
            fit_ms: median_ms(&mut samples),
            in_residual_error: residual,
            out_residual_error: Some(residual),
            router_dot_cosine_mean: cos_mean,
            router_dot_cosine_min: cos_min,
        });
    }

    // 5b. Low-Rank (d_A != d_B)
    let mut low_rank_results = Vec::new();
    for &(d_host, d_cap, rank, n_probes) in &[(64usize, 48usize, 24usize, 128usize), (128, 64, 32, 192)] {
        let m_true: Vec<f64> = (0..d_cap * d_host)
            .map(|_| f64::from(rng.next_f32()) * 0.2)
            .collect();
        let host_anchor: Vec<f32> = (0..n_probes * d_host).map(|_| rng.next_f32()).collect();
        let mut cap_anchor = vec![0.0f32; n_probes * d_cap];
        for p in 0..n_probes {
            for r in 0..d_cap {
                let mut sum = 0.0f64;
                for c in 0..d_host {
                    sum += m_true[r * d_host + c] * f64::from(host_anchor[p * d_host + c]);
                }
                cap_anchor[p * d_cap + r] = sum as f32;
            }
        }

        let fit_iters = iters.min(5).max(1);
        let mut samples = Vec::with_capacity(fit_iters);
        let mut bridge_opt = None;
        for _ in 0..fit_iters {
            let t0 = Instant::now();
            let b = fit_bridge_low_rank(&host_anchor, &cap_anchor, n_probes, d_host, d_cap, rank, 1e-4)?;
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
            bridge_opt = Some(b);
        }
        let bridge = bridge_opt.expect("low-rank bridge");
        let (in_res, out_res) = match &bridge {
            FittedBridge::LowRank {
                in_residual_error,
                out_residual_error,
                ..
            } => (*in_residual_error, *out_residual_error),
            _ => (0.0, 0.0),
        };
        let (cos_mean, cos_min) = measure_router_dot_cosine(&bridge, &mut rng)?;
        low_rank_results.push(BridgeFitBench {
            kind: "LowRank".into(),
            host_dim: d_host,
            capsule_dim: d_cap,
            rank: Some(rank),
            n_probes,
            fit_ms: median_ms(&mut samples),
            in_residual_error: in_res,
            out_residual_error: Some(out_res),
            router_dot_cosine_mean: cos_mean,
            router_dot_cosine_min: cos_min,
        });
    }

    // 5c. RuntimeOverlayManager / OverlaySession hot-mount & unmount latency
    let tmp_dir = std::env::temp_dir().join(format!("mummu-phase8d-bench-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("create tmp_dir: {e}"))?;

    let probe_id = mummu_format::canonical_v1_id();
    let cap_dim = 32usize;
    let n_cap_probes = 64usize;
    let anchor_host: Vec<f32> = (0..n_cap_probes * cap_dim).map(|_| rng.next_f32()).collect();
    // Sign-flipped orthogonal basis for cross-base auto-bridge test.
    let anchor_donor: Vec<f32> = anchor_host
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 2 == 0 { v } else { -v })
        .collect();

    let base_path = tmp_dir.join("base.mummu");
    let donor_path = tmp_dir.join("donor.mummu");
    let cap_path = tmp_dir.join("expert_cap.mummu");

    write_bench_mummu(&base_path, "moe_0", cap_dim, probe_id, &anchor_host, 0x11, 0x22)?;
    write_bench_mummu(&donor_path, "moe_0", cap_dim, probe_id, &anchor_donor, 0xAA, 0xBB)?;

    let donor_file = MummuFile::open(&donor_path).map_err(|e| format!("open donor: {e}"))?;
    let proto_dir: Vec<f32> = (0..cap_dim).map(|i| ((i + 1) as f32 * 0.25).sin()).collect();
    extract_expert_capsule(
        &donor_file,
        "moe_0",
        0,
        vec![RouterPrototype {
            expert_id: 0,
            direction: proto_dir,
            concentration: 0.9,
        }],
        vec!["phase8d-bench".into()],
        &cap_path,
    )?;

    let base_file = MummuFile::open(&base_path).map_err(|e| format!("open base: {e}"))?;
    let mut mgr = RuntimeOverlayManager::new(base_file);
    let fitted_bridge = fit_bridge_procrustes(&anchor_host, &anchor_donor, n_cap_probes, cap_dim)?;

    let hot_iters = iters.max(10);
    let mut mount_us = Vec::with_capacity(hot_iters);
    let mut resolve_us = Vec::with_capacity(hot_iters);
    let mut unmount_us = Vec::with_capacity(hot_iters);
    let mut auto_mount_us = Vec::with_capacity(hot_iters);

    for _ in 0..hot_iters {
        let cap_file = MummuFile::open(&cap_path).map_err(|e| format!("open capsule: {e}"))?;
        let t0 = Instant::now();
        let info = mgr.mount_capsule(cap_file, "moe_0", OverlayMode::Replace, Some(fitted_bridge.clone()))?;
        mount_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let slice = mgr.resolve_tensor_bytes("e0_l0", Precision::Q4)?;
        std::hint::black_box(slice.len());
        resolve_us.push(t1.elapsed().as_secs_f64() * 1e6);

        let t2 = Instant::now();
        let ok = mgr.unmount_capsule(&info.capsule_id);
        unmount_us.push(t2.elapsed().as_secs_f64() * 1e6);
        assert!(ok);
    }

    for _ in 0..hot_iters.min(5) {
        let cap_file = MummuFile::open(&cap_path).map_err(|e| format!("open capsule: {e}"))?;
        let t0 = Instant::now();
        let info = mgr.mount_capsule_auto_bridge(cap_file, "moe_0", OverlayMode::Replace, 16, 1e-4)?;
        auto_mount_us.push(t0.elapsed().as_secs_f64() * 1e6);
        let _ = mgr.unmount_capsule(&info.capsule_id);
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    Ok(Component5Report {
        procrustes_results,
        low_rank_results,
        hot_mount_median_us: median_ms(&mut mount_us),
        hot_unmount_median_us: median_ms(&mut unmount_us),
        auto_bridge_mount_median_us: median_ms(&mut auto_mount_us),
        resolve_zero_copy_median_us: median_ms(&mut resolve_us),
        hot_mount_iters: hot_iters,
    })
}

// ---------------------------------------------------------------------------
// Host telemetry & Markdown rendering
// ---------------------------------------------------------------------------

fn collect_host_info(requested_device: &str) -> HostInfo {
    let mut sys = System::new_all();
    sys.refresh_all();
    let cpu_brand = sys
        .cpus()
        .first()
        .map_or_else(|| "unknown".into(), |c| c.brand().trim().to_string());
    let mut sampler = TelemetrySampler::new();
    let tele = sampler.sample(None);
    let gib = (1024u64 * 1024 * 1024) as f64;
    let hostname = System::host_name().unwrap_or_else(|| "unknown".into());
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    HostInfo {
        hostname,
        timestamp_unix,
        cpu_brand,
        cpu_logical_cores: sys.cpus().len(),
        ram_total_gib: (tele.ram_total_bytes as f64) / gib,
        ram_available_gib: (tele.ram_available_bytes as f64) / gib,
        cpu_simd_tier: format!("{:?}", SimdTier::detect()),
        requested_device: requested_device.to_string(),
        nvml_available: sampler.has_nvml(),
        gpu_vram_total_gib: tele.gpu_vram_total_bytes.map(|b| (b as f64) / gib),
        gpu_vram_free_gib: tele.gpu_vram_free_bytes.map(|b| (b as f64) / gib),
        gpu_temp_celsius: tele.gpu_temp_celsius,
    }
}

fn render_markdown(r: &Phase8dReport) -> String {
    let mut md = String::new();
    md.push_str("# Phase 8D Experiment 8.12 — Desktop Benchmark Summary\n\n");
    md.push_str("## Host & Hardware Profile\n\n");
    md.push_str(&format!("- **Host**: `{}`\n", r.host.hostname));
    md.push_str(&format!(
        "- **CPU**: {} ({} logical cores, SIMD tier `{}`)\n",
        r.host.cpu_brand, r.host.cpu_logical_cores, r.host.cpu_simd_tier
    ));
    md.push_str(&format!(
        "- **Host RAM**: {:.1} GiB total ({:.1} GiB available)\n",
        r.host.ram_total_gib, r.host.ram_available_gib
    ));
    md.push_str(&format!("- **Selected device**: `{}`\n", r.host.requested_device));
    if let Some(vram) = r.host.gpu_vram_total_gib {
        md.push_str(&format!(
            "- **GPU VRAM (NVML)**: {:.2} GiB total ({:.2} GiB free, temp {:?} °C)\n",
            vram,
            r.host.gpu_vram_free_gib.unwrap_or(0.0),
            r.host.gpu_temp_celsius
        ));
    }
    md.push('\n');

    // Component 1
    md.push_str("## 1. Hardware Break-Even $S_{\\min}$ (Grouped Ragged $2^a / 2^a + 2^b$ vs Dense)\n\n");
    for block in r.component1_ragged_breakeven.cpu_results.iter().chain(&r.component1_ragged_breakeven.gpu_results) {
        md.push_str(&format!(
            "### `{}` — {} ({}) | `d={}, inter={}` | Dense: {:.3} ms | $S_{{\\min}}$: {:?}% (interp {:?}%)\n\n",
            block.shape_name,
            block.backend,
            block.format,
            block.d_model,
            block.inter_dim,
            block.dense_ms,
            block.s_min_empirical_pct,
            block.s_min_interpolated_pct.map(|v| (v * 10.0).round() / 10.0),
        ));
        md.push_str("| Sparsity (%) | Active / Total Units | Latency (ms) | Dense-Equiv GFLOP/s | Active GFLOP/s | Speedup vs Dense |\n");
        md.push_str("|---:|---:|---:|---:|---:|---:|\n");
        for p in &block.points {
            md.push_str(&format!(
                "| {:.0}% | {} / {} | {:.3} | {:.2} | {:.2} | {:.2}x |\n",
                p.sparsity_pct, p.active_units, p.total_units, p.latency_ms, p.dense_equiv_gflops, p.active_gflops, p.speedup_vs_dense
            ));
        }
        md.push('\n');
    }

    // Component 2
    let c2 = &r.component2_split_35b;
    md.push_str("## 2. Mode A vs Mode B Split-35B Execution\n\n");
    md.push_str(&format!(
        "- **Model**: {} layers ({:.1} GiB Q4), PCIe {:.1} GB/s, Host DRAM {:.1} GB/s, GPU scratch ring {} slots ({:.1} MiB)\n",
        c2.model_layers, c2.total_model_gib, c2.pcie_gbps, c2.dram_gbps, c2.ring_slots, c2.ring_total_mib
    ));
    md.push_str(&format!(
        "- **Optimal Mode B → Mode A transition `ubatch` by VRAM ratio**: `{:?}`\n\n",
        c2.optimal_transition_ubatch_by_ratio
    ));
    md.push_str("| VRAM Ratio | Cold Layers | ubatch | Mode A `sync_cuts` | Mode A DMA (MiB) | Mode A Plan (µs) | Mode B Plan | Mode B `handoff_count` | Pred Mode A (µs) | Pred Mode B (µs) | Selected Mode | GPU Prefill Upload |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|\n");
    for p in &c2.points {
        md.push_str(&format!(
            "| {:.0}% | {} | {} | {} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {} | {} |\n",
            p.vram_resident_ratio * 100.0,
            p.cold_layers,
            p.ubatch,
            p.mode_a_sync_cuts,
            p.mode_a_dma_mib,
            p.mode_a_plan_us,
            p.mode_b_kind,
            p.mode_b_handoff_count,
            p.predicted_mode_a_us,
            p.predicted_mode_b_us,
            p.selected_mode,
            p.gpu_prefill_upload
        ));
    }
    md.push('\n');

    // Component 3
    let c3 = &r.component3_self_draft;
    md.push_str("## 3. Self-Drafting via $\\mathcal{H}$ (15%–25% Active Subset, 0 Extra VRAM)\n\n");
    md.push_str(&format!(
        "- **Extra VRAM**: `{} bytes` | **3-tok verify ratio**: `{:?}` (meets <=1.3x target: `{:?}`) | **Best verify rows (α=0.75)**: `{:?}`\n\n",
        c3.extra_vram_bytes, c3.verify_3tok_step_ratio, c3.meets_3tok_target, c3.best_verify_rows_alpha_075
    ));
    md.push_str("| Target Frac | Actual Frac | Draft / Verify Experts | Miss Threshold | Select (µs) | Draft 1-tok (ms) | Plain 1-tok (ms) | Draft/Plain |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for f in &c3.fractions {
        md.push_str(&format!(
            "| {:.0}% | {:.1}% | {} / {} | {:.4} | {:.2} | {:.3} | {:.3} | {:.2}x |\n",
            f.target_fraction * 100.0,
            f.actual_fraction * 100.0,
            f.draft_experts,
            f.verify_experts,
            f.miss_threshold,
            f.select_us,
            f.draft_1tok_ms,
            f.plain_1tok_ms,
            f.draft_to_plain_ratio
        ));
    }
    md.push('\n');
    md.push_str("| Verify Rows | Draft Tokens | Verify (ms) | Verify/Plain | Net Speedup (α=0.65) | Net Speedup (α=0.75) | Net Speedup (α=0.85) |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|\n");
    for v in &c3.verify_sweep {
        md.push_str(&format!(
            "| {} | {} | {:.3} | {:.2}x | {:.2}x | {:.2}x | {:.2}x |\n",
            v.verify_rows, v.draft_tokens, v.verify_ms, v.verify_to_plain_ratio,
            v.net_speedup_alpha_065, v.net_speedup_alpha_075, v.net_speedup_alpha_085
        ));
    }
    md.push('\n');

    // Component 4
    let c4 = &r.component4_elastic_yield;
    md.push_str("## 4. Sub-Second Consumer Yield, Elastic Recovery & Starting-State Invariance\n\n");
    md.push_str(&format!(
        "- **Yield reaction latency**: median `{:.4} ms`, p95 `{:.4} ms`, max `{:.4} ms` (sub-second `< 1000 ms`: `{}`, `< 5 ms`: `{}`)\n",
        c4.yield_median_ms, c4.yield_p95_ms, c4.yield_max_ms, c4.sub_second_yield_pass, c4.sub_5ms_yield_pass
    ));
    md.push_str(&format!(
        "- **Shed / Recovery**: shed {} stateless experts ({:.1} MiB freed), recovered {} experts (react `{:.4} ms`, bg `mmap` join `{:.4} ms`)\n",
        c4.shed_experts_count, c4.freed_mib, c4.recovered_experts_count, c4.recovery_react_ms, c4.recovery_bg_join_ms
    ));
    md.push_str(&format!(
        "- **Cache safety**: KV invalidations = `{}`, Recurrent invalidations = `{}`\n",
        c4.kv_cache_invalidations, c4.recurrent_cache_invalidations
    ));
    md.push_str(&format!(
        "- **Starting-state invariance (All-Off == All-On == Partial → $A^*$)**: `{}`\n\n",
        c4.all_invariance_checks_passed
    ));
    md.push_str("| Budget Fraction | Budget (MiB) | Converged $|A^*|$ | Invariance Holds | Check Time (ms) |\n");
    md.push_str("|---:|---:|---:|---|---:|\n");
    for chk in &c4.invariance_checks {
        md.push_str(&format!(
            "| {:.0}% | {:.1} | {} | {} | {:.3} |\n",
            chk.budget_fraction * 100.0,
            chk.budget_mib,
            chk.converged_active_count,
            chk.invariance_holds,
            chk.check_ms
        ));
    }
    md.push('\n');

    // Component 5
    let c5 = &r.component5_bridge_hotmount;
    md.push_str("## 5. Cross-Base Procrustes / Low-Rank `Bridge` & Capsule Hot-Mount\n\n");
    md.push_str("| Bridge Kind | Host Dim | Capsule Dim | Rank | Probes | Fit Latency (ms) | In Residual | Out Residual | Router Dot Cos (Mean) | Router Dot Cos (Min) |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for b in c5.procrustes_results.iter().chain(&c5.low_rank_results) {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.3} | {:.2e} | {} | {:.6} | {:.6} |\n",
            b.kind,
            b.host_dim,
            b.capsule_dim,
            b.rank.map_or_else(|| "-".into(), |r| r.to_string()),
            b.n_probes,
            b.fit_ms,
            b.in_residual_error,
            b.out_residual_error.map_or_else(|| "-".into(), |v| format!("{v:.2e}")),
            b.router_dot_cosine_mean,
            b.router_dot_cosine_min
        ));
    }
    md.push('\n');
    md.push_str(&format!(
        "- **`RuntimeOverlayManager` / `OverlaySession` hot-mount** ({} iters): mount `{:.2} µs`, zero-copy resolve `{:.2} µs`, unmount `{:.2} µs`, auto-bridge mount `{:.2} µs`\n",
        c5.hot_mount_iters,
        c5.hot_mount_median_us,
        c5.resolve_zero_copy_median_us,
        c5.hot_unmount_median_us,
        c5.auto_bridge_mount_median_us
    ));

    md
}

fn main() {
    if let Err(err) = run() {
        eprintln!("phase8d-bench error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let (device, device_label) = resolve_device(&args.device)?;
    let host = collect_host_info(&device_label);

    let c1 = run_component1(&device, &device_label, args.iters, args.warmup)?;
    let c2 = run_component2(&device_label, args.iters)?;
    let c3 = run_component3(args.iters, args.warmup)?;
    let c4 = run_component4(args.iters)?;
    let c5 = run_component5(args.iters)?;

    let report = Phase8dReport {
        experiment: "Phase 8D Exp 8.12 (Desktop)".into(),
        host,
        component1_ragged_breakeven: c1,
        component2_split_35b: c2,
        component3_self_draft: c3,
        component4_elastic_yield: c4,
        component5_bridge_hotmount: c5,
    };

    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("failed to create output dir '{}': {e}", args.out_dir.display()))?;
    let json_path = args.out_dir.join("exp8_12_desktop.json");
    let md_path = args.out_dir.join("exp8_12_desktop.md");

    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize JSON report: {e}"))?;
    fs::write(&json_path, json)
        .map_err(|e| format!("failed to write '{}': {e}", json_path.display()))?;

    let md = render_markdown(&report);
    fs::write(&md_path, &md)
        .map_err(|e| format!("failed to write '{}': {e}", md_path.display()))?;

    println!("\nWrote Phase 8D Exp 8.12 reports:");
    println!("  JSON: {}", json_path.display());
    println!("  MD:   {}", md_path.display());
    Ok(())
}
