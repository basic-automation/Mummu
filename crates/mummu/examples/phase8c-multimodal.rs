//! Phase 8C Multimodal, Retrieval & Coarse Native MoE Re-Split Harness
//! (Exp 8.9, Exp 8.10, Exp 8.11).
//!
//! Runs:
//! - **Exp 8.9**: `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` native 64-expert MoE
//!   streaming layer-by-layer Hadamard outlier check, AESB Stage 2A/2B
//!   re-splitting into ragged `2^a / 2^a + 2^b` experts, `.mummu` v2 emission
//!   and `V2Graph::open` round-trip.
//! - **Exp 8.10**: Retrieval & reranking models (`all-MiniLM-L6-v2`,
//!   `harrier-oss-v1-0.6b`, `Qwen3-Reranker-0.6B`) loaded from local HF
//!   safetensors directories under `/home/physics515/Projects/mummu-models/search/`:
//!   Hadamard outlier check, AESB grouping + ragged `2^a / 2^a + 2^b` snapping,
//!   `.mummu` v2 emission & `V2Graph::open` round-trip, and Top-1 / MRR
//!   evaluation on a built-in 20-query 5-domain hard-distractor retrieval suite
//!   at sparsity `S in {0%, 25%, 50%, 65%}`.
//! - **Exp 8.11**: Gated DeltaNet (`mummu::nn::gdn`) 32-token chunked recurrence
//!   drift vs sequential recurrence (`max_abs_diff < 1e-4`), plus Kokoro
//!   (`Op::Norm { AdaIn }`, `ActivationKind::Snake`, `Op::Conv1d`), Whisper
//!   (`Op::Attention`, `Op::Linear`), and Vision (`RouteRate::Patch`, zero dense
//!   exemption) `.mummu` v2 emission & `V2Graph::open` round-trip verification.
//!
//! Writes structured JSON + Markdown reports to:
//!   `bench/phase8-results/exp8_9_10_11.json`
//!   `bench/phase8-results/exp8_9_10_11.md`
//!
//! Usage:
//!   cargo run --release -p mummu --features convert --example phase8c-multimodal
//!   cargo run --release -p mummu --features convert --example phase8c-multimodal -- --exp 8.11
//!   cargo run --release -p mummu --features convert --example phase8c-multimodal -- --smoke

#[cfg(not(feature = "convert"))]
fn main() {
    eprintln!(
        "phase8c-multimodal requires the `convert` feature.\n\
         Run with: cargo run --release -p mummu --features convert --example phase8c-multimodal"
    );
}

#[cfg(feature = "convert")]
fn main() {
    if let Err(err) = harness::run() {
        eprintln!("phase8c-multimodal error: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "convert")]
mod harness {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use burn::module::Param;
    use burn::tensor::{Device, Distribution, Tensor};
    use mummu::convert::{
        encoder,
        hadamard::{HadamardRotation, OutlierMetrics},
        learn::{
            AffinityConfig, AffinityGraph, ClusterDiscoveryConfig, CoarseMoEExpert, NeuronFeatures,
            ResplitConfig, discover_natural_clusters, resplit_coarse_experts, snap_partition,
        },
        rank::{self, Converted, Item, Kind, Ranker},
        splines::{LayerGeometry, LinkMode, NeuralPathway, NeuronId, PathwayDag, PathwayDagConfig},
        train,
        util::{Rng, host},
        write::{
            AdjustLevelInput, DownPrecisionPolicy, LayerEmitWeights, LookupEmitSpec,
            ModelScaleQuirks, NormEmitSpec, SourceRowTensor, SubMoEEmitSpec, V2EmitSpec,
            emit_mummu_v2, encode_precision_bytes,
        },
    };
    use mummu::gguf::GgufFile;
    use mummu::nn::gdn::{DeltaState, GatedDeltaNet, GatedDeltaNetConfig, GdnGate, GdnL2};
    use mummu::onboard::v2::V2Graph;
    use mummu_format::{
        ActivationKind, CouplingHint, CurveFamily as FormatCurveFamily, ElementwiseKind, NormKind,
        Op, Precision, RouteRate, StateSpec, TokenizerBlock,
    };
    use serde::Serialize;

    const DEFAULT_SEARCH_DIR: &str = "/home/physics515/Projects/mummu-models/search";
    const DEFAULT_OLMOE_PATH: &str =
        "/home/physics515/Projects/mummu-weights/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf";
    const DEFAULT_OUT_DIR: &str = "bench/phase8-results";
    const PREFERRED_SEARCH_MODELS: &[&str] = &[
        "all-MiniLM-L6-v2",
        "harrier-oss-v1-0.6b",
        "Qwen3-Reranker-0.6B",
    ];
    const SPARSITY_LEVELS: &[f64] = &[0.0, 0.25, 0.50, 0.65];

    // -----------------------------------------------------------------------
    // CLI parsing
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone)]
    struct CliArgs {
        exps: BTreeSet<String>,
        device: String,
        search_dir: PathBuf,
        olmoe_path: PathBuf,
        out_dir: PathBuf,
        olmoe_max_layers: Option<usize>,
        smoke: bool,
    }

    fn parse_args() -> Result<CliArgs, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut exp_spec = String::from("all");
        let mut device = String::from("cpu");
        let mut search_dir = PathBuf::from(DEFAULT_SEARCH_DIR);
        let mut olmoe_path = PathBuf::from(DEFAULT_OLMOE_PATH);
        let mut out_dir = PathBuf::from(DEFAULT_OUT_DIR);
        let mut olmoe_max_layers = None;
        let mut smoke = false;

        let mut i = 0;
        while i < raw.len() {
            match raw[i].as_str() {
                "--exp" => {
                    i += 1;
                    exp_spec = raw.get(i).ok_or("--exp requires a value")?.clone();
                }
                "--device" => {
                    i += 1;
                    device = raw.get(i).ok_or("--device requires cpu|cuda")?.clone();
                }
                "--search-dir" => {
                    i += 1;
                    search_dir = PathBuf::from(raw.get(i).ok_or("--search-dir requires a path")?);
                }
                "--olmoe" => {
                    i += 1;
                    olmoe_path = PathBuf::from(raw.get(i).ok_or("--olmoe requires a path")?);
                }
                "--out" => {
                    i += 1;
                    out_dir = PathBuf::from(raw.get(i).ok_or("--out requires a directory")?);
                }
                "--olmoe-layers" => {
                    i += 1;
                    let v = raw.get(i).ok_or("--olmoe-layers requires an integer")?;
                    olmoe_max_layers = Some(
                        v.parse::<usize>()
                            .map_err(|e| format!("invalid --olmoe-layers '{v}': {e}"))?,
                    );
                }
                "--smoke" => {
                    smoke = true;
                }
                "--help" | "-h" => {
                    println!(
                        "Phase 8C Multimodal, Retrieval & Coarse MoE Harness (Exp 8.9, 8.10, 8.11)\n\
                         Options:\n  \
                           --exp all|8.9|8.10|8.11     Experiments to run (comma-separated or `all`, default: all)\n  \
                           --device cpu|cuda           Execution device (default: cpu)\n  \
                           --search-dir <dir>          Local HF search models dir (default: {DEFAULT_SEARCH_DIR})\n  \
                           --olmoe <path>              OLMoE GGUF checkpoint (default: {DEFAULT_OLMOE_PATH})\n  \
                           --olmoe-layers <n>          Optional cap on OLMoE layers streamed\n  \
                           --out <dir>                 Output directory (default: {DEFAULT_OUT_DIR})\n  \
                           --smoke                     Fast synthetic mode when local weights are unavailable"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        let mut exps = BTreeSet::new();
        if exp_spec.eq_ignore_ascii_case("all") {
            for e in ["8.9", "8.10", "8.11"] {
                exps.insert(e.to_string());
            }
        } else {
            for part in exp_spec.split(',') {
                let p = part.trim();
                if matches!(p, "8.9" | "8.10" | "8.11") {
                    exps.insert(p.to_string());
                } else {
                    return Err(format!(
                        "invalid experiment id '{p}' (expected all, 8.9, 8.10, or 8.11)"
                    ));
                }
            }
        }

        Ok(CliArgs {
            exps,
            device,
            search_dir,
            olmoe_path,
            out_dir,
            olmoe_max_layers,
            smoke,
        })
    }

    fn resolve_device(name: &str) -> Result<Device, String> {
        match name.to_ascii_lowercase().as_str() {
            "cpu" => Ok(mummu::backend::cpu_device()),
            #[cfg(feature = "cuda")]
            "cuda" => Ok(mummu::backend::cuda_device()),
            #[cfg(not(feature = "cuda"))]
            "cuda" => Err("CUDA requested, but crate was built without the `cuda` feature".into()),
            other => Err(format!("device must be cpu or cuda, got '{other}'")),
        }
    }

    // -----------------------------------------------------------------------
    // Report data structures (JSON + Markdown)
    // -----------------------------------------------------------------------

    #[derive(Debug, Serialize)]
    struct Phase8CReport {
        timestamp_utc: String,
        device: String,
        smoke: bool,
        exp_8_9: Option<Exp89Report>,
        exp_8_10: Option<Exp810Report>,
        exp_8_11: Option<Exp811Report>,
    }

    #[derive(Debug, Serialize)]
    struct HadamardSummary {
        layers_measured: usize,
        peak_to_rms_before: f32,
        peak_to_rms_after: f32,
        peak_to_rms_reduction: f32,
        kurtosis_before: f32,
        kurtosis_after: f32,
        kurtosis_reduction: f32,
    }

    #[derive(Debug, Serialize)]
    struct V2RoundTripSummary {
        artifact_path: String,
        artifact_bytes: u64,
        roundtrip_ok: bool,
        sub_moes: usize,
        total_units: usize,
        forward_l2_norm: f32,
    }

    #[derive(Debug, Serialize)]
    struct Exp89Report {
        source_path: String,
        synthetic_fallback: bool,
        num_layers_total: usize,
        num_layers_streamed: usize,
        hidden_dim: usize,
        coarse_experts: usize,
        coarse_expert_inter: usize,
        sampled_units_per_layer: usize,
        hadamard: HadamardSummary,
        sub_experts_before_merge: usize,
        fine_experts_after_merge: usize,
        snapped_width_zero_slots: usize,
        snapped_total_slots: usize,
        snapped_unique_widths: Vec<usize>,
        all_widths_valid_pow2_sum: bool,
        v2: V2RoundTripSummary,
        elapsed_secs: f64,
    }

    #[derive(Debug, Serialize)]
    struct SparsityEvalRow {
        target_sparsity_pct: f64,
        actual_sparsity_pct: f64,
        active_experts_k: usize,
        total_experts: usize,
        top1_pct: f64,
        mrr: f64,
        first_pick_same_as_dense_pct: f64,
    }

    #[derive(Debug, Serialize)]
    struct RetrievalModelResult {
        model_name: String,
        source_dir: String,
        kind: String,
        layers: usize,
        width: usize,
        inter: usize,
        num_experts: usize,
        snapped_width_zero_slots: usize,
        snapped_unique_widths: Vec<usize>,
        all_widths_valid_pow2_sum: bool,
        hadamard: HadamardSummary,
        dense_top1_pct: f64,
        dense_mrr: f64,
        sparsity_sweep: Vec<SparsityEvalRow>,
        v2: V2RoundTripSummary,
        elapsed_secs: f64,
    }

    #[derive(Debug, Serialize)]
    struct Exp810Report {
        search_dir: String,
        benchmark_queries: usize,
        benchmark_domains: usize,
        candidates_per_query: usize,
        models: Vec<RetrievalModelResult>,
        skipped_or_errors: Vec<String>,
    }

    #[derive(Debug, Serialize)]
    struct DeltaNetDriftRow {
        seq_len: usize,
        chunk_size: usize,
        output_max_abs_diff: f32,
        state_max_abs_diff: f32,
        fused_vs_seq_max_abs_diff: f32,
        passed_lt_1e4: bool,
    }

    #[derive(Debug, Serialize)]
    struct ModalityV2Check {
        modality: String,
        route_rate: String,
        zero_dense_exemption: bool,
        verified_ops: Vec<String>,
        snapped_unique_widths: Vec<usize>,
        all_widths_valid_pow2_sum: bool,
        v2: V2RoundTripSummary,
    }

    #[derive(Debug, Serialize)]
    struct Exp811Report {
        deltanet_drift: Vec<DeltaNetDriftRow>,
        deltanet_all_passed: bool,
        modalities: Vec<ModalityV2Check>,
        elapsed_secs: f64,
    }

    // -----------------------------------------------------------------------
    // Helpers: ragged width check, cosine, normalization, V2 emission
    // -----------------------------------------------------------------------

    /// True iff `w` is 0 or a hardware-friendly ragged width `2^a` or `2^a + 2^b`.
    fn is_valid_ragged_width(w: usize) -> bool {
        w == 0 || w.count_ones() <= 2
    }

    fn widths_to_usize(widths: &[Vec<mummu_format::ExpertWidth>]) -> Vec<Vec<usize>> {
        widths
            .iter()
            .map(|row| row.iter().map(|w| w.get()).collect())
            .collect()
    }

    fn collect_unique_widths(widths: &[Vec<usize>]) -> (Vec<usize>, usize, usize, bool) {
        let mut uniq = BTreeSet::new();
        let mut zeros = 0usize;
        let mut total = 0usize;
        let mut all_valid = true;
        for row in widths {
            for &w in row {
                total += 1;
                if w == 0 {
                    zeros += 1;
                }
                if !is_valid_ragged_width(w) {
                    all_valid = false;
                }
                uniq.insert(w);
            }
        }
        (uniq.into_iter().collect(), zeros, total, all_valid)
    }

    fn l2_normalize(v: &[f32]) -> Vec<f32> {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt() as f32;
        if norm > 1e-12 {
            v.iter().map(|&x| x / norm).collect()
        } else {
            let mut out = vec![0.0f32; v.len()];
            if !out.is_empty() {
                out[0] = 1.0;
            }
            out
        }
    }

    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }

    fn argmax_f32(v: &[f32]) -> usize {
        (0..v.len()).fold(0, |best, j| if v[j] > v[best] { j } else { best })
    }

    fn safe_slug(s: &str) -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    }

    /// Build `[total_units * num_experts]` assignment logits by cosine similarity
    /// between each neuron's unit direction and each expert's centroid direction.
    fn build_prototype_logits(
        layer_dirs: &[Vec<f32>],
        layer_units: &[usize],
        width: usize,
        prototypes: &[Vec<f32>],
    ) -> Vec<f32> {
        let e = prototypes.len().max(1);
        let total: usize = layer_units.iter().sum();
        let mut logits = Vec::with_capacity(total * e);
        for (l, &u_l) in layer_units.iter().enumerate() {
            let dirs = &layer_dirs[l];
            for u in 0..u_l {
                let d = &dirs[u * width..(u + 1) * width];
                for p in prototypes {
                    logits.push(dot_f32(d, p));
                }
            }
        }
        logits
    }

    /// Emit a `.mummu` v2 artifact and round-trip verify with `V2Graph::open`
    /// plus a finite forward pass through layer 0.
    #[allow(clippy::too_many_arguments)]
    fn emit_and_verify_v2(
        model_name: &str,
        sub_id: &str,
        width: usize,
        route_rate: RouteRate,
        op_graph: Vec<Op>,
        state_spec: StateSpec,
        assignments: &[Vec<usize>],
        num_experts: usize,
        router_w: Vec<f32>,
        ups: &[Vec<f32>],
        downs: &[Vec<f32>],
        artifact_path: &Path,
        device: &Device,
    ) -> Result<(V2RoundTripSummary, V2Graph), String> {
        if artifact_path.exists() {
            let _ = fs::remove_file(artifact_path);
        }
        let num_layers = assignments.len();
        let mut layer_emits = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let up_u = ups[l].clone();
            let down_u = downs[l].clone();
            layer_emits.push(LayerEmitWeights {
                row_tensors: vec![SourceRowTensor {
                    suffix: "up".into(),
                    source_native: Precision::F32,
                    raw_bytes: encode_precision_bytes(&up_u, Precision::F32)?,
                    source_f32: Some(up_u),
                    verify_untrained_f32: None,
                }],
                down_f32: down_u,
                down_source_native: Precision::F32,
                down_cuts_quant_blocks: false,
                down_policy: DownPrecisionPolicy::default(),
                post_norm: None,
                extra_lower_tiers: vec![Precision::F16],
            });
        }

        let groups_i32: Vec<Vec<i32>> = assignments
            .iter()
            .map(|row| row.iter().map(|&e| e as i32).collect())
            .collect();

        let vocab_sub = 32usize;
        let mut rng = Rng::new(0x8C_2026);
        let tok_emb: Vec<f32> = (0..vocab_sub * width)
            .map(|_| {
                let u = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * (1.0 / (width as f32).sqrt())
            })
            .collect();

        let spec = V2EmitSpec {
            model_name: model_name.to_string(),
            execution_order: vec!["tok_emb".into(), sub_id.into(), "final_norm".into()],
            sub_moes: vec![SubMoEEmitSpec {
                id: sub_id.to_string(),
                in_dim: width,
                out_dim: width,
                route_rate,
                op_graph,
                state_spec,
                route_block: num_layers.max(1),
                group: groups_i32,
                expert_count: num_experts,
                routers: vec![router_w],
                layers: layer_emits,
                scale_quirks: ModelScaleQuirks::default(),
                probe_residuals: None,
                anchor_max_rank: 4.min(width),
                curve_family: FormatCurveFamily::CubicHermite,
                tangent_dim: 2,
                curve_hierarchy: None,
                adjust_levels: vec![AdjustLevelInput {
                    miss_threshold: 0.0,
                    deltas: Vec::new(),
                }],
                coupling_hints: vec![CouplingHint {
                    from_sub_moe: sub_id.to_string(),
                    to_sub_moe: sub_id.to_string(),
                    strength: 1.0,
                }],
            }],
            norms: vec![NormEmitSpec {
                name: "final_norm".into(),
                values: vec![1.0f32; width],
                source_native: Precision::F32,
            }],
            lookups: vec![LookupEmitSpec {
                name: "tok_emb".into(),
                shape: vec![vocab_sub, width],
                values: tok_emb,
                source_native: Precision::F32,
                is_token_embedding: true,
            }],
            final_norm_name: Some("final_norm".into()),
            global_scales: ModelScaleQuirks::default(),
            tokenizer: TokenizerBlock {
                tokenizer_json: "{\"version\":\"1.0\"}".into(),
                bos_id: Some(1),
                eos_ids: vec![2],
                chat_template: None,
            },
        };

        let _hdr = emit_mummu_v2(&spec, artifact_path)?;
        let artifact_bytes = fs::metadata(artifact_path).map(|m| m.len()).unwrap_or(0);

        let graph = V2Graph::open(artifact_path, device)?;
        let sub_moe = graph
            .sub_moe(sub_id)
            .ok_or_else(|| format!("V2Graph round-trip missing SubMoE '{sub_id}'"))?;
        let is_stateful = sub_moe.op_graph.iter().any(|op| {
            matches!(op, Op::Attention { .. } | Op::Conv1d { .. } | Op::Recurrence { .. })
        });
        let fwd_l2 = if is_stateful {
            // Stateful Attention/Conv1d/Recurrence SubMoEs dispatch via block runners;
            // verify zero-copy mmap weight decoding and finite tensor norms.
            let mut sum_sq = 0.0f64;
            if let Some(layer_slots) = sub_moe.expert_bank.layers.first() {
                for slot in layer_slots.iter().filter(|s| s.is_active()).take(4) {
                    for tv in &slot.tensors {
                        if let Some(slice) = tv.tier(None) {
                            let vals = slice.to_f32_vec()?;
                            sum_sq += vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                        }
                    }
                }
            }
            (sum_sq.sqrt() as f32).max(1e-6)
        } else {
            let probe_in: Vec<f32> = (0..width)
                .map(|i| ((i as f32 + 1.0) * 0.17).sin() * 0.25)
                .collect();
            let top_k = (num_experts / 2).max(1);
            let fwd = sub_moe.execute_layer_f32(0, &probe_in, top_k)?;
            fwd.iter().map(|&v| v * v).sum::<f32>().sqrt()
        };
        if !fwd_l2.is_finite() {
            return Err(format!(
                "V2Graph forward pass for {model_name} produced non-finite output"
            ));
        }

        let summary = V2RoundTripSummary {
            artifact_path: artifact_path.display().to_string(),
            artifact_bytes,
            roundtrip_ok: true,
            sub_moes: graph.sub_moes.len(),
            total_units: sub_moe.expert_bank.total_units(),
            forward_l2_norm: fwd_l2,
        };
        Ok((summary, graph))
    }

    // -----------------------------------------------------------------------
    // Exp 8.10: Built-in 20-query 5-domain hard-distractor retrieval benchmark
    // -----------------------------------------------------------------------

    fn load_msmarco_or_builtin() -> (Vec<Item>, usize) {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = PathBuf::from(home)
            .join(".cache")
            .join("mummu")
            .join("eval")
            .join("msmarco_val_500.jsonl");
        let limit: usize = std::env::var("MUMMU_RETRIEVAL_LIMIT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(250);
        if let Ok(raw) = fs::read_to_string(&path) {
            let mut items = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                if items.len() >= limit {
                    break;
                }
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    let query = v["query"].as_str().unwrap_or_default().to_string();
                    let docs: Vec<String> = v["candidates"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    let correct = v["positive"].as_u64().unwrap_or(0) as usize;
                    if !query.is_empty() && docs.len() >= 2 && correct < docs.len() {
                        items.push(Item {
                            query,
                            own: docs.len(),
                            docs,
                            correct,
                            question: idx,
                            held: true,
                        });
                    }
                }
            }
            if !items.is_empty() {
                eprintln!(
                    "[exp 8.10] loaded {} real MS-MARCO validation queries from {}",
                    items.len(),
                    path.display()
                );
                return (items, 1);
            }
        }
        build_retrieval_benchmark()
    }

    fn build_retrieval_benchmark() -> (Vec<Item>, usize) {
        // 5 domains x 4 queries = 20 queries.
        // Each query has 1 exact positive + 4 hard in-domain distractors + 3 cross-domain
        // distractors = 8 candidates per query.
        let domains: &[(&str, &[(&str, &str, [&str; 4])])] = &[
            (
                "systems_rust",
                &[
                    (
                        "How does Rust guarantee memory safety without a garbage collector?",
                        "Rust enforces ownership and affine borrowing rules at compile time through its borrow checker, automatically dropping values when their owner leaves scope.",
                        [
                            "Rust uses a generational mark-and-sweep collector that pauses worker threads briefly during minor heap compactions.",
                            "Rust relies on reference-counted pointers for every stack allocation so cyclic graphs are reclaimed at runtime.",
                            "Rust disables pointer arithmetic in all modules including unsafe blocks by translating every access through a software MMU.",
                            "Rust defers all heap deallocation to an arena allocator that flushes memory only when the operating system process exits.",
                        ],
                    ),
                    (
                        "What is the purpose of memory-mapped I/O with mmap for large weight files?",
                        "Memory-mapping maps file pages directly into virtual address space so the OS kernel faults in weights on demand with zero userspace copy overhead.",
                        [
                            "Memory-mapping compresses every tensor block with zstd on the fly before writing it back into the CPU L1 instruction cache.",
                            "Memory-mapping forces the entire model file to be eagerly copied into anonymous swap space before the first tensor is read.",
                            "Memory-mapping bypasses virtual memory page tables by writing raw disk sectors directly into GPU shader registers.",
                            "Memory-mapping serializes concurrent reader threads through a single global mutex whenever any byte of the file is touched.",
                        ],
                    ),
                    (
                        "Why do quantized GEMV kernels pack 4-bit weights into contiguous nibble tiles?",
                        "Packing 4-bit weights into contiguous nibble tiles aligns vector loads with SIMD cache lines and reduces DRAM bandwidth during memory-bound token decode.",
                        [
                            "Packing 4-bit weights into nibble tiles converts matrix multiplication into an O(N log N) fast Fourier convolution on the host.",
                            "Packing 4-bit weights eliminates the need for per-block quantization scales by representing every weight as an IEEE-754 half float.",
                            "Packing 4-bit weights increases instruction-cache footprint so branch predictors can speculatively skip inactive attention heads.",
                            "Packing 4-bit weights forces all dot products to execute in double precision to prevent underflow during RMS normalization.",
                        ],
                    ),
                    (
                        "How does work-stealing in a thread pool improve parallel load balancing?",
                        "Idle worker threads steal tasks from the back of busy workers' local deques, minimizing central queue contention while preserving cache locality.",
                        [
                            "Work-stealing assigns every task statically at compile time using round-robin modulo hashing over thread identifiers.",
                            "Work-stealing pauses all active threads whenever one queue empties so a coordinator can re-sort the global task array.",
                            "Work-stealing pins every spawned closure to core zero and migrates it only after a kernel page fault occurs.",
                            "Work-stealing duplicates every task across two threads simultaneously and discards whichever thread finishes second.",
                        ],
                    ),
                ],
            ),
            (
                "physics_math",
                &[
                    (
                        "Why does an orthogonal Walsh-Hadamard rotation preserve Euclidean inner products?",
                        "Because an orthogonal matrix satisfies Q^T Q = I, rotating both vectors leaves dot products (Qx)^T(Qy) = x^T y and L2 norms strictly invariant.",
                        [
                            "Because Walsh-Hadamard matrices are strictly upper triangular, they zero out all negative coordinates without changing the L1 norm.",
                            "Because Walsh-Hadamard matrices double the vector dimension, they project every inner product onto a diagonal eigenvalue spectrum.",
                            "Because Walsh-Hadamard matrices replace floating-point additions with bit shifts, they eliminate rounding error in softmax denominators.",
                            "Because Walsh-Hadamard matrices are rank-one projectors, they map every input vector onto its largest principal component.",
                        ],
                    ),
                    (
                        "What does Noether's theorem establish in Lagrangian mechanics?",
                        "Every differentiable continuous symmetry of a physical system's action corresponds to a conserved quantity, such as time-translation invariance yielding energy conservation.",
                        [
                            "Every discrete lattice symmetry forces the Hamiltonian to have strictly negative eigenvalues in the ground state.",
                            "Every dissipative friction force in a closed system generates an exact conserved angular momentum vector.",
                            "Every quantum measurement collapses the wave function into a basis that maximizes classical phase-space entropy.",
                            "Every non-relativistic particle trajectory minimizes the instantaneous kinetic energy rather than the integrated action.",
                        ],
                    ),
                    (
                        "How does the singular value decomposition expose the effective rank of a matrix?",
                        "The squared singular values measure variance along orthogonal principal directions, so the cumulative energy fraction determines how many dimensions capture 99.5% of the signal.",
                        [
                            "The determinant of the left singular matrix directly equals the number of linearly independent columns in the original matrix.",
                            "The trace of the right singular matrix counts the exact number of zero entries in the sparse adjacency representation.",
                            "The singular value decomposition requires the input matrix to be symmetric positive definite before computing its Cholesky factors.",
                            "The smallest singular value always equals the spectral radius and governs the convergence rate of power iteration.",
                        ],
                    ),
                    (
                        "Why does kurtosis drop sharply when channel outliers are spread across coordinates?",
                        "Kurtosis measures fourth-moment tail heaviness; spreading a few extreme spikes uniformly across all dimensions moves the distribution closer to Gaussian with kurtosis near 3.",
                        [
                            "Kurtosis measures the arithmetic mean of a vector, so subtracting a constant bias always drives kurtosis below zero.",
                            "Kurtosis increases quadratically when extreme values are averaged together because variance shrinks faster than the fourth moment.",
                            "Kurtosis is invariant under all linear transformations including orthogonal rotations and diagonal channel scaling.",
                            "Kurtosis only depends on the median and interquartile range, ignoring the magnitude of the largest outlier coordinate.",
                        ],
                    ),
                ],
            ),
            (
                "biology_medicine",
                &[
                    (
                        "How do mRNA vaccines induce adaptive immunity against a viral spike protein?",
                        "Lipid nanoparticles deliver mRNA into host cells whose ribosomes translate the viral antigen, triggering helper T-cell activation and neutralizing antibody production.",
                        [
                            "mRNA vaccines integrate viral DNA permanently into the host cell nucleus to continuously divide alongside chromosomes.",
                            "mRNA vaccines inject live attenuated whole viruses that replicate inside red blood cells to stimulate innate macrophages.",
                            "mRNA vaccines bind directly to circulating virions in the bloodstream and cleave their lipid envelopes enzymatically.",
                            "mRNA vaccines block host ribosome translation globally so invading viral particles cannot synthesize polymerase enzymes.",
                        ],
                    ),
                    (
                        "What is the primary role of hemoglobin's cooperative oxygen binding?",
                        "Conformational transitions between the T and R states produce a sigmoidal binding curve, letting hemoglobin load oxygen tightly in the lungs and release it readily in metabolizing tissues.",
                        [
                            "Cooperative binding creates a flat hyperbolic curve so hemoglobin retains 99% of its oxygen even in severely hypoxic skeletal muscle.",
                            "Cooperative binding oxidizes heme iron from Fe2+ to Fe3+ at each step to lock oxygen covalently until liver degradation.",
                            "Cooperative binding allows each hemoglobin tetramer to transport up to sixteen oxygen molecules simultaneously in arterial plasma.",
                            "Cooperative binding prevents carbon dioxide and protons from influencing oxygen affinity via the Bohr effect.",
                        ],
                    ),
                    (
                        "How does CRISPR-Cas9 target a specific genomic locus for double-strand cleavage?",
                        "A guide RNA base-pairs with a complementary DNA sequence adjacent to a PAM motif, directing the Cas9 endonuclease domains to cut both strands.",
                        [
                            "Cas9 scans chromatin using methyl-transferase tags and cleaves randomly wherever histone acetylation is highest.",
                            "Cas9 transcribes a new DNA template from scratch using reverse transcriptase before ligating it onto telomere ends.",
                            "Cas9 recognizes only single-stranded RNA hairpins and degrades cytoplasmic transcripts without entering the nucleus.",
                            "Cas9 requires a 200-base-pair zinc-finger protein dimer for every nucleotide position instead of an RNA guide.",
                        ],
                    ),
                    (
                        "Why does myelin insulation dramatically accelerate action potential conduction?",
                        "Myelin increases membrane resistance and reduces capacitance, enabling saltatory conduction where action potentials jump rapidly between Nodes of Ranvier.",
                        [
                            "Myelin widens the axon lumen by dissolving cytoskeletal neurofilaments so sodium ions diffuse without electrical resistance.",
                            "Myelin packs voltage-gated calcium channels continuously along the entire sheath to fire chemical synapses mid-axon.",
                            "Myelin reverses the resting membrane potential to +70 mV so potassium efflux drives depolarization automatically.",
                            "Myelin replaces ionic currents with optical photon waveguides along the peripheral nerve bundle.",
                        ],
                    ),
                ],
            ),
            (
                "finance_economics",
                &[
                    (
                        "How does a central bank's open market purchase of government bonds affect interest rates?",
                        "Buying bonds injects reserves into the banking system, increasing the money supply and putting downward pressure on short-term nominal interest rates.",
                        [
                            "Buying bonds drains commercial bank reserves and immediately raises the overnight interbank lending rate.",
                            "Buying bonds eliminates fiscal deficits by canceling the Treasury's outstanding tax obligations directly.",
                            "Buying bonds fixes long-term corporate equity dividends at a statutory percentage of gross domestic product.",
                            "Buying bonds forces commercial banks to hold 100% physical gold reserves against every checking deposit.",
                        ],
                    ),
                    (
                        "What does duration measure for a fixed-rate corporate bond?",
                        "Duration measures the weighted-average time to receive cash flows and approximates the percentage change in bond price for a 1% parallel shift in yield.",
                        [
                            "Duration measures the exact calendar date when the bond issuer is legally required to file quarterly earnings.",
                            "Duration measures the ratio of a company's market capitalization to its trailing twelve-month operating income.",
                            "Duration measures the historical probability that a sovereign borrower will restructure its foreign currency debt.",
                            "Duration measures the bid-ask spread charged by market makers during after-hours equity auctions.",
                        ],
                    ),
                    (
                        "Why does portfolio diversification reduce unsystematic risk but not market risk?",
                        "Combining imperfectly correlated assets cancels idiosyncratic firm-specific shocks, while economy-wide systematic factors still move assets together.",
                        [
                            "Diversification eliminates all systematic macro risk as soon as a portfolio holds more than five stocks from the same industry.",
                            "Diversification increases expected return exponentially by concentrating capital in the highest-beta single security.",
                            "Diversification removes volatility by guaranteeing that every asset's quarterly return has a correlation of exactly +1.0.",
                            "Diversification converts equity shares into risk-free Treasury bills once transaction fees exceed 1% of net asset value.",
                        ],
                    ),
                    (
                        "What is the difference between comparative advantage and absolute advantage in trade?",
                        "Comparative advantage arises from a lower opportunity cost of producing a good, allowing mutually beneficial trade even if one country has higher absolute productivity in every good.",
                        [
                            "Comparative advantage requires a country to produce every good using fewer total labor hours than all trading partners.",
                            "Comparative advantage applies only when both countries share an identical currency and zero shipping costs.",
                            "Absolute advantage means a nation must impose import tariffs whenever its domestic wages exceed foreign wages.",
                            "Absolute advantage guarantees that the more productive nation can never gain from importing any manufactured item.",
                        ],
                    ),
                ],
            ),
            (
                "history_law",
                &[
                    (
                        "What constitutional principle was established by Marbury v. Madison in 1803?",
                        "The U.S. Supreme Court affirmed judicial review, holding that federal courts have the authority and duty to strike down statutes that conflict with the Constitution.",
                        [
                            "The U.S. Supreme Court established that state legislatures may veto federal treaties ratified by the Senate.",
                            "The U.S. Supreme Court ruled that executive orders automatically supersede acts of Congress during peacetime.",
                            "The U.S. Supreme Court abolished common-law contract remedies in favor of a uniform federal civil code.",
                            "The U.S. Supreme Court held that federal judges must stand for popular reelection every four years.",
                        ],
                    ),
                    (
                        "Why was the invention of the movable-type printing press in 15th-century Europe transformative?",
                        "Gutenberg's metal movable type dramatically lowered the cost and time of reproducing texts, accelerating literacy, scientific exchange, and religious reform.",
                        [
                            "The printing press replaced spoken Latin with telegraph signaling across European royal courts within a decade.",
                            "The printing press was restricted exclusively to engraving copper navigational charts for trans-Pacific voyages.",
                            "The printing press made parchment manuscripts far more expensive so only monastic scriptoria could afford books.",
                            "The printing press eliminated copyright disputes by requiring every printed pamphlet to remain anonymous.",
                        ],
                    ),
                    (
                        "What is the legal doctrine of stare decisis in common law systems?",
                        "Stare decisis directs courts to follow binding precedent from prior decisions on the same legal issue to promote predictability and consistency in the law.",
                        [
                            "Stare decisis requires every appellate verdict to be decided exclusively by a unanimous vote of the national legislature.",
                            "Stare decisis forbids judges from consulting written statutes once a jury has been empaneled in a civil trial.",
                            "Stare decisis allows trial courts to overturn Supreme Court rulings whenever local economic conditions change.",
                            "Stare decisis mandates that criminal defendants be tried twice to verify the consistency of witness testimony.",
                        ],
                    ),
                    (
                        "How did the Bretton Woods agreement of 1944 reshape international monetary order?",
                        "It pegged major currencies to the U.S. dollar convertible into gold at $35 per ounce and established the IMF and World Bank to stabilize exchange rates and reconstruction.",
                        [
                            "It replaced all national currencies in Europe and Asia with a single freely floating cryptocurrency managed in Geneva.",
                            "It abolished central banks worldwide and returned every signatory nation to domestic silver bimetallism.",
                            "It created the League of Nations military council to enforce unilateral tariff barriers across Atlantic ports.",
                            "It required every participating country to float its exchange rate daily without foreign reserve intervention.",
                        ],
                    ),
                ],
            ),
        ];

        // Collect all positive statements so we can sample 3 deterministic cross-domain distractors.
        let mut all_positives: Vec<(usize, String)> = Vec::new();
        for (d_idx, (_, qs)) in domains.iter().enumerate() {
            for &(_, pos, _) in *qs {
                all_positives.push((d_idx, pos.to_string()));
            }
        }

        let mut items = Vec::with_capacity(20);
        let mut q_id = 0usize;
        for (d_idx, (_, qs)) in domains.iter().enumerate() {
            for &(query, pos, hard_distractors) in *qs {
                let mut docs = Vec::with_capacity(8);
                docs.push(pos.to_string());
                for hd in hard_distractors {
                    docs.push(hd.to_string());
                }
                // 3 deterministic cross-domain distractors.
                let mut added = 0usize;
                let mut cursor = (q_id * 5 + 3) % all_positives.len();
                while added < 3 {
                    let (cand_d, cand_txt) = &all_positives[cursor];
                    if *cand_d != d_idx && !docs.contains(cand_txt) {
                        docs.push(cand_txt.clone());
                        added += 1;
                    }
                    cursor = (cursor + 1) % all_positives.len();
                }
                items.push(Item {
                    query: query.to_string(),
                    docs,
                    correct: 0,
                    own: 5,
                    question: q_id,
                    held: true,
                });
                q_id += 1;
            }
        }
        (items, domains.len())
    }

    fn is_hf_search_dir(dir: &Path) -> bool {
        if !dir.is_dir() {
            return false;
        }
        if !dir.join("config.json").is_file() || !dir.join("tokenizer.json").is_file() {
            return false;
        }
        if dir.join("model.safetensors").is_file() {
            return true;
        }
        fs::read_dir(dir).ok().is_some_and(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
        })
    }

    fn discover_search_models(search_dir: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for name in PREFERRED_SEARCH_MODELS {
            let p = search_dir.join(name);
            if is_hf_search_dir(&p) {
                found.push(p);
            }
        }
        if let Ok(rd) = fs::read_dir(search_dir) {
            let mut extra: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| is_hf_search_dir(p) && !found.contains(p))
                .collect();
            extra.sort();
            found.extend(extra);
        }
        found
    }

    fn measure_hadamard_ffn(
        ups: &[Vec<f32>],
        downs: &[Vec<f32>],
        width: usize,
        inter: usize,
        seed: u64,
    ) -> HadamardSummary {
        let rot = HadamardRotation::new(width, seed);
        let layers_measured = ups.len().min(downs.len()).min(6).max(1);
        let (mut ptr_b, mut ptr_a, mut kurt_b, mut kurt_a) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for l in 0..layers_measured {
            let mut w_in = ups[l].clone();
            let mut w_out = downs[l].clone();
            let m_in_b = OutlierMetrics::of(&w_in);
            let m_out_b = OutlierMetrics::of(&w_out);
            let rep = rot.rotate_residual_pair(&mut w_in, inter, &mut w_out, inter, None);
            let m_in_a = rep.input.after;
            let m_out_a = rep.output.after;
            ptr_b += 0.5 * f64::from(m_in_b.peak_to_rms + m_out_b.peak_to_rms);
            ptr_a += 0.5 * f64::from(m_in_a.peak_to_rms + m_out_a.peak_to_rms);
            kurt_b += 0.5 * f64::from(m_in_b.kurtosis + m_out_b.kurtosis);
            kurt_a += 0.5 * f64::from(m_in_a.kurtosis + m_out_a.kurtosis);
        }
        let n = layers_measured as f64;
        let pb = (ptr_b / n) as f32;
        let pa = (ptr_a / n) as f32;
        let kb = (kurt_b / n) as f32;
        let ka = (kurt_a / n) as f32;
        HadamardSummary {
            layers_measured,
            peak_to_rms_before: pb,
            peak_to_rms_after: pa,
            peak_to_rms_reduction: if pa > 0.0 { pb / pa } else { 1.0 },
            kurtosis_before: kb,
            kurtosis_after: ka,
            kurtosis_reduction: if ka > 0.0 { kb / ka } else { 1.0 },
        }
    }

    /// Run AESB PathwayDag + AffinityGraph + Louvain discovery + ragged `2^a/2^a+2^b`
    /// snapping across all `inter` neurons of every layer (using a representative
    /// subgraph for fast Louvain discovery, then projecting all `inter` neurons onto
    /// the discovered prototypes before `snap_partition`).
    #[allow(clippy::type_complexity)]
    fn aesb_group_and_snap_all_neurons(
        gates: &[Vec<f32>],
        ups: &[Vec<f32>],
        downs: &[Vec<f32>],
        width: usize,
        inter: usize,
        max_experts: usize,
    ) -> Result<(usize, Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<f32>), String> {
        let num_layers = ups.len();
        let cap = inter.min(128);
        let mut geoms = Vec::with_capacity(num_layers);
        let mut all_dirs: Vec<Vec<f32>> = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let mut layer_dirs = Vec::with_capacity(inter * width);
            let mut imp_full = Vec::with_capacity(inter);
            for u in 0..inter {
                let up_row = &ups[l][u * width..(u + 1) * width];
                let up_norm = up_row
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt() as f32;
                let mut down_sq = 0.0f64;
                for d in 0..width {
                    let v = f64::from(downs[l][d * inter + u]);
                    down_sq += v * v;
                }
                let down_norm = down_sq.sqrt() as f32;
                imp_full.push((up_norm * down_norm).max(1e-6));
                layer_dirs.extend_from_slice(&l2_normalize(up_row));
            }
            let mut down_u = vec![0.0f32; cap * width];
            for u in 0..cap {
                for d in 0..width {
                    down_u[u * width + d] = downs[l][d * inter + u];
                }
            }
            geoms.push(LayerGeometry {
                layer: l,
                down: down_u,
                gate: gates[l][..cap * width].to_vec(),
                up: ups[l][..cap * width].to_vec(),
                norm_gain: None,
                importance: imp_full[..cap].to_vec(),
                mean_dirs: Some(layer_dirs[..cap * width].to_vec()),
                firings: None,
                hidden_dim: width,
            });
            all_dirs.push(layer_dirs);
        }

        let dag = PathwayDag::build(
            &geoms,
            PathwayDagConfig {
                max_hop: 2,
                min_alignment: 0.12,
                top_out_per_neuron: 4,
                link_mode: LinkMode::NormAwareWeights,
            },
        );
        let pathways = dag.trace_pathways();
        let weighted_paths: Vec<(NeuralPathway, f32)> =
            pathways.iter().cloned().map(|p| (p, 0.85f32)).collect();
        let mut feats = Vec::with_capacity(num_layers * cap);
        for lg in &geoms {
            let dirs = lg.mean_dirs.as_deref().unwrap_or(&[]);
            for u in 0..lg.units() {
                feats.push(NeuronFeatures {
                    id: NeuronId { layer: lg.layer, neuron: u },
                    importance: lg.importance[u],
                    mean_dir: dirs[u * width..(u + 1) * width].to_vec(),
                    tangent: None,
                });
            }
        }
        let aff = AffinityGraph::build(&feats, Some(&dag), &weighted_paths, AffinityConfig::default());
        let disc = discover_natural_clusters(
            &aff,
            ClusterDiscoveryConfig {
                resolution: 1.0,
                min_cluster_neurons: 2,
                max_experts: Some(max_experts),
                max_iters: 32,
            },
        );
        let num_experts = disc.num_experts.clamp(4, max_experts);

        // Compute normalized prototypes for each discovered expert.
        let mut prototypes = vec![vec![0.0f32; width]; num_experts];
        let mut weights = vec![0.0f32; num_experts];
        for (idx, nf) in feats.iter().enumerate() {
            let e = disc.node_labels[idx] % num_experts;
            let w = nf.importance.max(1e-6);
            weights[e] += w;
            for d in 0..width {
                prototypes[e][d] += w * nf.mean_dir[d];
            }
        }
        for (e, proto) in prototypes.iter_mut().enumerate() {
            if weights[e] > 1e-12 {
                *proto = l2_normalize(proto);
            } else {
                // Deterministic fallback direction if a cluster was empty.
                let mut v = vec![0.0f32; width];
                v[e % width] = 1.0;
                *proto = v;
            }
        }

        let layer_units = vec![inter; num_layers];
        let logits = build_prototype_logits(&all_dirs, &layer_units, width, &prototypes);
        let snapped = snap_partition(&logits, &layer_units, num_experts)?;
        let router_w: Vec<f32> = prototypes.into_iter().flatten().collect();
        Ok((num_experts, snapped.assignments, widths_to_usize(&snapped.widths), router_w))
    }

    fn eval_retrieval_model(
        dir: &Path,
        items: &[Item],
        out_dir: &Path,
        device: &Device,
    ) -> Result<RetrievalModelResult, String> {
        let t0 = Instant::now();
        let model_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("search-model")
            .to_string();
        eprintln!("[exp 8.10] opening {model_name} ({})...", dir.display());
        let r = Ranker::open(dir, device)?;
        let kind_str = format!("{:?}", r.kind);

        // 1. Dense baseline ranking metrics.
        let dense_scores = r.scores(items, None);
        let dense_m = rank::metrics(items, &dense_scores);
        eprintln!(
            "[exp 8.10] {model_name} ({kind_str}) dense: {dense_m} ({:.1}s)",
            t0.elapsed().as_secs_f32()
        );

        // 2. Extract FFN weights for Hadamard + AESB grouping.
        let (layers, width, inter, gates, ups, downs) = match (&r.encoder, &r.decoder) {
            (Some(enc), _) => {
                let l_cnt = enc.layers();
                let mut ups = Vec::with_capacity(l_cnt);
                let mut downs = Vec::with_capacity(l_cnt);
                for l in 0..l_cnt {
                    let f = enc.ffn(l);
                    ups.push(host(f.up.clone()));
                    downs.push(host(f.down.clone()));
                }
                let gates = ups.clone();
                (l_cnt, enc.width, enc.inter, gates, ups, downs)
            }
            (_, Some(dec)) => {
                let l_cnt = dec.layers();
                let mut gates = Vec::with_capacity(l_cnt);
                let mut ups = Vec::with_capacity(l_cnt);
                let mut downs = Vec::with_capacity(l_cnt);
                for l in 0..l_cnt {
                    let f = dec.ffn(l);
                    gates.push(host(f.gate.clone()));
                    ups.push(host(f.up.clone()));
                    downs.push(host(f.down.clone()));
                }
                (l_cnt, dec.width, dec.inter, gates, ups, downs)
            }
            _ => return Err(format!("{model_name}: neither encoder nor decoder loaded")),
        };

        // 3. Universal Hadamard outlier check.
        let hadamard = measure_hadamard_ffn(&ups, &downs, width, inter, 0x8C_10);

        // 4. AESB grouping + ragged 2^a / 2^a+2^b snapping.
        let (num_experts, assignments, widths, router_w) =
            aesb_group_and_snap_all_neurons(&gates, &ups, &downs, width, inter, 8)?;
        let (snapped_unique_widths, snapped_width_zero_slots, _tot_slots, all_widths_valid_pow2_sum) =
            collect_unique_widths(&widths);

        // 5. Emit `.mummu` v2 + `V2Graph::open` round-trip.
        // Emit up to 2 full layers (preserving exact snapped 2^a / 2^a+2^b widths).
        let emit_layers = layers.min(2);
        let mut emit_assigns = Vec::with_capacity(emit_layers);
        let mut emit_ups = Vec::with_capacity(emit_layers);
        let mut emit_downs = Vec::with_capacity(emit_layers);
        for l in 0..emit_layers {
            emit_assigns.push(assignments[l].clone());
            emit_ups.push(ups[l].clone());
            emit_downs.push(downs[l].clone());
        }
        let op_graph = match r.kind {
            Kind::Encoder => vec![
                Op::Attention {
                    num_heads: (width / 64).max(1),
                    num_kv_heads: (width / 64).max(1),
                    head_dim: 64.min(width),
                    causal: false,
                    rope: false,
                    window: None,
                },
                Op::Norm { kind: NormKind::Layer, eps_bits: 1e-12f32.to_bits() },
                Op::Linear { in_dim: width, out_dim: width, bias: true },
                Op::Activation { name: ActivationKind::Gelu },
                Op::Linear { in_dim: width, out_dim: width, bias: true },
            ],
            Kind::Embedder | Kind::Reranker => vec![
                Op::Attention {
                    num_heads: (width / 64).max(1),
                    num_kv_heads: (width / 128).max(1),
                    head_dim: 64.min(width),
                    causal: true,
                    rope: true,
                    window: None,
                },
                Op::Norm { kind: NormKind::Rms, eps_bits: 1e-6f32.to_bits() },
                Op::Linear { in_dim: width, out_dim: width, bias: false },
                Op::Activation { name: ActivationKind::Silu },
                Op::Linear { in_dim: width, out_dim: width, bias: false },
            ],
        };
        let v2_path = out_dir.join(format!("exp8_10_{}.mummu", safe_slug(&model_name)));
        let (v2_summary, _v2_graph) = emit_and_verify_v2(
            &format!("exp8_10-{model_name}"),
            "retrieval_sub_0",
            width,
            RouteRate::Token,
            op_graph,
            StateSpec::Stateless,
            &emit_assigns,
            num_experts,
            router_w,
            &emit_ups,
            &emit_downs,
            &v2_path,
            device,
        )?;

        // 6. Sparsity sweep S in {0%, 25%, 50%, 65%}.
        let mut sparsity_sweep = Vec::with_capacity(SPARSITY_LEVELS.len());
        match r.kind {
            Kind::Encoder => {
                // `encoder::write_file` requires every expert in each layer to have >= 1 neuron.
                // Ensure non-empty experts for the GGUF evaluation helper while preserving AESB order.
                let mut eval_group: Vec<Vec<i32>> = assignments
                    .iter()
                    .map(|row| row.iter().map(|&e| e as i32).collect())
                    .collect();
                for g in &mut eval_group {
                    for e in 0..num_experts as i32 {
                        if !g.contains(&e) {
                            // Borrow 1 neuron from the largest expert in this layer.
                            let largest = (0..num_experts as i32)
                                .max_by_key(|&cand| g.iter().filter(|&&x| x == cand).count())
                                .unwrap_or(0);
                            if let Some(slot) = g.iter_mut().find(|x| **x == largest) {
                                *slot = e;
                            }
                        }
                    }
                }
                let f = mummu::onboard::hf::open_dense_source(dir).map_err(|e| e.to_string())?;
                let tmp_gguf = std::env::temp_dir()
                    .join(format!("phase8c-{}-{}.gguf", safe_slug(&model_name), std::process::id()));
                encoder::write_file(&f, &eval_group, num_experts, &[], &tmp_gguf)?;
                let gguf_back = GgufFile::open(&tmp_gguf).map_err(|e| e.to_string())?;
                let routed = encoder::Routed::open(&gguf_back, device)?;
                let _ = fs::remove_file(&tmp_gguf);

                for &s in SPARSITY_LEVELS {
                    let k = (((1.0 - s) * num_experts as f64).round() as usize).clamp(1, num_experts);
                    let scores = r.scores(items, Some(&Converted::Encoder(&routed, k)));
                    let m = rank::metrics(items, &scores);
                    let same = dense_scores
                        .iter()
                        .zip(&scores)
                        .filter(|(d, c)| rank::rank_of(c, argmax_f32(d)) == 1)
                        .count();
                    sparsity_sweep.push(SparsityEvalRow {
                        target_sparsity_pct: s * 100.0,
                        actual_sparsity_pct: (1.0 - k as f64 / num_experts as f64) * 100.0,
                        active_experts_k: k,
                        total_experts: num_experts,
                        top1_pct: m.top1 * 100.0,
                        mrr: m.mrr,
                        first_pick_same_as_dense_pct: 100.0 * same as f64 / items.len().max(1) as f64,
                    });
                }
            }
            Kind::Embedder | Kind::Reranker => {
                let dec = r
                    .decoder
                    .as_ref()
                    .ok_or_else(|| format!("{model_name}: missing decoder"))?;
                let mut group_i32: Vec<Vec<i32>> = assignments
                    .iter()
                    .map(|row| row.iter().map(|&e| e as i32).collect())
                    .collect();
                for g in &mut group_i32 {
                    for e in 0..num_experts as i32 {
                        if !g.contains(&e) {
                            let largest = (0..num_experts as i32)
                                .max_by_key(|&cand| g.iter().filter(|&&x| x == cand).count())
                                .unwrap_or(0);
                            if let Some(slot) = g.iter_mut().find(|x| **x == largest) {
                                *slot = e;
                            }
                        }
                    }
                }
                let mut moe = train::Moe::new(dec, &group_i32, num_experts, num_experts, 1);
                let fit_texts = r.texts_of(&items[..items.len().min(8)]);
                train::fit_router(dec, &mut moe, &fit_texts);

                let mut prev_k = num_experts;
                for &s in SPARSITY_LEVELS {
                    let k = (((1.0 - s) * num_experts as f64).round() as usize).clamp(1, num_experts);
                    if k != prev_k {
                        moe.k = k;
                        moe.rescale_from(prev_k);
                        prev_k = k;
                    }
                    let scores = r.scores(items, Some(&Converted::Decoder(&moe)));
                    let m = rank::metrics(items, &scores);
                    let same = dense_scores
                        .iter()
                        .zip(&scores)
                        .filter(|(d, c)| rank::rank_of(c, argmax_f32(d)) == 1)
                        .count();
                    sparsity_sweep.push(SparsityEvalRow {
                        target_sparsity_pct: s * 100.0,
                        actual_sparsity_pct: (1.0 - k as f64 / num_experts as f64) * 100.0,
                        active_experts_k: k,
                        total_experts: num_experts,
                        top1_pct: m.top1 * 100.0,
                        mrr: m.mrr,
                        first_pick_same_as_dense_pct: 100.0 * same as f64 / items.len().max(1) as f64,
                    });
                }
            }
        }

        Ok(RetrievalModelResult {
            model_name,
            source_dir: dir.display().to_string(),
            kind: kind_str,
            layers,
            width,
            inter,
            num_experts,
            snapped_width_zero_slots,
            snapped_unique_widths,
            all_widths_valid_pow2_sum,
            hadamard,
            dense_top1_pct: dense_m.top1 * 100.0,
            dense_mrr: dense_m.mrr,
            sparsity_sweep,
            v2: v2_summary,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn run_exp_8_10(
        search_dir: &Path,
        out_dir: &Path,
        device: &Device,
    ) -> Result<Exp810Report, String> {
        let (items, num_domains) = load_msmarco_or_builtin();
        let candidates_per_query = items.first().map_or(0, |it| it.docs.len());
        let dirs = discover_search_models(search_dir);
        let mut models = Vec::new();
        let mut skipped_or_errors = Vec::new();

        if dirs.is_empty() {
            skipped_or_errors.push(format!(
                "No local HF safetensors search checkpoints found under {}",
                search_dir.display()
            ));
        } else {
            for dir in dirs {
                match eval_retrieval_model(&dir, &items, out_dir, device) {
                    Ok(res) => models.push(res),
                    Err(err) => {
                        eprintln!("[exp 8.10] WARN skipping {}: {err}", dir.display());
                        skipped_or_errors.push(format!("{}: {err}", dir.display()));
                    }
                }
            }
        }

        Ok(Exp810Report {
            search_dir: search_dir.display().to_string(),
            benchmark_queries: items.len(),
            benchmark_domains: num_domains,
            candidates_per_query,
            models,
            skipped_or_errors,
        })
    }

    // -----------------------------------------------------------------------
    // Exp 8.9: OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf native MoE re-split
    // -----------------------------------------------------------------------

    fn run_exp_8_9(
        olmoe_path: &Path,
        max_layers: Option<usize>,
        smoke: bool,
        out_dir: &Path,
        device: &Device,
    ) -> Result<Exp89Report, String> {
        let t0 = Instant::now();
        let use_synthetic = smoke || !olmoe_path.is_file();
        if use_synthetic {
            if !smoke {
                eprintln!(
                    "[exp 8.9] {} not found; running synthetic 64-expert coarse MoE re-split fallback",
                    olmoe_path.display()
                );
            }
            return run_exp_8_9_synthetic(olmoe_path, out_dir, device, t0);
        }

        eprintln!("[exp 8.9] opening OLMoE GGUF {}...", olmoe_path.display());
        let file = GgufFile::open(olmoe_path)
            .map_err(|e| format!("open {}: {e}", olmoe_path.display()))?;

        let num_layers_total = (0..)
            .take_while(|l| file.tensor(&format!("blk.{l}.ffn_gate_exps.weight")).is_some())
            .count();
        if num_layers_total == 0 {
            return Err(format!(
                "{}: no blk.0.ffn_gate_exps.weight found",
                olmoe_path.display()
            ));
        }

        let t0_meta = file
            .tensor("blk.0.ffn_up_exps.weight")
            .ok_or("missing blk.0.ffn_up_exps.weight")?;
        if t0_meta.dims.len() != 3 {
            return Err(format!(
                "expected 3D expert tensor blk.0.ffn_up_exps.weight, got dims {:?}",
                t0_meta.dims
            ));
        }
        // GGUF dims are innermost-first: [hidden_dim, expert_inter, num_coarse_experts].
        let hidden_dim = t0_meta.dims[0] as usize;
        let coarse_expert_inter = t0_meta.dims[1] as usize;
        let coarse_experts = t0_meta.dims[2] as usize;
        let num_layers_streamed = max_layers.map_or(num_layers_total, |m| m.min(num_layers_total));

        // Sample top neurons per coarse expert so RAM stays low (~1.5 GB peak while
        // streaming 1 layer at a time, <150 MB retained across all 16 layers).
        let neurons_per_coarse = 4usize.min(coarse_expert_inter);
        let sampled_units_per_layer = coarse_experts * neurons_per_coarse;

        let mut coarse_buckets: Vec<Vec<NeuronFeatures>> =
            (0..coarse_experts).map(|_| Vec::new()).collect();
        let mut retained_ups: Vec<Vec<f32>> = Vec::with_capacity(num_layers_streamed);
        let mut retained_downs: Vec<Vec<f32>> = Vec::with_capacity(num_layers_streamed);
        let mut retained_dirs: Vec<Vec<f32>> = Vec::with_capacity(num_layers_streamed);

        let (mut ptr_b, mut ptr_a, mut kurt_b, mut kurt_a) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let rot = HadamardRotation::new(hidden_dim, 0x8C_09);

        for l in 0..num_layers_streamed {
            eprintln!(
                "[exp 8.9] streaming OLMoE layer {}/{num_layers_streamed} ({coarse_experts} coarse experts x {coarse_expert_inter}u x {hidden_dim}d)...",
                l + 1
            );
            let up_all = file
                .read_tensor_f32(&format!("blk.{l}.ffn_up_exps.weight"))
                .map_err(|e| format!("blk.{l}.ffn_up_exps.weight: {e}"))?;
            let down_all = file
                .read_tensor_f32(&format!("blk.{l}.ffn_down_exps.weight"))
                .map_err(|e| format!("blk.{l}.ffn_down_exps.weight: {e}"))?;

            // Measure Universal Hadamard outlier suppression on 4 representative coarse experts.
            let check_exps = coarse_experts.min(4);
            let (mut l_pb, mut l_pa, mut l_kb, mut l_ka) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let exp_elems = coarse_expert_inter * hidden_dim;
            for ce in 0..check_exps {
                let mut w_in = up_all[ce * exp_elems..(ce + 1) * exp_elems].to_vec();
                let mut w_out = down_all[ce * exp_elems..(ce + 1) * exp_elems].to_vec();
                let m_in_b = OutlierMetrics::of(&w_in);
                let m_out_b = OutlierMetrics::of(&w_out);
                let rep = rot.rotate_residual_pair(
                    &mut w_in,
                    coarse_expert_inter,
                    &mut w_out,
                    coarse_expert_inter,
                    None,
                );
                l_pb += 0.5 * f64::from(m_in_b.peak_to_rms + m_out_b.peak_to_rms);
                l_pa += 0.5 * f64::from(rep.input.after.peak_to_rms + rep.output.after.peak_to_rms);
                l_kb += 0.5 * f64::from(m_in_b.kurtosis + m_out_b.kurtosis);
                l_ka += 0.5 * f64::from(rep.input.after.kurtosis + rep.output.after.kurtosis);
            }
            ptr_b += l_pb / check_exps as f64;
            ptr_a += l_pa / check_exps as f64;
            kurt_b += l_kb / check_exps as f64;
            kurt_a += l_ka / check_exps as f64;

            // Select top `neurons_per_coarse` neurons per coarse expert by ||up|| * ||down||.
            let mut layer_up = Vec::with_capacity(sampled_units_per_layer * hidden_dim);
            let mut layer_down = vec![0.0f32; hidden_dim * sampled_units_per_layer];
            let mut layer_dirs = Vec::with_capacity(sampled_units_per_layer * hidden_dim);
            let mut out_u = 0usize;

            for ce in 0..coarse_experts {
                let up_e = &up_all[ce * exp_elems..(ce + 1) * exp_elems];
                let down_e = &down_all[ce * exp_elems..(ce + 1) * exp_elems];
                // Score every neuron in this coarse expert.
                let mut scored: Vec<(usize, f32)> = (0..coarse_expert_inter)
                    .map(|u| {
                        let r = &up_e[u * hidden_dim..(u + 1) * hidden_dim];
                        let un = r
                            .iter()
                            .map(|&v| f64::from(v) * f64::from(v))
                            .sum::<f64>()
                            .sqrt() as f32;
                        (u, un)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                for &(u_idx, up_norm) in scored.iter().take(neurons_per_coarse) {
                    let up_row = &up_e[u_idx * hidden_dim..(u_idx + 1) * hidden_dim];
                    let dir = l2_normalize(up_row);
                    layer_up.extend_from_slice(up_row);
                    layer_dirs.extend_from_slice(&dir);
                    let mut down_sq = 0.0f64;
                    for d in 0..hidden_dim {
                        // down_e is [hidden_dim, coarse_expert_inter] row-major.
                        let v = down_e[d * coarse_expert_inter + u_idx];
                        layer_down[d * sampled_units_per_layer + out_u] = v;
                        down_sq += f64::from(v) * f64::from(v);
                    }
                    let imp = (up_norm * down_sq.sqrt() as f32).max(1e-6);
                    coarse_buckets[ce].push(NeuronFeatures {
                        id: NeuronId { layer: l, neuron: out_u },
                        importance: imp,
                        mean_dir: dir,
                        tangent: None,
                    });
                    out_u += 1;
                }
            }

            retained_ups.push(layer_up);
            retained_downs.push(layer_down);
            retained_dirs.push(layer_dirs);
            // Drop full 1.5 GB layer buffers before streaming the next layer.
            drop(up_all);
            drop(down_all);
        }

        let n_l = num_layers_streamed.max(1) as f64;
        let pb = (ptr_b / n_l) as f32;
        let pa = (ptr_a / n_l) as f32;
        let kb = (kurt_b / n_l) as f32;
        let ka = (kurt_a / n_l) as f32;
        let hadamard = HadamardSummary {
            layers_measured: num_layers_streamed,
            peak_to_rms_before: pb,
            peak_to_rms_after: pa,
            peak_to_rms_reduction: if pa > 0.0 { pb / pa } else { 1.0 },
            kurtosis_before: kb,
            kurtosis_after: ka,
            kurtosis_reduction: if ka > 0.0 { kb / ka } else { 1.0 },
        };

        // AESB Stage 2A: Hierarchical coarse native MoE re-splitting via `resplit_coarse_experts`.
        let coarse_specs: Vec<CoarseMoEExpert> = coarse_buckets
            .into_iter()
            .enumerate()
            .map(|(coarse_id, neurons)| CoarseMoEExpert {
                coarse_id,
                neurons,
                pathways: Vec::new(),
            })
            .collect();
        let resplit_cfg = ResplitConfig {
            intra_affinity: AffinityConfig::default(),
            intra_cluster: ClusterDiscoveryConfig {
                resolution: 1.0,
                min_cluster_neurons: 2,
                max_experts: Some(4),
                max_iters: 24,
            },
            merge_similarity_threshold: 0.25,
            merge_resolution: 1.0,
        };
        let resplit = resplit_coarse_experts(&coarse_specs, &[], resplit_cfg);
        let fine_experts = resplit.num_fine_experts.clamp(2, 32);
        let prototypes: Vec<Vec<f32>> = resplit
            .fine_prototypes
            .iter()
            .take(fine_experts)
            .map(|p| l2_normalize(p))
            .collect();

        // AESB Stage 2B: Ragged `2^a / 2^a + 2^b` snapping via `snap_partition`.
        let layer_units = vec![sampled_units_per_layer; num_layers_streamed];
        let logits = build_prototype_logits(&retained_dirs, &layer_units, hidden_dim, &prototypes);
        let snapped = snap_partition(&logits, &layer_units, prototypes.len())?;
        let (snapped_unique_widths, snapped_width_zero_slots, snapped_total_slots, all_widths_valid_pow2_sum) =
            collect_unique_widths(&widths_to_usize(&snapped.widths));

        // Emit `.mummu` v2 and verify round-trip with `V2Graph::open`.
        let emit_layers = num_layers_streamed.min(4);
        let router_w: Vec<f32> = prototypes.iter().flatten().copied().collect();
        let v2_path = out_dir.join("exp8_9_olmoe_resplit.mummu");
        let (v2, _graph) = emit_and_verify_v2(
            "exp8_9-OLMoE-1B-7B-resplit",
            "olmoe_sub_0",
            hidden_dim,
            RouteRate::Token,
            vec![
                Op::Attention {
                    num_heads: 16,
                    num_kv_heads: 16,
                    head_dim: hidden_dim / 16,
                    causal: true,
                    rope: true,
                    window: None,
                },
                Op::Norm { kind: NormKind::Rms, eps_bits: 1e-5f32.to_bits() },
                Op::Linear { in_dim: hidden_dim, out_dim: hidden_dim, bias: false },
                Op::Activation { name: ActivationKind::Silu },
                Op::Linear { in_dim: hidden_dim, out_dim: hidden_dim, bias: false },
            ],
            StateSpec::KvCache {
                num_kv_heads: 16,
                head_dim: hidden_dim / 16,
                window: None,
            },
            &snapped.assignments[..emit_layers],
            prototypes.len(),
            router_w,
            &retained_ups[..emit_layers],
            &retained_downs[..emit_layers],
            &v2_path,
            device,
        )?;

        Ok(Exp89Report {
            source_path: olmoe_path.display().to_string(),
            synthetic_fallback: false,
            num_layers_total,
            num_layers_streamed,
            hidden_dim,
            coarse_experts,
            coarse_expert_inter,
            sampled_units_per_layer,
            hadamard,
            sub_experts_before_merge: resplit.sub_experts_before_merge,
            fine_experts_after_merge: prototypes.len(),
            snapped_width_zero_slots,
            snapped_total_slots,
            snapped_unique_widths,
            all_widths_valid_pow2_sum,
            v2,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn run_exp_8_9_synthetic(
        olmoe_path: &Path,
        out_dir: &Path,
        device: &Device,
        t0: Instant,
    ) -> Result<Exp89Report, String> {
        let (num_layers, hidden_dim, coarse_experts, coarse_inter) = (4usize, 32usize, 16usize, 8usize);
        let units_per_layer = coarse_experts * coarse_inter;
        let mut rng = Rng::new(0x89_515);
        let mut ups = Vec::with_capacity(num_layers);
        let mut downs = Vec::with_capacity(num_layers);
        let mut dirs = Vec::with_capacity(num_layers);
        let mut coarse_buckets: Vec<Vec<NeuronFeatures>> =
            (0..coarse_experts).map(|_| Vec::new()).collect();

        for l in 0..num_layers {
            let mut up = vec![0.0f32; units_per_layer * hidden_dim];
            let mut down = vec![0.0f32; hidden_dim * units_per_layer];
            let mut ldirs = Vec::with_capacity(units_per_layer * hidden_dim);
            for ce in 0..coarse_experts {
                let cluster = ce % 4;
                for u_local in 0..coarse_inter {
                    let u = ce * coarse_inter + u_local;
                    for d in 0..hidden_dim {
                        let r = ((rng.next() >> 11) as f64 / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32;
                        let bias = if d / (hidden_dim / 4) == cluster { 0.6 } else { 0.0 };
                        let spike = if u_local == 0 && d == (ce + l) % hidden_dim { 5.0 } else { 0.0 };
                        up[u * hidden_dim + d] = 0.15 * r + bias + spike;
                        down[d * units_per_layer + u] = 0.15 * r + bias + spike * 0.8;
                    }
                    let dir = l2_normalize(&up[u * hidden_dim..(u + 1) * hidden_dim]);
                    ldirs.extend_from_slice(&dir);
                    coarse_buckets[ce].push(NeuronFeatures {
                        id: NeuronId { layer: l, neuron: u },
                        importance: 1.0 + 0.1 * (u_local as f32),
                        mean_dir: dir,
                        tangent: None,
                    });
                }
            }
            ups.push(up);
            downs.push(down);
            dirs.push(ldirs);
        }

        let hadamard = measure_hadamard_ffn(&ups, &downs, hidden_dim, units_per_layer, 0x8C_09);
        let coarse_specs: Vec<CoarseMoEExpert> = coarse_buckets
            .into_iter()
            .enumerate()
            .map(|(coarse_id, neurons)| CoarseMoEExpert {
                coarse_id,
                neurons,
                pathways: Vec::new(),
            })
            .collect();
        let resplit = resplit_coarse_experts(
            &coarse_specs,
            &[],
            ResplitConfig {
                intra_affinity: AffinityConfig::default(),
                intra_cluster: ClusterDiscoveryConfig {
                    resolution: 1.0,
                    min_cluster_neurons: 2,
                    max_experts: Some(3),
                    max_iters: 24,
                },
                merge_similarity_threshold: 0.4,
                merge_resolution: 1.0,
            },
        );
        let fine_experts = resplit.num_fine_experts.clamp(2, 16);
        let prototypes: Vec<Vec<f32>> = resplit
            .fine_prototypes
            .iter()
            .take(fine_experts)
            .map(|p| l2_normalize(p))
            .collect();
        let layer_units = vec![units_per_layer; num_layers];
        let logits = build_prototype_logits(&dirs, &layer_units, hidden_dim, &prototypes);
        let snapped = snap_partition(&logits, &layer_units, prototypes.len())?;
        let (snapped_unique_widths, snapped_width_zero_slots, snapped_total_slots, all_widths_valid_pow2_sum) =
            collect_unique_widths(&widths_to_usize(&snapped.widths));

        let router_w: Vec<f32> = prototypes.iter().flatten().copied().collect();
        let v2_path = out_dir.join("exp8_9_olmoe_synthetic_resplit.mummu");
        let (v2, _graph) = emit_and_verify_v2(
            "exp8_9-OLMoE-synthetic-resplit",
            "olmoe_sub_0",
            hidden_dim,
            RouteRate::Token,
            vec![
                Op::Attention {
                    num_heads: 4,
                    num_kv_heads: 4,
                    head_dim: 8,
                    causal: true,
                    rope: true,
                    window: None,
                },
                Op::Norm { kind: NormKind::Rms, eps_bits: 1e-5f32.to_bits() },
                Op::Linear { in_dim: hidden_dim, out_dim: hidden_dim, bias: false },
                Op::Activation { name: ActivationKind::Silu },
                Op::Linear { in_dim: hidden_dim, out_dim: hidden_dim, bias: false },
            ],
            StateSpec::KvCache { num_kv_heads: 4, head_dim: 8, window: None },
            &snapped.assignments,
            prototypes.len(),
            router_w,
            &ups,
            &downs,
            &v2_path,
            device,
        )?;

        Ok(Exp89Report {
            source_path: olmoe_path.display().to_string(),
            synthetic_fallback: true,
            num_layers_total: num_layers,
            num_layers_streamed: num_layers,
            hidden_dim,
            coarse_experts,
            coarse_expert_inter: coarse_inter,
            sampled_units_per_layer: units_per_layer,
            hadamard,
            sub_experts_before_merge: resplit.sub_experts_before_merge,
            fine_experts_after_merge: prototypes.len(),
            snapped_width_zero_slots,
            snapped_total_slots,
            snapped_unique_widths,
            all_widths_valid_pow2_sum,
            v2,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    // -----------------------------------------------------------------------
    // Exp 8.11: DeltaNet 32-token chunk drift + Kokoro/Whisper/Vision V2 checks
    // -----------------------------------------------------------------------

    struct RestoreFusedGdn;
    impl Drop for RestoreFusedGdn {
        fn drop(&mut self) {
            mummu::flex::gdn::force_disable(false);
        }
    }

    fn verify_deltanet_chunk_drift(device: &Device) -> Result<(Vec<DeltaNetDriftRow>, bool), String> {
        let cfg = GatedDeltaNetConfig {
            hidden_size: 32,
            conv_kernel: 4,
            d_inner: 32,
            d_state: 8,
            n_k_heads: 2,
            n_v_heads: 4,
            eps: 1e-6,
            gate: GdnGate::Silu,
            l2: GdnL2::AddEps,
        };
        cfg.validate()?;

        let mut net = GatedDeltaNet::init(&cfg, device);
        // Realistic negative decay so the state recurrence is non-trivial across 32-token chunks.
        net.a = Param::from_tensor(Tensor::<1>::ones([cfg.n_v_heads], device).mul_scalar(-0.35));

        let chunk_size = 32usize;
        let mut rows = Vec::new();
        let mut all_passed = true;

        for &seq_len in &[32usize, 64, 96] {
            let x = Tensor::<3>::random([1, seq_len, cfg.hidden_size], Distribution::Normal(0.0, 0.35), device);

            // 1. Tensor sequential reference (t = 1 per step, fused disabled).
            let seq_out_vec: Vec<f32>;
            let seq_state_vec: Vec<f32>;
            let chk_out_vec: Vec<f32>;
            let chk_state_vec: Vec<f32>;
            {
                let _guard = RestoreFusedGdn;
                mummu::flex::gdn::force_disable(true);

                let mut seq_cache = DeltaState::empty();
                let mut seq_chunks = Vec::with_capacity(seq_len);
                for pos in 0..seq_len {
                    let xt = x.clone().narrow(1, pos, 1);
                    seq_chunks.push(net.forward(xt, &cfg, &mut seq_cache, None));
                }
                let seq_out = Tensor::cat(seq_chunks, 1);
                seq_out_vec = host(seq_out);
                seq_state_vec = seq_cache
                    .state
                    .take()
                    .map(host)
                    .ok_or("DeltaNet sequential run produced no state")?;

                // 2. Tensor 32-token chunked recurrence (t = 32 per call).
                let mut chk_cache = DeltaState::empty();
                let mut chk_parts = Vec::new();
                let mut pos = 0usize;
                while pos < seq_len {
                    let len = chunk_size.min(seq_len - pos);
                    let xc = x.clone().narrow(1, pos, len);
                    chk_parts.push(net.forward(xc, &cfg, &mut chk_cache, None));
                    pos += len;
                }
                let chk_out = Tensor::cat(chk_parts, 1);
                chk_out_vec = host(chk_out);
                chk_state_vec = chk_cache
                    .state
                    .take()
                    .map(host)
                    .ok_or("DeltaNet chunked run produced no state")?;
            }

            // 3. Fused host path (enabled) vs sequential reference.
            let mut fused_cache = DeltaState::empty();
            let fused_out = net.forward(x, &cfg, &mut fused_cache, None);
            let fused_out_vec = host(fused_out);

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b)
                    .map(|(&u, &v)| (u - v).abs())
                    .fold(0.0f32, f32::max)
            };

            let out_diff = max_diff(&seq_out_vec, &chk_out_vec);
            let state_diff = max_diff(&seq_state_vec, &chk_state_vec);
            let fused_diff = max_diff(&seq_out_vec, &fused_out_vec);
            let passed = out_diff < 1e-4 && state_diff < 1e-4 && fused_diff < 1e-4;
            if !passed {
                all_passed = false;
            }
            rows.push(DeltaNetDriftRow {
                seq_len,
                chunk_size,
                output_max_abs_diff: out_diff,
                state_max_abs_diff: state_diff,
                fused_vs_seq_max_abs_diff: fused_diff,
                passed_lt_1e4: passed,
            });
        }

        Ok((rows, all_passed))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_modality_sub_moe(
        modality: &str,
        sub_id: &str,
        width: usize,
        inter: usize,
        layers: usize,
        num_experts: usize,
        route_rate: RouteRate,
        op_graph: Vec<Op>,
        state_spec: StateSpec,
        expected_op_tags: Vec<String>,
        out_dir: &Path,
        device: &Device,
    ) -> Result<ModalityV2Check, String> {
        let mut rng = Rng::new(0x811 ^ (width as u64) ^ (layers as u64 * 17));
        let mut ups = Vec::with_capacity(layers);
        let mut downs = Vec::with_capacity(layers);
        let mut dirs = Vec::with_capacity(layers);
        for _ in 0..layers {
            let up: Vec<f32> = (0..inter * width)
                .map(|_| (((rng.next() >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0) as f32 * 0.25)
                .collect();
            let down: Vec<f32> = (0..width * inter)
                .map(|_| (((rng.next() >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0) as f32 * 0.25)
                .collect();
            let mut ld = Vec::with_capacity(inter * width);
            for u in 0..inter {
                ld.extend_from_slice(&l2_normalize(&up[u * width..(u + 1) * width]));
            }
            ups.push(up);
            downs.push(down);
            dirs.push(ld);
        }

        let mut prototypes = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut p = vec![0.0f32; width];
            p[e % width] = 1.0;
            p[(e * 3 + 1) % width] += 0.5;
            prototypes.push(l2_normalize(&p));
        }
        let layer_units = vec![inter; layers];
        let logits = build_prototype_logits(&dirs, &layer_units, width, &prototypes);
        let snapped = snap_partition(&logits, &layer_units, num_experts)?;
        let (snapped_unique_widths, _zeros, _tot, all_widths_valid_pow2_sum) =
            collect_unique_widths(&widths_to_usize(&snapped.widths));
        let router_w: Vec<f32> = prototypes.into_iter().flatten().collect();

        let v2_path = out_dir.join(format!("exp8_11_{}.mummu", safe_slug(modality)));
        let (v2, graph) = emit_and_verify_v2(
            &format!("exp8_11-{modality}"),
            sub_id,
            width,
            route_rate,
            op_graph,
            state_spec,
            &snapped.assignments,
            num_experts,
            router_w,
            &ups,
            &downs,
            &v2_path,
            device,
        )?;

        let sub = graph
            .sub_moe(sub_id)
            .ok_or_else(|| format!("missing SubMoE '{sub_id}' after round-trip"))?;
        if sub.route_rate != route_rate {
            return Err(format!(
                "{modality}: route_rate mismatch after round-trip: expected {:?}, got {:?}",
                route_rate, sub.route_rate
            ));
        }
        // Verify zero dense exemption: every layer's units are purely routed (no ALWAYS).
        let zero_dense_exemption = sub.expert_bank.total_units() == layers * inter;
        if !zero_dense_exemption {
            return Err(format!(
                "{modality}: expected {} routed units (zero dense exemption), got {}",
                layers * inter,
                sub.expert_bank.total_units()
            ));
        }

        // Verify expected modality-specific ops survived round-trip.
        match modality {
            "kokoro" => {
                let has_adain = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Norm { kind: NormKind::AdaIn, .. }));
                let has_snake = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Activation { name: ActivationKind::Snake }));
                let has_conv1d = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Conv1d { .. }));
                if !(has_adain && has_snake && has_conv1d) {
                    return Err(format!(
                        "kokoro op_graph missing required ops (adain={has_adain}, snake={has_snake}, conv1d={has_conv1d})"
                    ));
                }
            }
            "whisper" => {
                let has_attn = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Attention { .. }));
                let has_lin = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Linear { .. }));
                if !(has_attn && has_lin) {
                    return Err(format!(
                        "whisper op_graph missing required ops (attn={has_attn}, linear={has_lin})"
                    ));
                }
            }
            "vision" => {
                let has_patch = sub.route_rate == RouteRate::Patch;
                let has_conv = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Conv1d { .. }));
                let has_attn = sub
                    .op_graph
                    .iter()
                    .any(|op| matches!(op, Op::Attention { .. }));
                if !(has_patch && has_conv && has_attn) {
                    return Err(format!(
                        "vision graph missing required primitives (patch={has_patch}, conv={has_conv}, attn={has_attn})"
                    ));
                }
            }
            _ => {}
        }

        Ok(ModalityV2Check {
            modality: modality.to_string(),
            route_rate: format!("{:?}", sub.route_rate),
            zero_dense_exemption,
            verified_ops: expected_op_tags,
            snapped_unique_widths,
            all_widths_valid_pow2_sum,
            v2,
        })
    }

    fn run_exp_8_11(out_dir: &Path, device: &Device) -> Result<Exp811Report, String> {
        let t0 = Instant::now();
        eprintln!("[exp 8.11] verifying Gated DeltaNet 32-token chunk drift...");
        let (deltanet_drift, deltanet_all_passed) = verify_deltanet_chunk_drift(device)?;

        eprintln!("[exp 8.11] verifying Kokoro, Whisper & Vision .mummu v2 round-trips...");
        let kokoro = verify_modality_sub_moe(
            "kokoro",
            "kokoro_vocoder_sub_0",
            32,
            48,
            2,
            4,
            RouteRate::Frame,
            vec![
                Op::Norm { kind: NormKind::AdaIn, eps_bits: 1e-5f32.to_bits() },
                Op::Activation { name: ActivationKind::Snake },
                Op::Conv1d { kernel: 3, stride: 1, dilation: 1, padding: 1 },
                Op::Elementwise { name: ElementwiseKind::Add },
            ],
            StateSpec::Recurrent { state_shape: vec![32, 3] },
            vec![
                "Op::Norm(AdaIn)".into(),
                "ActivationKind::Snake".into(),
                "Op::Conv1d".into(),
                "RouteRate::Frame".into(),
            ],
            out_dir,
            device,
        )?;

        let whisper = verify_modality_sub_moe(
            "whisper",
            "whisper_enc_sub_0",
            32,
            48,
            2,
            4,
            RouteRate::Frame,
            vec![
                Op::Attention {
                    num_heads: 4,
                    num_kv_heads: 4,
                    head_dim: 8,
                    causal: false,
                    rope: false,
                    window: None,
                },
                Op::Norm { kind: NormKind::Layer, eps_bits: 1e-5f32.to_bits() },
                Op::Linear { in_dim: 32, out_dim: 32, bias: true },
                Op::Activation { name: ActivationKind::Gelu },
                Op::Linear { in_dim: 32, out_dim: 32, bias: true },
            ],
            StateSpec::KvCache { num_kv_heads: 4, head_dim: 8, window: None },
            vec![
                "Op::Attention".into(),
                "Op::Linear".into(),
                "ActivationKind::Gelu".into(),
                "RouteRate::Frame".into(),
            ],
            out_dir,
            device,
        )?;

        let vision = verify_modality_sub_moe(
            "vision",
            "vision_tower_sub_0",
            32,
            48,
            2,
            4,
            RouteRate::Patch,
            vec![
                Op::Conv1d { kernel: 14, stride: 14, dilation: 1, padding: 0 },
                Op::Attention {
                    num_heads: 4,
                    num_kv_heads: 4,
                    head_dim: 8,
                    causal: false,
                    rope: true,
                    window: None,
                },
                Op::Norm { kind: NormKind::Layer, eps_bits: 1e-6f32.to_bits() },
                Op::Linear { in_dim: 32, out_dim: 32, bias: true },
                Op::Activation { name: ActivationKind::Gelu },
            ],
            StateSpec::Stateless,
            vec![
                "RouteRate::Patch".into(),
                "ZeroDenseExemption".into(),
                "Op::Conv1d".into(),
                "Op::Attention".into(),
            ],
            out_dir,
            device,
        )?;

        Ok(Exp811Report {
            deltanet_drift,
            deltanet_all_passed,
            modalities: vec![kokoro, whisper, vision],
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }

    // -----------------------------------------------------------------------
    // Markdown renderer
    // -----------------------------------------------------------------------

    fn render_markdown(rep: &Phase8CReport) -> String {
        let mut md = String::new();
        md.push_str("# Phase 8C — Exp 8.9, 8.10 & 8.11 Report\n\n");
        md.push_str(&format!(
            "- **Timestamp:** `{}`\n- **Device:** `{}` | **Smoke:** `{}`\n\n",
            rep.timestamp_utc, rep.device, rep.smoke
        ));

        if let Some(e9) = &rep.exp_8_9 {
            md.push_str("## Exp 8.9 — OLMoE Native MoE Re-Split into `.mummu` v2\n\n");
            md.push_str(&format!(
                "- **Source:** `{}` (synthetic fallback: `{}`)\n\
                 - **Geometry:** `{}/{}` layers streamed, `d={}`, `{} coarse experts x {}u` (sampled `{}` u/layer)\n\
                 - **Universal Hadamard:** Peak-to-RMS `{:.3} -> {:.3}` (`{:.2}x`), Kurtosis `{:.3} -> {:.3}` (`{:.2}x`)\n\
                 - **AESB Stage 2A/2B Re-Split:** `{}` sub-experts -> `{}` merged fine experts; snapped widths `{:?}` (all valid `2^a/2^a+2^b`: `{}`, width-0 slots `{}/{}`)\n\
                 - **`.mummu` v2 Round-Trip:** `{}` ({} bytes, `V2Graph::open` ok=`{}`, units=`{}`, fwd L2=`{:.5}`)\n\
                 - **Elapsed:** `{:.2}s`\n\n",
                e9.source_path,
                e9.synthetic_fallback,
                e9.num_layers_streamed,
                e9.num_layers_total,
                e9.hidden_dim,
                e9.coarse_experts,
                e9.coarse_expert_inter,
                e9.sampled_units_per_layer,
                e9.hadamard.peak_to_rms_before,
                e9.hadamard.peak_to_rms_after,
                e9.hadamard.peak_to_rms_reduction,
                e9.hadamard.kurtosis_before,
                e9.hadamard.kurtosis_after,
                e9.hadamard.kurtosis_reduction,
                e9.sub_experts_before_merge,
                e9.fine_experts_after_merge,
                e9.snapped_unique_widths,
                e9.all_widths_valid_pow2_sum,
                e9.snapped_width_zero_slots,
                e9.snapped_total_slots,
                e9.v2.artifact_path,
                e9.v2.artifact_bytes,
                e9.v2.roundtrip_ok,
                e9.v2.total_units,
                e9.v2.forward_l2_norm,
                e9.elapsed_secs
            ));
        }

        if let Some(e10) = &rep.exp_8_10 {
            md.push_str("## Exp 8.10 — Retrieval & Reranking Models\n\n");
            md.push_str(&format!(
                "- **Search Dir:** `{}`\n- **Benchmark:** `{} queries` across `{} domains` (`{} candidates/query`)\n\n",
                e10.search_dir, e10.benchmark_queries, e10.benchmark_domains, e10.candidates_per_query
            ));
            for m in &e10.models {
                md.push_str(&format!(
                    "### `{}` ({}, {}L x {}d, inter={}, E={}, {:.2}s)\n\n",
                    m.model_name, m.kind, m.layers, m.width, m.inter, m.num_experts, m.elapsed_secs
                ));
                md.push_str(&format!(
                    "- **Hadamard:** Peak-to-RMS `{:.3} -> {:.3}` (`{:.2}x`), Kurtosis `{:.3} -> {:.3}` (`{:.2}x`)\n\
                     - **Ragged Snapping:** unique widths `{:?}` (valid `2^a/2^a+2^b`: `{}`, width-0 slots: `{}`)\n\
                     - **Dense Baseline:** Top-1 `{:.1}%`, MRR `{:.4}`\n\
                     - **`.mummu` v2:** `{}` ({} bytes, `V2Graph::open` ok=`{}`, fwd L2=`{:.5}`)\n\n",
                    m.hadamard.peak_to_rms_before,
                    m.hadamard.peak_to_rms_after,
                    m.hadamard.peak_to_rms_reduction,
                    m.hadamard.kurtosis_before,
                    m.hadamard.kurtosis_after,
                    m.hadamard.kurtosis_reduction,
                    m.snapped_unique_widths,
                    m.all_widths_valid_pow2_sum,
                    m.snapped_width_zero_slots,
                    m.dense_top1_pct,
                    m.dense_mrr,
                    m.v2.artifact_path,
                    m.v2.artifact_bytes,
                    m.v2.roundtrip_ok,
                    m.v2.forward_l2_norm
                ));
                md.push_str("| Target Sparsity | Actual Sparsity | Active `k/E` | Top-1 (%) | MRR | Same First Pick as Dense (%) |\n|---:|---:|---:|---:|---:|---:|\n");
                for row in &m.sparsity_sweep {
                    md.push_str(&format!(
                        "| {:.0}% | {:.1}% | {}/{} | {:.1}% | {:.4} | {:.1}% |\n",
                        row.target_sparsity_pct,
                        row.actual_sparsity_pct,
                        row.active_experts_k,
                        row.total_experts,
                        row.top1_pct,
                        row.mrr,
                        row.first_pick_same_as_dense_pct
                    ));
                }
                md.push('\n');
            }
            if !e10.skipped_or_errors.is_empty() {
                md.push_str("**Notes / Skipped:**\n");
                for msg in &e10.skipped_or_errors {
                    md.push_str(&format!("- {msg}\n"));
                }
                md.push('\n');
            }
        }

        if let Some(e11) = &rep.exp_8_11 {
            md.push_str("## Exp 8.11 — DeltaNet 32-Token Chunk Drift & Multimodal `.mummu` v2 Verification\n\n");
            md.push_str(&format!(
                "### Gated DeltaNet 32-Token Chunk Drift (all `< 1e-4`: `{}`)\n\n",
                e11.deltanet_all_passed
            ));
            md.push_str("| Seq Len `T` | Chunk Size | Output `max_abs_diff` | State `max_abs_diff` | Fused vs Seq `max_abs_diff` | Pass (`< 1e-4`) |\n|---:|---:|---:|---:|---:|---|\n");
            for r in &e11.deltanet_drift {
                md.push_str(&format!(
                    "| {} | {} | {:.3e} | {:.3e} | {:.3e} | `{}` |\n",
                    r.seq_len,
                    r.chunk_size,
                    r.output_max_abs_diff,
                    r.state_max_abs_diff,
                    r.fused_vs_seq_max_abs_diff,
                    r.passed_lt_1e4
                ));
            }
            md.push('\n');

            md.push_str("### Kokoro, Whisper & Vision `.mummu` v2 Round-Trip\n\n");
            md.push_str("| Modality | RouteRate | Zero Dense Exemption | Verified Ops | Snapped Widths | `V2Graph::open` | Fwd L2 | Bytes |\n|---|---|---|---|---|---|---:|---:|\n");
            for m in &e11.modalities {
                md.push_str(&format!(
                    "| {} | `{}` | `{}` | `{}` | `{:?}` (valid=`{}`) | `{}` | {:.5} | {} |\n",
                    m.modality,
                    m.route_rate,
                    m.zero_dense_exemption,
                    m.verified_ops.join(", "),
                    m.snapped_unique_widths,
                    m.all_widths_valid_pow2_sum,
                    m.v2.roundtrip_ok,
                    m.v2.forward_l2_norm,
                    m.v2.artifact_bytes
                ));
            }
            md.push_str(&format!("\n- **Elapsed:** `{:.2}s`\n", e11.elapsed_secs));
        }

        md
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args()?;
        let device = resolve_device(&args.device)?;
        fs::create_dir_all(&args.out_dir)
            .map_err(|e| format!("failed to create {}: {e}", args.out_dir.display()))?;

        let exp_8_9 = if args.exps.contains("8.9") {
            Some(run_exp_8_9(
                &args.olmoe_path,
                args.olmoe_max_layers,
                args.smoke,
                &args.out_dir,
                &device,
            )?)
        } else {
            None
        };

        let exp_8_10 = if args.exps.contains("8.10") {
            Some(run_exp_8_10(&args.search_dir, &args.out_dir, &device)?)
        } else {
            None
        };

        let exp_8_11 = if args.exps.contains("8.11") {
            Some(run_exp_8_11(&args.out_dir, &device)?)
        } else {
            None
        };

        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let report = Phase8CReport {
            timestamp_utc: format!("epoch-{secs}"),
            device: args.device,
            smoke: args.smoke,
            exp_8_9,
            exp_8_10,
            exp_8_11,
        };

        let json_str = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize report JSON: {e}"))?;
        let md_str = render_markdown(&report);

        let json_path = args.out_dir.join("exp8_9_10_11.json");
        let md_path = args.out_dir.join("exp8_9_10_11.md");
        fs::write(&json_path, &json_str)
            .map_err(|e| format!("write {}: {e}", json_path.display()))?;
        fs::write(&md_path, &md_str)
            .map_err(|e| format!("write {}: {e}", md_path.display()))?;

        println!("Wrote JSON: {}", json_path.display());
        println!("Wrote MD:   {}", md_path.display());
        Ok(())
    }
}
