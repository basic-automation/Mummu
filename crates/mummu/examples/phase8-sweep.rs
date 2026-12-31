//! Phase 8B overnight AESB empirical sweep harness.
//!
//! Runs all seven Phase 8B experiments (Exp 8.1 through Exp 8.7) across
//! discovered local checkpoints (or fast synthetic `--smoke` mode) and writes
//! structured JSON + Markdown summary reports to `bench/phase8-results/`.
//!
//! Usage:
//!   cargo run --release -p mummu --features convert --example phase8-sweep -- --smoke
//!   cargo run --release -p mummu --features convert --example phase8-sweep -- --exp all --device cuda
//!   cargo run --release -p mummu --features convert --example phase8-sweep -- --exp 8.1,8.2 --model /path/to/model.gguf --out bench/phase8-results

#[cfg(not(feature = "convert"))]
fn main() {
    eprintln!(
        "phase8-sweep requires the `convert` feature.\n\
         Run with: cargo run --release -p mummu --features convert --example phase8-sweep -- --smoke"
    );
}

#[cfg(feature = "convert")]
fn main() {
    if let Err(err) = harness::run() {
        eprintln!("phase8-sweep error: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "convert")]
mod harness {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use burn::tensor::{Device, Int, Tensor, TensorData, activation};
    use mummu::convert::{
        adjust::{
            AdjustMode, AdjustTarget, ExpertMap, MultiLevelConfig, MultiLevelSurrogate,
            Schedule as AdjustSchedule,
        },
        corpus::{CalibrationCorpus, CorpusSource, Domain, Passage, StreamConfig},
        hadamard::{HadamardRotation, OutlierMetrics},
        judge::Asker,
        learn::{
            AffinityConfig, AffinityGraph, ClusterDiscoveryConfig, NeuronFeatures,
            RefinementBlockStates, RefinementLayerData, RouterCoupledConfig,
            discover_natural_clusters, refine_grouping, snap_partition,
        },
        simplify::{
            EndpointMode, PathwaySamples, SimplifyConfig, TangentRefit, build_expert_hierarchy,
        },
        splines::{
            CurveFamily as EngineCurveFamily, LayerGeometry, LinkMode, NeuralPathway, NeuronId,
            PathwayDag, PathwayDagConfig, PathwaySubspace, effective_output_rank,
            turning_angle_histogram,
        },
        teacher::{Act, Ffn, Teacher, Watch},
        trace::{
            ActivationSign, Body, ConvergenceConfig, StreamingTraceConfig, TaskObjective,
            normalize_rows, trace_streaming,
        },
        train::{
            RouteBlockConfig, RouteBlockLayer, discover_expert_route_blocks, importance_capture,
        },
        util::{Rng, host, ints, tensor},
        write::{
            AdjustDeltaInput, AdjustLevelInput, DownPrecisionPolicy, LayerEmitWeights,
            LookupEmitSpec, ModelScaleQuirks, NormEmitSpec, SourceRowTensor, SubMoEEmitSpec,
            V2EmitSpec, emit_mummu_v2, encode_precision_bytes,
        },
    };
    use mummu::gguf::GgufFile;
    use mummu::onboard::source::decode_bytes_to_f32;
    use mummu::onboard::v2::V2Graph;
    use mummu_format::{
        ActivationKind, CouplingHint, CurveFamily as FormatCurveFamily, CurveMissEntry,
        CurveSection, Op, Precision, RouteRate, StateSpec, TokenizerBlock,
    };
    use serde::Serialize;

    const DEFAULT_CHECKPOINTS: &[&str] = &[
        "/home/physics515/Projects/mummu-weights/gemma/gemma-3-1b-it-Q4_K_M.gguf",
        "/home/physics515/Projects/mummu-models/lowdown/lfm2.5-350m-q4km",
        "/home/physics515/Projects/mummu-weights/Qwen3.5-2B-BF16.gguf",
    ];

    #[derive(Debug, Clone)]
    struct CliArgs {
        exps: BTreeSet<String>,
        device: String,
        models: Vec<PathBuf>,
        out_dir: PathBuf,
        smoke: bool,
    }

    fn parse_args() -> Result<CliArgs, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut exp_spec = String::from("all");
        let mut device = String::from("cpu");
        let mut models: Vec<PathBuf> = Vec::new();
        let mut out_dir = PathBuf::from("bench/phase8-results");
        let mut smoke = false;

        let mut i = 0;
        while i < raw.len() {
            match raw[i].as_str() {
                "--exp" => {
                    i += 1;
                    let v = raw.get(i).ok_or("--exp requires a value")?;
                    exp_spec = v.clone();
                }
                "--device" => {
                    i += 1;
                    let v = raw.get(i).ok_or("--device requires cpu|cuda")?;
                    device = v.clone();
                }
                "--model" => {
                    i += 1;
                    let v = raw.get(i).ok_or("--model requires a path")?;
                    models.push(PathBuf::from(v));
                }
                "--out" => {
                    i += 1;
                    let v = raw.get(i).ok_or("--out requires a directory")?;
                    out_dir = PathBuf::from(v);
                }
                "--smoke" => {
                    smoke = true;
                }
                "--help" | "-h" => {
                    println!(
                        "Phase 8B AESB empirical sweep harness\n\
                         Options:\n  \
                           --exp all|8.1|8.2|...|8.7   Experiments to run (comma-separated or `all`, default: all)\n  \
                           --device cpu|cuda           Execution device (default: cpu)\n  \
                           --model <path>              Checkpoint path (repeatable; auto-discovers local checkpoints if omitted)\n  \
                           --out <dir>                 Output directory (default: bench/phase8-results)\n  \
                           --smoke                     Fast synthetic end-to-end validation (<5s)"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        let mut exps = BTreeSet::new();
        if exp_spec.eq_ignore_ascii_case("all") {
            for e in ["8.1", "8.2", "8.3", "8.4", "8.5", "8.6", "8.7"] {
                exps.insert(e.to_string());
            }
        } else {
            for part in exp_spec.split(',') {
                let p = part.trim();
                if matches!(p, "8.1" | "8.2" | "8.3" | "8.4" | "8.5" | "8.6" | "8.7") {
                    exps.insert(p.to_string());
                } else {
                    return Err(format!("invalid experiment id '{p}' (expected all or 8.1..8.7)"));
                }
            }
        }

        Ok(CliArgs { exps, device, models, out_dir, smoke })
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

    fn resolve_checkpoint_file(path: &Path) -> Option<PathBuf> {
        if path.is_file() {
            return Some(path.to_path_buf());
        }
        if path.is_dir() {
            if let Ok(rd) = fs::read_dir(path) {
                let mut ggufs: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|s| s.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    })
                    .collect();
                ggufs.sort();
                return ggufs.into_iter().next();
            }
        }
        None
    }

    fn discover_checkpoints(explicit: &[PathBuf]) -> Vec<PathBuf> {
        if !explicit.is_empty() {
            return explicit
                .iter()
                .filter_map(|p| resolve_checkpoint_file(p))
                .collect();
        }
        DEFAULT_CHECKPOINTS
            .iter()
            .filter_map(|s| resolve_checkpoint_file(Path::new(s)))
            .collect()
    }

    // -----------------------------------------------------------------------
    // Synthetic ToyBody for fast `--smoke` validation (implements `trace::Body`)
    // -----------------------------------------------------------------------

    struct ToyBody {
        embed: Tensor<2>,
        ffns: Vec<Ffn>,
        head: Tensor<2>,
        act: Act,
        width: usize,
        inter: usize,
        device: Device,
    }

    impl ToyBody {
        fn new(vocab: usize, width: usize, inter: usize, layers: usize, device: &Device) -> Self {
            let mut rng = Rng::new(0x8B_2026);
            let mut rvec = |n: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        let u = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
                        ((u * 2.0 - 1.0) as f32) * scale
                    })
                    .collect()
            };
            let embed = Tensor::from_data(TensorData::new(rvec(vocab * width, 0.5), [vocab, width]), device);
            let head = Tensor::from_data(TensorData::new(rvec(vocab * width, 0.4), [vocab, width]), device);
            // Structured clustered weights so Louvain, skip hops, and curve families see real geometry.
            let mut ffns = Vec::with_capacity(layers);
            for l in 0..layers {
                let mut gate_v = rvec(inter * width, 0.12);
                let mut up_v = rvec(inter * width, 0.12);
                let mut down_v = rvec(width * inter, 0.12);
                let n_clusters = 4usize;
                for u in 0..inter {
                    let c = u % n_clusters;
                    let base_d = (c * (width / n_clusters)) % width;
                    // Align gate/up/down along cluster subspaces across layers (with occasional skip hops).
                    for k in 0..(width / n_clusters).max(1) {
                        let d_idx = (base_d + k) % width;
                        let phase = ((l as f32) * 0.25 + (k as f32) * 0.5).cos();
                        gate_v[u * width + d_idx] += 0.55 * phase;
                        up_v[u * width + d_idx] += 0.50;
                        down_v[d_idx * inter + u] += 0.55 * (1.0 + 0.15 * (l as f32));
                    }
                    // Inject outlier spikes on a few channels so Exp 8.2 Hadamard suppression is visible.
                    if u % 7 == 0 {
                        let spike_d = (u * 3 + l) % width;
                        up_v[u * width + spike_d] += 6.0;
                        down_v[spike_d * inter + u] += 5.0;
                    }
                }
                ffns.push(Ffn {
                    gate: Tensor::from_data(TensorData::new(gate_v, [inter, width]), device),
                    up: Tensor::from_data(TensorData::new(up_v, [inter, width]), device),
                    down: Tensor::from_data(TensorData::new(down_v, [width, inter]), device),
                });
            }
            Self { embed, ffns, head, act: Act::Silu, width, inter, device: device.clone() }
        }

        fn on_autodiff(&self) -> Self {
            let a = |t: &Tensor<2>| Tensor::from_inner(t.clone());
            Self {
                embed: a(&self.embed),
                ffns: self
                    .ffns
                    .iter()
                    .map(|f| Ffn { gate: a(&f.gate), up: a(&f.up), down: a(&f.down) })
                    .collect(),
                head: a(&self.head),
                act: self.act,
                width: self.width,
                inter: self.inter,
                device: self.device.clone().autodiff(),
            }
        }
    }

    impl Body for ToyBody {
        fn layers(&self) -> usize {
            self.ffns.len()
        }
        fn inter(&self) -> usize {
            self.inter
        }
        fn ffn(&self, l: usize) -> Ffn {
            self.ffns[l].clone()
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3> {
            let [_, t] = ids.dims();
            let flat = ids.clone().reshape([t]);
            let mut x = self.embed.clone().select(0, flat).unsqueeze::<3>();
            for l in 0..self.ffns.len() {
                let ffn = &self.ffns[l];
                let g = self.act.apply(x.clone().matmul(ffn.gate.clone().transpose().unsqueeze()));
                let u = x.clone().matmul(ffn.up.clone().transpose().unsqueeze());
                let fire = g * u;
                watch.fired(l, &x, &fire);
                let fire = watch.nudge(l, fire);
                x = x + fire.matmul(ffn.down.clone().transpose().unsqueeze());
                watch.after(l, &x);
            }
            x
        }
        fn head(&self, x: Tensor<3>) -> Tensor<3> {
            activation::log_softmax(x.matmul(self.head.clone().transpose().unsqueeze()), 2)
        }
        fn activation_sign(&self, _l: usize) -> ActivationSign {
            ActivationSign::Gated
        }
    }

    // -----------------------------------------------------------------------
    // Unified extraction context (works identically on ToyBody and Teacher)
    // -----------------------------------------------------------------------

    struct ModelContext {
        name: String,
        is_smoke: bool,
        layers: usize,
        width: usize,
        inter: usize,
        /// Per-layer flattened weights: `gate [inter, width]`, `up [inter, width]`, `down [width, inter]`
        gates: Vec<Vec<f32>>,
        ups: Vec<Vec<f32>>,
        downs: Vec<Vec<f32>>,
        /// Per-layer sampled fit/held entry states `[tokens, width]`
        fit_xs: Vec<Vec<f32>>,
        held_xs: Vec<Vec<f32>>,
        /// Per-layer sampled fit/held firings `[tokens, inter]`
        fit_fires: Vec<Vec<f32>>,
        held_fires: Vec<Vec<f32>>,
        /// Per-layer accumulated importance `S_{l,i}` `[inter]` and mean dirs `[inter, width]`
        importance: Vec<Vec<f32>>,
        mean_dirs: Vec<Vec<f32>>,
        concentrations: Vec<Vec<f32>>,
        fit_tokens: usize,
        held_tokens: usize,
        /// Initial residual states for Stage 3C surrogate `[tokens, width]`
        fit_x0: Vec<f32>,
        held_x0: Vec<f32>,
        /// LM head `[vocab_sub, width]` for Stage 3C surrogate
        head_sub: Vec<f32>,
        vocab_sub: usize,
    }

    struct CaptureWatch {
        at: Vec<i64>,
        xs: Vec<Vec<f32>>,
        fires: Vec<Vec<f32>>,
    }

    impl CaptureWatch {
        fn new(layers: usize, at: Vec<i64>) -> Self {
            Self { at, xs: vec![Vec::new(); layers], fires: vec![Vec::new(); layers] }
        }
    }

    impl Watch for CaptureWatch {
        fn fired(&mut self, l: usize, x: &Tensor<3>, fire: &Tensor<3>) {
            let idx = ints(self.at.clone(), [self.at.len()], &fire.device());
            self.xs[l] = host(x.clone().squeeze_dim::<2>(0).select(0, idx.clone()).no_grad());
            self.fires[l] = host(fire.clone().squeeze_dim::<2>(0).select(0, idx).no_grad());
        }
    }

    fn collect_split_states<M: Body>(
        model: &M,
        passages: &[Vec<i32>],
        tokens_per_passage: usize,
        seed: u64,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>, usize) {
        let layers = model.layers();
        let mut rng = Rng::new(seed);
        let mut xs_all = vec![Vec::<f32>::new(); layers];
        let mut fires_all = vec![Vec::<f32>::new(); layers];
        let mut x0_all = Vec::<f32>::new();
        let mut total_tokens = 0usize;

        for p in passages {
            if p.len() < 2 {
                continue;
            }
            let avail = p.len() - 1;
            let take = tokens_per_passage.min(avail).max(1);
            let at: Vec<i64> = rng.order(avail).into_iter().take(take).map(|i| (i + 1) as i64).collect();
            let ids = ints(p.iter().map(|&v| i64::from(v)).collect(), [1, p.len()], model.device());
            let mut w = CaptureWatch::new(layers, at);
            let _ = model.body(&ids, &mut w);
            x0_all.extend_from_slice(&w.xs[0]);
            for l in 0..layers {
                xs_all[l].extend_from_slice(&w.xs[l]);
                fires_all[l].extend_from_slice(&w.fires[l]);
            }
            total_tokens += take;
            mummu::backend::return_memory(model.device());
        }
        (xs_all, fires_all, x0_all, total_tokens)
    }

    fn simple_byte_tokenize(passage: &Passage, vocab: usize, max_len: usize) -> Vec<i32> {
        let mut ids = Vec::with_capacity(max_len.min(passage.text.len() + 1));
        ids.push(1); // BOS
        for &b in passage.text.as_bytes().iter().take(max_len.saturating_sub(1)) {
            ids.push(((b as usize) % (vocab - 2) + 2) as i32);
        }
        if ids.len() < 4 {
            ids.extend_from_slice(&[2, 3, 4]);
        }
        ids
    }

    // -----------------------------------------------------------------------
    // Report JSON schemas
    // -----------------------------------------------------------------------

    #[derive(Debug, Serialize)]
    struct SweepReport {
        timestamp_utc: String,
        device: String,
        smoke: bool,
        corpus_source: String,
        corpus_passages: usize,
        corpus_domains: [usize; 5],
        models: Vec<ModelReport>,
    }

    #[derive(Debug, Serialize)]
    struct ModelReport {
        model_name: String,
        layers: usize,
        width: usize,
        inter: usize,
        elapsed_secs: f64,
        exp_8_1: Option<Exp81Result>,
        exp_8_2: Option<Exp82Result>,
        exp_8_3: Option<Exp83Result>,
        exp_8_4: Option<Exp84Result>,
        exp_8_5: Option<Exp85Result>,
        exp_8_6: Option<Exp86Result>,
        exp_8_7: Option<Exp87Result>,
    }

    #[derive(Debug, Serialize)]
    struct Exp81Batch {
        batch: usize,
        passages: usize,
        tokens: usize,
        active_neurons: usize,
        median_angular_drift: f32,
        flip_rate: f32,
        consecutive_below: usize,
        should_stop: bool,
    }

    #[derive(Debug, Serialize)]
    struct Exp81Result {
        converged: bool,
        batches_processed: usize,
        passages_processed: usize,
        tokens_processed: usize,
        validation_passages_reserved: usize,
        curve: Vec<Exp81Batch>,
    }

    #[derive(Debug, Serialize)]
    struct Exp82Result {
        layers_measured: usize,
        peak_to_rms_before: f32,
        peak_to_rms_after: f32,
        peak_to_rms_reduction: f32,
        kurtosis_before: f32,
        kurtosis_after: f32,
        kurtosis_reduction: f32,
        mean_cone_kappa_before: f32,
        mean_cone_kappa_after: f32,
        q4_rmse_before: f32,
        q4_rmse_after: f32,
        q2_rmse_before: f32,
        q2_rmse_after: f32,
    }

    #[derive(Debug, Serialize)]
    struct Exp83Result {
        num_experts: usize,
        top_k: usize,
        active_neuron_budget_frac: f32,
        purely_routed_initial_outside: f32,
        purely_routed_best_outside: f32,
        forced_always_frac: f32,
        forced_always_outside: f32,
        delta_pure_minus_always: f32,
    }

    #[derive(Debug, Serialize)]
    struct Exp84Row {
        link_mode: String,
        max_hop: usize,
        dag_edges: usize,
        pathways_traced: usize,
        skip_hop_pathways: usize,
        natural_experts: usize,
        modularity_q: f64,
        width_zero_slots: usize,
        total_slots: usize,
    }

    #[derive(Debug, Serialize)]
    struct Exp84Result {
        sweep: Vec<Exp84Row>,
        turning_angle_bins_deg: Vec<String>,
        turning_angle_histogram: Vec<usize>,
        per_layer_effective_rank_995: Vec<usize>,
        mean_effective_rank_995: f64,
    }

    #[derive(Debug, Serialize)]
    struct Exp85Row {
        family: String,
        subspace_mode: String,
        mean_rank_d: f64,
        mean_captured_energy: f64,
        median_x_miss: f64,
        worst_x_miss: f64,
    }

    #[derive(Debug, Serialize)]
    struct Exp85Result {
        pathways_evaluated: usize,
        rows: Vec<Exp85Row>,
    }

    #[derive(Debug, Serialize)]
    struct Exp86Row {
        label: String,
        epsilon_block: f64,
        num_blocks: usize,
        boundaries: Vec<usize>,
        mean_held_capture_gap: f64,
        mean_held_capture: f64,
    }

    #[derive(Debug, Serialize)]
    struct Exp86Result {
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        rows: Vec<Exp86Row>,
    }

    #[derive(Debug, Serialize)]
    struct Exp87Result {
        thresholds: Vec<f32>,
        shared_initial_kl: f32,
        shared_best_kl: f32,
        shared_initial_residual: f32,
        shared_best_residual: f32,
        shared_delta_bytes: usize,
        per_level_initial_kl: f32,
        per_level_best_kl: f32,
        per_level_initial_residual: f32,
        per_level_best_residual: f32,
        per_level_delta_bytes: usize,
        dense_rival_bytes: usize,
        v2_artifact_path: String,
        v2_artifact_bytes: u64,
        v2_roundtrip_ok: bool,
        v2_sub_moes: usize,
        v2_total_units: usize,
        v2_forward_l2_norm: f32,
    }

    // -----------------------------------------------------------------------
    // Experiment implementations
    // -----------------------------------------------------------------------

    fn rel_rmse(a: &[f32], b: &[f32]) -> f32 {
        let mut err2 = 0.0f64;
        let mut norm2 = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = f64::from(x) - f64::from(y);
            err2 += d * d;
            norm2 += f64::from(x) * f64::from(x);
        }
        if norm2 <= 1e-24 { 0.0 } else { (err2 / norm2).sqrt() as f32 }
    }

    fn run_exp_8_2(ctx: &ModelContext) -> Result<Exp82Result, String> {
        let rot = HadamardRotation::new(ctx.width, 0x82_5EED);
        let measure_layers = ctx.layers.min(4);
        let mut ptr_b = 0.0f64;
        let mut ptr_a = 0.0f64;
        let mut kurt_b = 0.0f64;
        let mut kurt_a = 0.0f64;
        let mut q4_b = 0.0f64;
        let mut q4_a = 0.0f64;
        let mut q2_b = 0.0f64;
        let mut q2_a = 0.0f64;
        let mut kappa_b = 0.0f64;
        let mut kappa_a = 0.0f64;

        for l in 0..measure_layers {
            let mut w_in = ctx.ups[l].clone();
            let mut w_out = ctx.downs[l].clone();
            let m_in_b = OutlierMetrics::of(&w_in);
            let m_out_b = OutlierMetrics::of(&w_out);

            // Quantization RMSE before rotation (on up + down).
            let q4_in_b = encode_precision_bytes(&w_in, Precision::Q4)?;
            let r4_in_b = decode_bytes_to_f32(&q4_in_b, Precision::Q4, w_in.len())?;
            let q2_in_b = encode_precision_bytes(&w_in, Precision::Q2)?;
            let r2_in_b = decode_bytes_to_f32(&q2_in_b, Precision::Q2, w_in.len())?;
            q4_b += f64::from(rel_rmse(&w_in, &r4_in_b));
            q2_b += f64::from(rel_rmse(&w_in, &r2_in_b));

            let rep = rot.rotate_residual_pair(&mut w_in, ctx.inter, &mut w_out, ctx.inter, None);
            let m_in_a = rep.input.after;
            let m_out_a = rep.output.after;

            let q4_in_a = encode_precision_bytes(&w_in, Precision::Q4)?;
            let r4_in_a = decode_bytes_to_f32(&q4_in_a, Precision::Q4, w_in.len())?;
            let q2_in_a = encode_precision_bytes(&w_in, Precision::Q2)?;
            let r2_in_a = decode_bytes_to_f32(&q2_in_a, Precision::Q2, w_in.len())?;
            q4_a += f64::from(rel_rmse(&w_in, &r4_in_a));
            q2_a += f64::from(rel_rmse(&w_in, &r2_in_a));

            ptr_b += 0.5 * f64::from(m_in_b.peak_to_rms + m_out_b.peak_to_rms);
            ptr_a += 0.5 * f64::from(m_in_a.peak_to_rms + m_out_a.peak_to_rms);
            kurt_b += 0.5 * f64::from(m_in_b.kurtosis + m_out_b.kurtosis);
            kurt_a += 0.5 * f64::from(m_in_a.kurtosis + m_out_a.kurtosis);

            // Cone concentration kappa: orthogonal rotation preserves inner products,
            // verify empirical kappa invariance on rotated entry states x' = Q^T x.
            let kb: f64 = ctx.concentrations[l].iter().map(|&v| f64::from(v)).sum::<f64>()
                / ctx.concentrations[l].len().max(1) as f64;
            let mut rot_x = ctx.fit_xs[l].clone();
            for row in rot_x.chunks_exact_mut(ctx.width) {
                rot.apply_transpose_vec(row);
            }
            let rot_x_hat = normalize_rows(&rot_x, ctx.width);
            let mut ka_sum = 0.0f64;
            for u in 0..ctx.inter {
                let mut mu = vec![0.0f64; ctx.width];
                let mut s_tot = 0.0f64;
                for t in 0..ctx.fit_tokens {
                    let w = f64::from(ctx.fit_fires[l][t * ctx.inter + u].abs());
                    s_tot += w;
                    let xr = &rot_x_hat[t * ctx.width..(t + 1) * ctx.width];
                    for d in 0..ctx.width {
                        mu[d] += w * f64::from(xr[d]);
                    }
                }
                let norm = mu.iter().map(|v| v * v).sum::<f64>().sqrt();
                if s_tot > 1e-12 {
                    ka_sum += (norm / s_tot).clamp(0.0, 1.0);
                }
            }
            let ka = ka_sum / ctx.inter.max(1) as f64;
            kappa_b += kb;
            kappa_a += ka;
        }

        let n = measure_layers.max(1) as f64;
        let ptr_before = (ptr_b / n) as f32;
        let ptr_after = (ptr_a / n) as f32;
        let kurt_before = (kurt_b / n) as f32;
        let kurt_after = (kurt_a / n) as f32;

        Ok(Exp82Result {
            layers_measured: measure_layers,
            peak_to_rms_before: ptr_before,
            peak_to_rms_after: ptr_after,
            peak_to_rms_reduction: if ptr_after > 0.0 { ptr_before / ptr_after } else { 1.0 },
            kurtosis_before: kurt_before,
            kurtosis_after: kurt_after,
            kurtosis_reduction: if kurt_after > 0.0 { kurt_before / kurt_after } else { 1.0 },
            mean_cone_kappa_before: (kappa_b / n) as f32,
            mean_cone_kappa_after: (kappa_a / n) as f32,
            q4_rmse_before: (q4_b / n) as f32,
            q4_rmse_after: (q4_a / n) as f32,
            q2_rmse_before: (q2_b / n) as f32,
            q2_rmse_after: (q2_a / n) as f32,
        })
    }

    fn build_layer_geometries(ctx: &ModelContext, cap_units: usize) -> Vec<LayerGeometry> {
        let u_cap = ctx.inter.min(cap_units);
        let mut out = Vec::with_capacity(ctx.layers);
        for l in 0..ctx.layers {
            let mut down_u = vec![0.0f32; u_cap * ctx.width];
            for u in 0..u_cap {
                for d in 0..ctx.width {
                    down_u[u * ctx.width + d] = ctx.downs[l][d * ctx.inter + u];
                }
            }
            let gate_u = ctx.gates[l][..u_cap * ctx.width].to_vec();
            let up_u = ctx.ups[l][..u_cap * ctx.width].to_vec();
            let imp_u = ctx.importance[l][..u_cap].to_vec();
            let dirs_u = ctx.mean_dirs[l][..u_cap * ctx.width].to_vec();
            // Firings `[u_cap, fit_tokens]` row-major for FiringCorrelation mode.
            let mut fire_ut = vec![0.0f32; u_cap * ctx.fit_tokens];
            for t in 0..ctx.fit_tokens {
                for u in 0..u_cap {
                    fire_ut[u * ctx.fit_tokens + t] = ctx.fit_fires[l][t * ctx.inter + u];
                }
            }
            out.push(LayerGeometry {
                layer: l,
                down: down_u,
                gate: gate_u,
                up: up_u,
                norm_gain: None,
                importance: imp_u,
                mean_dirs: Some(dirs_u),
                firings: Some((fire_ut, ctx.fit_tokens)),
                hidden_dim: ctx.width,
            });
        }
        out
    }

    fn build_neuron_features(geoms: &[LayerGeometry]) -> Vec<NeuronFeatures> {
        let mut feats = Vec::new();
        for lg in geoms {
            let dirs = lg.mean_dirs.as_deref().unwrap_or(&[]);
            for u in 0..lg.units() {
                feats.push(NeuronFeatures {
                    id: NeuronId { layer: lg.layer, neuron: u },
                    importance: lg.importance[u],
                    mean_dir: dirs[u * lg.hidden_dim..(u + 1) * lg.hidden_dim].to_vec(),
                    tangent: None,
                });
            }
        }
        feats
    }

    struct Stage2Artifacts {
        geoms: Vec<LayerGeometry>,
        pathways: Vec<NeuralPathway>,
        num_experts: usize,
        initial_labels: Vec<usize>,
        assignments: Vec<Vec<usize>>,
        router_prototypes: Vec<Vec<f32>>,
    }

    fn build_stage2_artifacts(ctx: &ModelContext, device: &Device) -> Stage2Artifacts {
        let cap_units = if ctx.is_smoke { ctx.inter } else { ctx.inter.min(128) };
        let geoms = build_layer_geometries(ctx, cap_units);
        let dag = PathwayDag::build(
            &geoms,
            PathwayDagConfig {
                max_hop: 3,
                min_alignment: 0.15,
                top_out_per_neuron: 4,
                link_mode: LinkMode::NormAwareWeights,
            },
        );
        let pathways = dag.trace_pathways();
        let weighted_paths: Vec<(NeuralPathway, f32)> =
            pathways.iter().cloned().map(|p| (p, 0.85f32)).collect();
        let feats = build_neuron_features(&geoms);
        let aff = AffinityGraph::build(&feats, Some(&dag), &weighted_paths, AffinityConfig::default());
        let disc = discover_natural_clusters(
            &aff,
            ClusterDiscoveryConfig {
                resolution: 1.0,
                min_cluster_neurons: 2,
                max_experts: Some(8),
                max_iters: 32,
            },
        );
        let num_experts = disc.num_experts.max(2);

        // Build RefinementLayerData + single block states for refinement.
        let mut ref_layers = Vec::with_capacity(geoms.len());
        for (l, lg) in geoms.iter().enumerate() {
            let u = lg.units();
            let mut fit_imp = vec![0.0f32; ctx.fit_tokens * u];
            for t in 0..ctx.fit_tokens {
                for i in 0..u {
                    fit_imp[t * u + i] = ctx.fit_fires[l][t * ctx.inter + i].abs();
                }
            }
            let mut held_imp = vec![0.0f32; ctx.held_tokens * u];
            for t in 0..ctx.held_tokens {
                for i in 0..u {
                    held_imp[t * u + i] = ctx.held_fires[l][t * ctx.inter + i].abs();
                }
            }
            ref_layers.push(RefinementLayerData {
                layer: l,
                units: u,
                block: 0,
                importance: lg.importance.clone(),
                mean_dirs: lg.mean_dirs.clone().unwrap_or_default(),
                fit_importance: fit_imp,
                held_importance: held_imp,
            });
        }
        let block_states = vec![RefinementBlockStates {
            hidden_dim: ctx.width,
            fit_tokens: ctx.fit_tokens,
            held_tokens: ctx.held_tokens,
            fit_x_hat: normalize_rows(&ctx.fit_xs[0], ctx.width),
            held_x_hat: normalize_rows(&ctx.held_xs[0], ctx.width),
        }];
        let top_k = (num_experts / 2).max(1).min(num_experts.saturating_sub(1).max(1));
        let ref_cfg = RouterCoupledConfig {
            top_k,
            max_steps: if ctx.is_smoke { 15 } else { 40 },
            patience: 8,
            ..RouterCoupledConfig::default()
        };
        let refined = refine_grouping(
            &ref_layers,
            &block_states,
            &disc.node_labels,
            num_experts,
            &[],
            ref_cfg,
            device,
        );
        let layer_units: Vec<usize> = geoms.iter().map(LayerGeometry::units).collect();
        let snapped = snap_partition(&refined.logits, &layer_units, num_experts)
            .expect("snap_partition valid ragged ExpertWidths");

        Stage2Artifacts {
            geoms,
            pathways,
            num_experts,
            initial_labels: disc.node_labels,
            assignments: snapped.assignments,
            router_prototypes: refined.router_prototypes,
        }
    }

    fn run_exp_8_3(ctx: &ModelContext, s2: &Stage2Artifacts, device: &Device) -> Exp83Result {
        let num_experts = s2.num_experts;
        let top_k = (num_experts / 2).max(1).min(num_experts.saturating_sub(1).max(1));

        let mut ref_layers = Vec::with_capacity(s2.geoms.len());
        for (l, lg) in s2.geoms.iter().enumerate() {
            let u = lg.units();
            let mut fit_imp = vec![0.0f32; ctx.fit_tokens * u];
            for t in 0..ctx.fit_tokens {
                for i in 0..u {
                    fit_imp[t * u + i] = ctx.fit_fires[l][t * ctx.inter + i].abs();
                }
            }
            let mut held_imp = vec![0.0f32; ctx.held_tokens * u];
            for t in 0..ctx.held_tokens {
                for i in 0..u {
                    held_imp[t * u + i] = ctx.held_fires[l][t * ctx.inter + i].abs();
                }
            }
            ref_layers.push(RefinementLayerData {
                layer: l,
                units: u,
                block: 0,
                importance: lg.importance.clone(),
                mean_dirs: lg.mean_dirs.clone().unwrap_or_default(),
                fit_importance: fit_imp,
                held_importance: held_imp,
            });
        }
        let block_states = vec![RefinementBlockStates {
            hidden_dim: ctx.width,
            fit_tokens: ctx.fit_tokens,
            held_tokens: ctx.held_tokens,
            fit_x_hat: normalize_rows(&ctx.fit_xs[0], ctx.width),
            held_x_hat: normalize_rows(&ctx.held_xs[0], ctx.width),
        }];

        // Purely routed (zero forced ALWAYS).
        let pure = refine_grouping(
            &ref_layers,
            &block_states,
            &s2.initial_labels,
            num_experts,
            &[],
            RouterCoupledConfig {
                top_k,
                max_steps: if ctx.is_smoke { 15 } else { 40 },
                patience: 8,
                ..RouterCoupledConfig::default()
            },
            device,
        );

        // Forced ALWAYS baseline: reserve top 12.5% highest-importance neurons per layer as ALWAYS,
        // and route the remaining neurons with matched active neuron budget (top_k - 1 routed experts
        // if always_frac >= 1/E, else top_k).
        let always_frac = 0.125f32;
        let held_x = &block_states[0].held_x_hat;
        let protos = &pure.router_prototypes[0];
        let mut total_outside_always = 0.0f64;
        let routed_k = top_k.saturating_sub(1).max(1);
        for (l, ld) in ref_layers.iter().enumerate() {
            let u = ld.units;
            let n_always = ((u as f32) * always_frac).round() as usize;
            let mut by_imp: Vec<usize> = (0..u).collect();
            by_imp.sort_by(|&a, &b| ld.importance[b].total_cmp(&ld.importance[a]));
            let mut is_always = vec![false; u];
            for &idx in by_imp.iter().take(n_always) {
                is_always[idx] = true;
            }
            let mut layer_out = 0.0f64;
            for t in 0..ctx.held_tokens {
                let x = &held_x[t * ctx.width..(t + 1) * ctx.width];
                let mut scores: Vec<(usize, f32)> = (0..num_experts)
                    .map(|e| {
                        let r = &protos[e * ctx.width..(e + 1) * ctx.width];
                        (e, r.iter().zip(x).map(|(&a, &b)| a * b).sum())
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut keep_e = vec![false; num_experts];
                for &(e, _) in scores.iter().take(routed_k) {
                    keep_e[e] = true;
                }
                let imp_row = &ld.held_importance[t * u..(t + 1) * u];
                let (mut tot, mut out) = (0.0f64, 0.0f64);
                for i in 0..u {
                    let v = f64::from(imp_row[i].max(0.0));
                    tot += v;
                    if !is_always[i] && !keep_e[s2.assignments[l][i]] {
                        out += v;
                    }
                }
                if tot > 1e-12 {
                    layer_out += out / tot;
                }
            }
            total_outside_always += layer_out / ctx.held_tokens.max(1) as f64;
        }
        let forced_always_outside = (total_outside_always / ref_layers.len().max(1) as f64) as f32;

        Exp83Result {
            num_experts,
            top_k,
            active_neuron_budget_frac: top_k as f32 / num_experts as f32,
            purely_routed_initial_outside: pure.initial_held_outside,
            purely_routed_best_outside: pure.best_held_outside,
            forced_always_frac: always_frac,
            forced_always_outside,
            delta_pure_minus_always: pure.best_held_outside - forced_always_outside,
        }
    }

    fn run_exp_8_4(ctx: &ModelContext, s2: &Stage2Artifacts) -> Exp84Result {
        let mut sweep = Vec::new();
        let feats = build_neuron_features(&s2.geoms);

        for (mode_name, link_mode) in [
            ("NormAwareWeights", LinkMode::NormAwareWeights),
            ("FiringCorrelation", LinkMode::FiringCorrelation),
        ] {
            for max_hop in [1usize, 2, 3, 4] {
                let dag = PathwayDag::build(
                    &s2.geoms,
                    PathwayDagConfig {
                        max_hop,
                        min_alignment: 0.15,
                        top_out_per_neuron: 4,
                        link_mode,
                    },
                );
                let paths = dag.trace_pathways();
                let skip_paths = paths.iter().filter(|p| p.has_skip_hop()).count();
                let weighted: Vec<(NeuralPathway, f32)> =
                    paths.iter().cloned().map(|p| (p, 0.85f32)).collect();
                let aff = AffinityGraph::build(&feats, Some(&dag), &weighted, AffinityConfig::default());
                let disc = discover_natural_clusters(&aff, ClusterDiscoveryConfig::default());
                let mut zero_slots = 0usize;
                let mut total_slots = 0usize;
                for counts in disc.layer_counts.values() {
                    total_slots += counts.len();
                    zero_slots += counts.iter().filter(|&&c| c == 0).count();
                }
                sweep.push(Exp84Row {
                    link_mode: mode_name.to_string(),
                    max_hop,
                    dag_edges: dag.graph.edge_count(),
                    pathways_traced: paths.len(),
                    skip_hop_pathways: skip_paths,
                    natural_experts: disc.num_experts,
                    modularity_q: disc.modularity,
                    width_zero_slots: zero_slots,
                    total_slots,
                });
            }
        }

        // Turning-angle histogram across traced pathways in adaptive subspace.
        let mut path_points_all = Vec::new();
        for p in s2.pathways.iter().take(64) {
            if p.knots.len() < 3 {
                continue;
            }
            let wvecs: Vec<Vec<f32>> = p
                .knots
                .iter()
                .map(|k| {
                    let lg = &s2.geoms[k.layer];
                    lg.down[k.neuron * lg.hidden_dim..(k.neuron + 1) * lg.hidden_dim].to_vec()
                })
                .collect();
            let sub = PathwaySubspace::fit(&wvecs, 0.05, 8);
            let pts: Vec<Vec<f64>> = p
                .knots
                .iter()
                .map(|k| {
                    let lg = &s2.geoms[k.layer];
                    let down = &lg.down[k.neuron * lg.hidden_dim..(k.neuron + 1) * lg.hidden_dim];
                    let mean_f: f32 = (0..ctx.fit_tokens)
                        .map(|t| ctx.fit_fires[k.layer][t * ctx.inter + k.neuron].abs())
                        .sum::<f32>()
                        / ctx.fit_tokens.max(1) as f32;
                    sub.project(mean_f.max(1e-3), down)
                })
                .collect();
            path_points_all.push(pts);
        }
        let hist = turning_angle_histogram(&path_points_all, 6);
        let bins_deg = vec![
            "0-30".into(),
            "30-60".into(),
            "60-90".into(),
            "90-120".into(),
            "120-150".into(),
            "150-180".into(),
        ];

        // Effective output rank r (99.5% spectral energy) per layer.
        let mut per_layer_rank = Vec::with_capacity(ctx.layers);
        for l in 0..ctx.layers {
            let t_n = ctx.held_tokens.min(64);
            let mut outputs = vec![0.0f32; t_n * ctx.width];
            for t in 0..t_n {
                for d in 0..ctx.width {
                    let mut acc = 0.0f32;
                    for u in 0..ctx.inter {
                        acc += ctx.held_fires[l][t * ctx.inter + u] * ctx.downs[l][d * ctx.inter + u];
                    }
                    outputs[t * ctx.width + d] = acc;
                }
            }
            per_layer_rank.push(effective_output_rank(&outputs, t_n, ctx.width, 0.995));
        }
        let mean_rank = per_layer_rank.iter().sum::<usize>() as f64 / per_layer_rank.len().max(1) as f64;

        Exp84Result {
            sweep,
            turning_angle_bins_deg: bins_deg,
            turning_angle_histogram: hist,
            per_layer_effective_rank_995: per_layer_rank,
            mean_effective_rank_995: mean_rank,
        }
    }

    fn build_pathway_samples(
        ctx: &ModelContext,
        s2: &Stage2Artifacts,
        max_rank: usize,
        max_pathways: usize,
    ) -> (Vec<PathwaySamples>, f64, f64) {
        let mut out = Vec::new();
        let mut rank_sum = 0.0f64;
        let mut energy_sum = 0.0f64;
        let n_fit = ctx.fit_tokens.min(8);
        let n_held = ctx.held_tokens.min(8);

        for p in s2.pathways.iter().filter(|p| p.knots.len() >= 3).take(max_pathways) {
            let wvecs: Vec<Vec<f32>> = p
                .knots
                .iter()
                .map(|k| {
                    let lg = &s2.geoms[k.layer];
                    let s = lg.importance[k.neuron].max(1e-3);
                    lg.down[k.neuron * lg.hidden_dim..(k.neuron + 1) * lg.hidden_dim]
                        .iter()
                        .map(|&v| v * s)
                        .collect()
                })
                .collect();
            let sub = PathwaySubspace::fit(&wvecs, 0.05, max_rank);
            rank_sum += sub.rank as f64;
            energy_sum += sub.captured_energy;

            let project_split = |fires: &[Vec<f32>], count: usize| -> Vec<Vec<Vec<f64>>> {
                (0..count)
                    .map(|t| {
                        p.knots
                            .iter()
                            .map(|k| {
                                let lg = &s2.geoms[k.layer];
                                let down = &lg.down[k.neuron * lg.hidden_dim..(k.neuron + 1) * lg.hidden_dim];
                                let f = fires[k.layer][t * ctx.inter + k.neuron];
                                sub.project(f, down)
                            })
                            .collect()
                    })
                    .collect()
            };

            let fit_pts = project_split(&ctx.fit_fires, n_fit);
            let held_pts = project_split(&ctx.held_fires, n_held);
            let weights: Vec<f64> = p
                .knots
                .iter()
                .map(|k| f64::from(s2.geoms[k.layer].importance[k.neuron].max(1e-3)))
                .collect();
            out.push(
                PathwaySamples::new(p.clone(), held_pts)
                    .with_fit(fit_pts)
                    .with_weights(weights),
            );
        }

        // Fallback synthetic pathway if DAG produced none with >= 3 knots.
        if out.is_empty() && ctx.layers >= 3 {
            let knots: Vec<NeuronId> = (0..ctx.layers).map(|l| NeuronId { layer: l, neuron: 0 }).collect();
            let p = NeuralPathway { knots };
            let held = vec![(0..ctx.layers).map(|l| vec![(l as f64) * 0.5 + 0.1; max_rank.min(2)]).collect()];
            out.push(PathwaySamples::new(p, held));
            rank_sum = max_rank.min(2) as f64;
            energy_sum = 1.0;
        }

        let cnt = out.len().max(1) as f64;
        (out, rank_sum / cnt, energy_sum / cnt)
    }

    fn run_exp_8_5(ctx: &ModelContext, s2: &Stage2Artifacts) -> Result<Exp85Result, String> {
        let max_pathways = if ctx.is_smoke { 12 } else { 32 };
        let (paths_adapt, mean_d_adapt, energy_adapt) = build_pathway_samples(ctx, s2, 8, max_pathways);
        let (paths_1d, mean_d_1d, energy_1d) = build_pathway_samples(ctx, s2, 1, max_pathways);

        let mut families: Vec<(String, EngineCurveFamily)> = vec![
            ("CubicHermite".into(), EngineCurveFamily::CubicHermite),
            ("QuadraticBSpline(curvo)".into(), EngineCurveFamily::QuadraticBSpline),
            ("Nurbs(curvo,deg=2)".into(), EngineCurveFamily::Nurbs { degree: 2 }),
            ("RidgeBestFit(faer,deg=3)".into(), EngineCurveFamily::RidgeBestFit { degree: 3 }),
        ];
        for deg in 1..=8 {
            families.push((
                format!("PiecewisePoly(splimes,deg={deg})"),
                EngineCurveFamily::PiecewisePoly { degree: deg },
            ));
        }

        let mut rows = Vec::new();
        for (sub_label, pathways, mean_d, mean_e) in [
            ("adaptive_D", &paths_adapt, mean_d_adapt, energy_adapt),
            ("fixed_D=1", &paths_1d, mean_d_1d, energy_1d),
        ] {
            for (fam_name, fam) in &families {
                let cfg = SimplifyConfig {
                    family: *fam,
                    tangent_refit: TangentRefit::FitBlend,
                    endpoint: EndpointMode::Shorten,
                    ..SimplifyConfig::default()
                };
                let h = build_expert_hierarchy(pathways.clone(), &s2.assignments, &cfg)
                    .map_err(|e| format!("Exp 8.5 {fam_name}/{sub_label}: {e}"))?;
                let mut misses: Vec<f64> = h
                    .entries
                    .iter()
                    .map(|e| e.raw_x_miss)
                    .filter(|v| v.is_finite())
                    .collect();
                misses.sort_by(f64::total_cmp);
                let median = if misses.is_empty() { 0.0 } else { misses[misses.len() / 2] };
                let worst = misses.last().copied().unwrap_or(0.0);
                rows.push(Exp85Row {
                    family: fam_name.clone(),
                    subspace_mode: sub_label.to_string(),
                    mean_rank_d: mean_d,
                    mean_captured_energy: mean_e,
                    median_x_miss: median,
                    worst_x_miss: worst,
                });
            }
        }

        Ok(Exp85Result { pathways_evaluated: paths_adapt.len(), rows })
    }

    fn build_route_block_layers(ctx: &ModelContext, s2: &Stage2Artifacts) -> Vec<RouteBlockLayer> {
        let e = s2.num_experts;
        let mut layers = Vec::with_capacity(ctx.layers);
        for l in 0..ctx.layers {
            let u = s2.geoms[l].units();
            let compute_norms = |fires: &[f32], tokens: usize| -> Vec<f32> {
                let mut norms = vec![0.0f32; tokens * e];
                for t in 0..tokens {
                    let mut sum_sq = vec![0.0f64; e];
                    for i in 0..u {
                        let f = f64::from(fires[t * ctx.inter + i]);
                        let ex = s2.assignments[l][i];
                        // Approximate expert output energy via firing^2 * ||down_i||^2.
                        let mut dn2 = 0.0f64;
                        for d in 0..ctx.width {
                            let w = f64::from(ctx.downs[l][d * ctx.inter + i]);
                            dn2 += w * w;
                        }
                        sum_sq[ex] += f * f * dn2;
                    }
                    for ex in 0..e {
                        norms[t * e + ex] = sum_sq[ex].sqrt() as f32;
                    }
                }
                norms
            };
            layers.push(RouteBlockLayer {
                layer: l,
                fit_x_hat: normalize_rows(&ctx.fit_xs[l], ctx.width),
                held_x_hat: normalize_rows(&ctx.held_xs[l], ctx.width),
                fit_expert_norms: compute_norms(&ctx.fit_fires[l], ctx.fit_tokens),
                held_expert_norms: compute_norms(&ctx.held_fires[l], ctx.held_tokens),
            });
        }
        layers
    }

    fn run_exp_8_6(ctx: &ModelContext, s2: &Stage2Artifacts) -> Exp86Result {
        let rb_layers = build_route_block_layers(ctx, s2);
        let top_k = (s2.num_experts / 2).max(1);
        let sweeps: Vec<(&str, f64)> = vec![
            ("B=1 (eps=0.0)", 0.0),
            ("adaptive eps=0.005", 0.005),
            ("adaptive eps=0.01", 0.01),
            ("adaptive eps=0.02", 0.02),
            ("adaptive eps=0.05", 0.05),
            ("adaptive eps=0.10", 0.10),
            ("B=L (eps=1.0)", 1.0),
        ];

        let mut rows = Vec::with_capacity(sweeps.len());
        for (label, eps) in sweeps {
            let cfg = RouteBlockConfig { epsilon_block: eps, top_k, ridge_lambda: 1.0 };
            let part = discover_expert_route_blocks(&rb_layers, s2.num_experts, ctx.width, None, cfg);
            let mean_gap = if part.blocks.is_empty() {
                0.0
            } else {
                part.blocks.iter().map(|b| b.held_capture_gap).sum::<f64>() / part.blocks.len() as f64
            };
            let mut cap_sum = 0.0f64;
            for b in &part.blocks {
                for l in b.start_layer..b.end_layer {
                    cap_sum += importance_capture(
                        &b.router,
                        &rb_layers[b.start_layer].held_x_hat,
                        &rb_layers[l].held_expert_norms,
                        ctx.held_tokens,
                        s2.num_experts,
                        ctx.width,
                        top_k,
                    );
                }
            }
            let mean_cap = cap_sum / ctx.layers.max(1) as f64;
            rows.push(Exp86Row {
                label: label.to_string(),
                epsilon_block: eps,
                num_blocks: part.blocks.len(),
                boundaries: part.boundaries(),
                mean_held_capture_gap: mean_gap,
                mean_held_capture: mean_cap,
            });
        }

        Exp86Result {
            num_layers: ctx.layers,
            num_experts: s2.num_experts,
            top_k,
            rows,
        }
    }

    fn run_exp_8_7(
        ctx: &ModelContext,
        s2: &Stage2Artifacts,
        out_dir: &Path,
        device: &Device,
    ) -> Result<Exp87Result, String> {
        let u_cap = s2.geoms[0].units();
        // Build Stage 3B curve-miss hierarchy for the experts.
        let (pathways, _, _) = build_pathway_samples(ctx, s2, 4, 16);
        let hier = build_expert_hierarchy(pathways, &s2.assignments, &SimplifyConfig::default())
            .map_err(|e| format!("Exp 8.7 hierarchy: {e}"))?;

        let curve_entries: Vec<CurveMissEntry> = hier
            .entries
            .iter()
            .filter_map(|e| match e.unit {
                mummu::convert::simplify::RemovalUnit::Expert(eid) => Some(CurveMissEntry {
                    expert_id: eid as u32,
                    worst_miss: e.x_miss as f32,
                    unit_count: e.control_points.max(1),
                    native_bytes: (e.control_points.max(1) * ctx.width * 4) as u64,
                    tangent_summary: vec![e.x_miss as f32; 2],
                }),
                _ => None,
            })
            .collect();

        let curve_section = CurveSection {
            family: FormatCurveFamily::CubicHermite,
            tangent_dim: 2,
            hierarchy: curve_entries.clone(),
            adjust_levels: vec![mummu_format::AdjustLevel {
                miss_threshold: 0.0,
                deltas: Vec::new(),
            }],
            coupling_hints: Vec::new(),
        };

        let groups_i32: Vec<Vec<i32>> = s2
            .assignments
            .iter()
            .map(|row| row.iter().map(|&e| e as i32).collect())
            .collect();
        let expert_map = ExpertMap::from_groups(&groups_i32);

        // Slice surrogate tensors to `u_cap` neurons so Stage 3C runs cleanly in both smoke and full modes.
        let teacher_downs: Vec<Tensor<2>> = (0..ctx.layers)
            .map(|l| {
                let mut d_slice = vec![0.0f32; ctx.width * u_cap];
                for r in 0..ctx.width {
                    d_slice[r * u_cap..(r + 1) * u_cap]
                        .copy_from_slice(&ctx.downs[l][r * ctx.inter..r * ctx.inter + u_cap]);
                }
                tensor(d_slice, [ctx.width, u_cap], device)
            })
            .collect();
        let slice_fires = |src: &[Vec<f32>], toks: usize| -> Vec<Tensor<2>> {
            (0..ctx.layers)
                .map(|l| {
                    let mut f_slice = vec![0.0f32; toks * u_cap];
                    for t in 0..toks {
                        f_slice[t * u_cap..(t + 1) * u_cap]
                            .copy_from_slice(&src[l][t * ctx.inter..t * ctx.inter + u_cap]);
                    }
                    tensor(f_slice, [toks, u_cap], device)
                })
                .collect()
        };

        let surrogate = MultiLevelSurrogate {
            teacher_downs,
            head: tensor(ctx.head_sub.clone(), [ctx.vocab_sub, ctx.width], device),
            train_x0: tensor(ctx.fit_x0.clone(), [ctx.fit_tokens, ctx.width], device),
            train_firings: slice_fires(&ctx.fit_fires, ctx.fit_tokens),
            held_x0: tensor(ctx.held_x0.clone(), [ctx.held_tokens, ctx.width], device),
            held_firings: slice_fires(&ctx.held_fires, ctx.held_tokens),
        };

        let steps = if ctx.is_smoke { 12 } else { 40 };
        let sched = AdjustSchedule { steps, rate: 5e-3, warmup: 3, eval_every: 4, patience: 3 };

        let shared_cfg = MultiLevelConfig {
            mode: AdjustMode::SharedMultiLevel,
            target: AdjustTarget::DownOnly,
            schedule: sched.clone(),
            sample_count: 3,
            ..MultiLevelConfig::default()
        };
        let shared_out = surrogate.optimize(&curve_section, &expert_map, &shared_cfg)?;
        let (_, shared_payload) = shared_out.export_adjust_levels("sub_0", Precision::F16, 0);

        let per_level_cfg = MultiLevelConfig {
            mode: AdjustMode::PerLevelDeltas,
            target: AdjustTarget::DownOnly,
            schedule: sched,
            sample_count: 3,
            ..MultiLevelConfig::default()
        };
        let per_level_out = surrogate.optimize(&curve_section, &expert_map, &per_level_cfg)?;
        let (_, per_level_payload) = per_level_out.export_adjust_levels("sub_0", Precision::F16, 0);

        // Equal-size dense rival byte footprint (F16 weights for all layers' down + up).
        let dense_rival_bytes = ctx.layers * (2 * u_cap * ctx.width) * 2;

        // Emit a real `.mummu` v2 artifact and round-trip validate with `V2Graph::open`.
        let safe_name: String = ctx
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let artifact_path = out_dir.join(format!("exp8_7_{safe_name}.mummu"));
        if artifact_path.exists() {
            let _ = fs::remove_file(&artifact_path);
        }

        let mut layer_emits = Vec::with_capacity(ctx.layers);
        for l in 0..ctx.layers {
            let up_u = ctx.ups[l][..u_cap * ctx.width].to_vec();
            let mut down_u = vec![0.0f32; ctx.width * u_cap];
            for r in 0..ctx.width {
                down_u[r * u_cap..(r + 1) * u_cap]
                    .copy_from_slice(&ctx.downs[l][r * ctx.inter..r * ctx.inter + u_cap]);
            }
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

        let router_w = s2
            .router_prototypes
            .first()
            .cloned()
            .unwrap_or_else(|| vec![1.0 / (ctx.width as f32).sqrt(); s2.num_experts * ctx.width]);

        let adjust_inputs: Vec<AdjustLevelInput> = if let Some(shared) = &shared_out.shared {
            let deltas: Vec<AdjustDeltaInput> = shared
                .delta
                .iter()
                .enumerate()
                .map(|(l, d)| {
                    let [r, c] = d.dims();
                    AdjustDeltaInput {
                        target_tensor: format!("sub_0.layer.{l}.down"),
                        precision: Precision::F16,
                        shape: vec![r, c],
                        values: host(d.clone()),
                    }
                })
                .collect();
            vec![AdjustLevelInput { miss_threshold: 0.0, deltas }]
        } else {
            vec![AdjustLevelInput { miss_threshold: 0.0, deltas: Vec::new() }]
        };

        let spec = V2EmitSpec {
            model_name: format!("phase8-{}", ctx.name),
            execution_order: vec!["tok_emb".into(), "sub_0".into(), "final_norm".into()],
            sub_moes: vec![SubMoEEmitSpec {
                id: "sub_0".into(),
                in_dim: ctx.width,
                out_dim: ctx.width,
                route_rate: RouteRate::Token,
                op_graph: vec![
                    Op::Linear { in_dim: ctx.width, out_dim: ctx.width, bias: false },
                    Op::Activation { name: ActivationKind::Silu },
                    Op::Linear { in_dim: ctx.width, out_dim: ctx.width, bias: false },
                ],
                state_spec: StateSpec::Stateless,
                route_block: ctx.layers.max(1),
                group: groups_i32,
                expert_count: s2.num_experts,
                routers: vec![router_w],
                layers: layer_emits,
                scale_quirks: ModelScaleQuirks::default(),
                probe_residuals: None,
                anchor_max_rank: 4.min(ctx.width),
                curve_family: FormatCurveFamily::CubicHermite,
                tangent_dim: 2,
                curve_hierarchy: Some(curve_entries),
                adjust_levels: adjust_inputs,
                coupling_hints: vec![CouplingHint {
                    from_sub_moe: "sub_0".into(),
                    to_sub_moe: "sub_0".into(),
                    strength: 1.0,
                }],
            }],
            norms: vec![NormEmitSpec {
                name: "final_norm".into(),
                values: vec![1.0f32; ctx.width],
                source_native: Precision::F32,
            }],
            lookups: vec![LookupEmitSpec {
                name: "tok_emb".into(),
                shape: vec![ctx.vocab_sub, ctx.width],
                values: ctx.head_sub.clone(),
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

        let _hdr = emit_mummu_v2(&spec, &artifact_path)?;
        let artifact_bytes = fs::metadata(&artifact_path).map(|m| m.len()).unwrap_or(0);

        // Round-trip open and validate with `V2Graph::open` (checks magic, version, SHA-256, alignment, CurveSection).
        let graph = V2Graph::open(&artifact_path, device)?;
        let sub_moe = graph
            .sub_moes
            .first()
            .ok_or("V2Graph round-trip returned 0 SubMoEs")?;
        let probe_in: Vec<f32> = ctx.held_x0[..ctx.width].to_vec();
        let top_k = (s2.num_experts / 2).max(1);
        let fwd = sub_moe.execute_layer_f32(0, &probe_in, top_k)?;
        let fwd_l2 = fwd.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if !fwd_l2.is_finite() {
            return Err("V2Graph forward pass produced non-finite output".into());
        }

        Ok(Exp87Result {
            thresholds: shared_out.report.thresholds.clone(),
            shared_initial_kl: shared_out.report.initial_held_kl,
            shared_best_kl: shared_out.report.best_held_kl,
            shared_initial_residual: shared_out.report.initial_held_residual,
            shared_best_residual: shared_out.report.best_held_residual,
            shared_delta_bytes: shared_payload.len(),
            per_level_initial_kl: per_level_out.report.initial_held_kl,
            per_level_best_kl: per_level_out.report.best_held_kl,
            per_level_initial_residual: per_level_out.report.initial_held_residual,
            per_level_best_residual: per_level_out.report.best_held_residual,
            per_level_delta_bytes: per_level_payload.len(),
            dense_rival_bytes,
            v2_artifact_path: artifact_path.display().to_string(),
            v2_artifact_bytes: artifact_bytes,
            v2_roundtrip_ok: true,
            v2_sub_moes: graph.sub_moes.len(),
            v2_total_units: sub_moe.expert_bank.total_units(),
            v2_forward_l2_norm: fwd_l2,
        })
    }

    // -----------------------------------------------------------------------
    // Build ModelContext + run selected experiments for either smoke or GGUF
    // -----------------------------------------------------------------------

    fn run_for_smoke(
        corpus: &CalibrationCorpus,
        exps: &BTreeSet<String>,
        out_dir: &Path,
        device: &Device,
    ) -> Result<ModelReport, String> {
        let t0 = Instant::now();
        let (vocab, width, inter, layers) = (64usize, 16usize, 24usize, 4usize);
        let body = ToyBody::new(vocab, width, inter, layers, device);
        let ad = body.on_autodiff();

        // Exp 8.1: Streaming convergence curve using CalibrationCorpus::load_default().
        let trace_cfg = StreamingTraceConfig {
            stream: StreamConfig { batch_size: 5, seed: 42, val_fraction: 0.2, repeat: false },
            convergence: ConvergenceConfig {
                epsilon_theta: 0.05,
                epsilon_flip: 0.05,
                consecutive_batches: 2,
                max_batches: 8,
                num_prototypes: 4,
                min_importance: 1e-12,
            },
            tokens_per_passage: 8,
            max_seq_len: 24,
            skip_first_token: true,
            ancestor_offsets: vec![1, 2],
            seed: 42,
        };
        let streamed = trace_streaming(
            &body,
            &ad,
            corpus,
            |p| simple_byte_tokenize(p, vocab, 24),
            &TaskObjective::NextToken,
            &trace_cfg,
        );

        let exp_8_1 = exps.contains("8.1").then(|| Exp81Result {
            converged: streamed.stats.converged,
            batches_processed: streamed.stats.batches_processed,
            passages_processed: streamed.stats.passages_processed,
            tokens_processed: streamed.stats.tokens_processed,
            validation_passages_reserved: streamed.stats.validation_passages_reserved,
            curve: streamed
                .stats
                .history
                .iter()
                .map(|b| Exp81Batch {
                    batch: b.batch,
                    passages: b.passages_in_batch,
                    tokens: b.tokens_in_batch,
                    active_neurons: b.active_neurons,
                    median_angular_drift: b.median_angular_drift,
                    flip_rate: b.flip_rate,
                    consecutive_below: b.consecutive_below,
                    should_stop: b.should_stop,
                })
                .collect(),
        });

        let (train_p, val_p) = corpus.split(42, 0.2);
        let fit_ids: Vec<Vec<i32>> = train_p.iter().take(6).map(|p| simple_byte_tokenize(p, vocab, 24)).collect();
        let held_ids: Vec<Vec<i32>> = val_p.iter().take(4).map(|p| simple_byte_tokenize(p, vocab, 24)).collect();
        let (fit_xs, fit_fires, fit_x0, fit_tokens) = collect_split_states(&body, &fit_ids, 6, 101);
        let (held_xs, held_fires, held_x0, held_tokens) = collect_split_states(&body, &held_ids, 6, 202);

        let gates: Vec<Vec<f32>> = (0..layers).map(|l| host(body.ffn(l).gate)).collect();
        let ups: Vec<Vec<f32>> = (0..layers).map(|l| host(body.ffn(l).up)).collect();
        let downs: Vec<Vec<f32>> = (0..layers).map(|l| host(body.ffn(l).down)).collect();

        let mut importance = Vec::with_capacity(layers);
        let mut mean_dirs = Vec::with_capacity(layers);
        let mut concentrations = Vec::with_capacity(layers);
        for l in 0..layers {
            let ls = &streamed.stats.layers[l];
            importance.push(ls.total_importance.iter().map(|&v| v as f32).collect());
            let mut dirs = Vec::with_capacity(inter * width);
            let mut kappas = Vec::with_capacity(inter);
            for u in 0..inter {
                let d = ls.mean_direction(u).unwrap_or_else(|| {
                    let mut v = vec![0.0f32; width];
                    v[u % width] = 1.0;
                    v
                });
                dirs.extend_from_slice(&d);
                kappas.push(ls.concentration(u));
            }
            mean_dirs.push(dirs);
            concentrations.push(kappas);
        }

        let ctx = ModelContext {
            name: "smoke-synthetic-4L-16d-24u".into(),
            is_smoke: true,
            layers,
            width,
            inter,
            gates,
            ups,
            downs,
            fit_xs,
            held_xs,
            fit_fires,
            held_fires,
            importance,
            mean_dirs,
            concentrations,
            fit_tokens,
            held_tokens,
            fit_x0,
            held_x0,
            head_sub: host(body.head.clone()),
            vocab_sub: vocab,
        };

        run_remaining_exps(&ctx, exp_8_1, exps, out_dir, device, t0)
    }

    fn run_for_checkpoint(
        path: &Path,
        corpus: &CalibrationCorpus,
        exps: &BTreeSet<String>,
        out_dir: &Path,
        device: &Device,
    ) -> Result<ModelReport, String> {
        let t0 = Instant::now();
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint")
            .to_string();
        eprintln!("[phase8-sweep] opening {name} ({})...", path.display());
        let file = GgufFile::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let teacher = Teacher::open(&file, device)?;
        let ad = teacher.on_autodiff();
        let asker = Asker::new(&file)?;

        let tokenize = |p: &Passage| -> Vec<i32> {
            let mut v: Vec<i32> = asker.bos().map(|b| b as i32).into_iter().collect();
            if let Ok(ids) = asker.encode(&p.text) {
                v.extend(ids.into_iter().map(|i| i as i32));
            }
            v
        };

        let trace_cfg = StreamingTraceConfig {
            stream: StreamConfig { batch_size: 5, seed: 42, val_fraction: 0.2, repeat: false },
            convergence: ConvergenceConfig {
                max_batches: 16,
                ..ConvergenceConfig::default()
            },
            tokens_per_passage: 32,
            max_seq_len: 128,
            skip_first_token: true,
            ancestor_offsets: vec![1, 2, 4],
            seed: 42,
        };
        let streamed = trace_streaming(
            &teacher,
            &ad,
            corpus,
            &tokenize,
            &TaskObjective::NextToken,
            &trace_cfg,
        );
        drop(ad);

        let exp_8_1 = exps.contains("8.1").then(|| Exp81Result {
            converged: streamed.stats.converged,
            batches_processed: streamed.stats.batches_processed,
            passages_processed: streamed.stats.passages_processed,
            tokens_processed: streamed.stats.tokens_processed,
            validation_passages_reserved: streamed.stats.validation_passages_reserved,
            curve: streamed
                .stats
                .history
                .iter()
                .map(|b| Exp81Batch {
                    batch: b.batch,
                    passages: b.passages_in_batch,
                    tokens: b.tokens_in_batch,
                    active_neurons: b.active_neurons,
                    median_angular_drift: b.median_angular_drift,
                    flip_rate: b.flip_rate,
                    consecutive_below: b.consecutive_below,
                    should_stop: b.should_stop,
                })
                .collect(),
        });

        let layers = teacher.layers();
        let width = teacher.width;
        let inter = teacher.inter;

        let (train_p, val_p) = corpus.split(42, 0.2);
        let fit_ids: Vec<Vec<i32>> = train_p
            .iter()
            .take(8)
            .map(|p| {
                let mut v = tokenize(p);
                v.truncate(128);
                v
            })
            .collect();
        let held_ids: Vec<Vec<i32>> = val_p
            .iter()
            .take(4)
            .map(|p| {
                let mut v = tokenize(p);
                v.truncate(128);
                v
            })
            .collect();

        let (fit_xs, fit_fires, fit_x0, fit_tokens) = collect_split_states(&teacher, &fit_ids, 16, 101);
        let (held_xs, held_fires, held_x0, held_tokens) = collect_split_states(&teacher, &held_ids, 16, 202);

        let gates: Vec<Vec<f32>> = (0..layers).map(|l| host(teacher.ffn(l).gate)).collect();
        let ups: Vec<Vec<f32>> = (0..layers).map(|l| host(teacher.ffn(l).up)).collect();
        let downs: Vec<Vec<f32>> = (0..layers).map(|l| host(teacher.ffn(l).down)).collect();

        let mut importance = Vec::with_capacity(layers);
        let mut mean_dirs = Vec::with_capacity(layers);
        let mut concentrations = Vec::with_capacity(layers);
        for l in 0..layers {
            let ls = &streamed.stats.layers[l];
            importance.push(ls.total_importance.iter().map(|&v| v as f32).collect());
            let mut dirs = Vec::with_capacity(inter * width);
            let mut kappas = Vec::with_capacity(inter);
            for u in 0..inter {
                let d = ls.mean_direction(u).unwrap_or_else(|| {
                    let mut v = vec![0.0f32; width];
                    v[u % width] = 1.0;
                    v
                });
                dirs.extend_from_slice(&d);
                kappas.push(ls.concentration(u));
            }
            mean_dirs.push(dirs);
            concentrations.push(kappas);
        }

        // Compact deterministic projection head `[64, width]` for Stage 3C surrogate.
        let vocab_sub = 64usize;
        let mut rng = Rng::new(0x87_C0DE);
        let head_sub: Vec<f32> = (0..vocab_sub * width)
            .map(|_| {
                let u = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * (1.0 / (width as f32).sqrt())
            })
            .collect();

        let ctx = ModelContext {
            name,
            is_smoke: false,
            layers,
            width,
            inter,
            gates,
            ups,
            downs,
            fit_xs,
            held_xs,
            fit_fires,
            held_fires,
            importance,
            mean_dirs,
            concentrations,
            fit_tokens,
            held_tokens,
            fit_x0,
            held_x0,
            head_sub,
            vocab_sub,
        };

        run_remaining_exps(&ctx, exp_8_1, exps, out_dir, device, t0)
    }

    fn run_remaining_exps(
        ctx: &ModelContext,
        exp_8_1: Option<Exp81Result>,
        exps: &BTreeSet<String>,
        out_dir: &Path,
        device: &Device,
        t0: Instant,
    ) -> Result<ModelReport, String> {
        let exp_8_2 = if exps.contains("8.2") { Some(run_exp_8_2(ctx)?) } else { None };

        let need_s2 = ["8.3", "8.4", "8.5", "8.6", "8.7"].iter().any(|e| exps.contains(*e));
        let s2 = need_s2.then(|| build_stage2_artifacts(ctx, device));

        let exp_8_3 = exps.contains("8.3").then(|| run_exp_8_3(ctx, s2.as_ref().unwrap(), device));
        let exp_8_4 = exps.contains("8.4").then(|| run_exp_8_4(ctx, s2.as_ref().unwrap()));
        let exp_8_5 = if exps.contains("8.5") {
            Some(run_exp_8_5(ctx, s2.as_ref().unwrap())?)
        } else {
            None
        };
        let exp_8_6 = exps.contains("8.6").then(|| run_exp_8_6(ctx, s2.as_ref().unwrap()));
        let exp_8_7 = if exps.contains("8.7") {
            Some(run_exp_8_7(ctx, s2.as_ref().unwrap(), out_dir, device)?)
        } else {
            None
        };

        Ok(ModelReport {
            model_name: ctx.name.clone(),
            layers: ctx.layers,
            width: ctx.width,
            inter: ctx.inter,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            exp_8_1,
            exp_8_2,
            exp_8_3,
            exp_8_4,
            exp_8_5,
            exp_8_6,
            exp_8_7,
        })
    }

    // -----------------------------------------------------------------------
    // Markdown renderer
    // -----------------------------------------------------------------------

    fn render_markdown(rep: &SweepReport) -> String {
        let mut md = String::new();
        md.push_str("# Phase 8B AESB Empirical Sweep Summary\n\n");
        md.push_str(&format!(
            "- **Timestamp:** `{}`\n- **Device:** `{}` | **Smoke:** `{}`\n- **Corpus:** `{}` ({} passages; domains {:?}: {:?})\n\n",
            rep.timestamp_utc,
            rep.device,
            rep.smoke,
            rep.corpus_source,
            rep.corpus_passages,
            Domain::ALL.map(Domain::as_str),
            rep.corpus_domains
        ));

        for m in &rep.models {
            md.push_str(&format!(
                "## Model: `{}` ({}L x {}d, inter={}, {:.2}s)\n\n",
                m.model_name, m.layers, m.width, m.inter, m.elapsed_secs
            ));

            if let Some(e1) = &m.exp_8_1 {
                md.push_str("### Exp 8.1 — Stage 1 Streaming Convergence\n\n");
                md.push_str(&format!(
                    "Converged: `{}` | Batches: `{}` | Passages: `{}` | Tokens: `{}` | Val reserved: `{}`\n\n",
                    e1.converged, e1.batches_processed, e1.passages_processed, e1.tokens_processed, e1.validation_passages_reserved
                ));
                md.push_str("| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |\n|---:|---:|---:|---:|---:|---:|---:|\n");
                for b in &e1.curve {
                    md.push_str(&format!(
                        "| {} | {} | {} | {} | {:.5} | {:.4} | {} |\n",
                        b.batch, b.passages, b.tokens, b.active_neurons, b.median_angular_drift, b.flip_rate, b.consecutive_below
                    ));
                }
                md.push('\n');
            }

            if let Some(e2) = &m.exp_8_2 {
                md.push_str("### Exp 8.2 — Universal Hadamard Rotation\n\n");
                md.push_str("| Metric | Before | After | Reduction |\n|---|---:|---:|---:|\n");
                md.push_str(&format!("| Peak-to-RMS | {:.4} | {:.4} | {:.2}x |\n", e2.peak_to_rms_before, e2.peak_to_rms_after, e2.peak_to_rms_reduction));
                md.push_str(&format!("| Kurtosis | {:.4} | {:.4} | {:.2}x |\n", e2.kurtosis_before, e2.kurtosis_after, e2.kurtosis_reduction));
                md.push_str(&format!("| Cone kappa | {:.4} | {:.4} | — |\n", e2.mean_cone_kappa_before, e2.mean_cone_kappa_after));
                md.push_str(&format!("| Q4 Rel-RMSE | {:.5} | {:.5} | {:.2}x |\n", e2.q4_rmse_before, e2.q4_rmse_after, if e2.q4_rmse_after > 0.0 { e2.q4_rmse_before / e2.q4_rmse_after } else { 1.0 }));
                md.push_str(&format!("| Q2 Rel-RMSE | {:.5} | {:.5} | {:.2}x |\n\n", e2.q2_rmse_before, e2.q2_rmse_after, if e2.q2_rmse_after > 0.0 { e2.q2_rmse_before / e2.q2_rmse_after } else { 1.0 }));
            }

            if let Some(e3) = &m.exp_8_3 {
                md.push_str("### Exp 8.3 — Purely Routed vs. Forced ALWAYS\n\n");
                md.push_str("| Mode | Experts | top-k | Held Outside-Importance |\n|---|---:|---:|---:|\n");
                md.push_str(&format!("| Purely Routed (initial) | {} | {} | {:.5} |\n", e3.num_experts, e3.top_k, e3.purely_routed_initial_outside));
                md.push_str(&format!("| Purely Routed (refined) | {} | {} | {:.5} |\n", e3.num_experts, e3.top_k, e3.purely_routed_best_outside));
                md.push_str(&format!("| Forced ALWAYS ({:.1}%) | {} | {} | {:.5} |\n\n", e3.forced_always_frac * 100.0, e3.num_experts, e3.top_k, e3.forced_always_outside));
            }

            if let Some(e4) = &m.exp_8_4 {
                md.push_str("### Exp 8.4 — Natural Louvain E, Skip Hops, LinkMode, Turning Angles & Effective Rank\n\n");
                md.push_str("| LinkMode | H_max | DAG Edges | Pathways | Skip-Hop Paths | Natural E | Modularity Q | Width-0 Slots |\n|---|---:|---:|---:|---:|---:|---:|---:|\n");
                for r in &e4.sweep {
                    md.push_str(&format!(
                        "| {} | {} | {} | {} | {} | {} | {:.4} | {}/{} |\n",
                        r.link_mode, r.max_hop, r.dag_edges, r.pathways_traced, r.skip_hop_pathways, r.natural_experts, r.modularity_q, r.width_zero_slots, r.total_slots
                    ));
                }
                md.push_str(&format!(
                    "\n- **Turning-angle histogram ({:?} deg):** `{:?}`\n- **Effective output rank (99.5% energy):** `{:?}` (mean `{:.2}`)\n\n",
                    e4.turning_angle_bins_deg, e4.turning_angle_histogram, e4.per_layer_effective_rank_995, e4.mean_effective_rank_995
                ));
            }

            if let Some(e5) = &m.exp_8_5 {
                md.push_str("### Exp 8.5 — Pluggable Curve Families & Adaptive SVD Rank D vs. D=1\n\n");
                md.push_str("| Family | Subspace | Mean D | Energy | Median x_miss | Worst x_miss |\n|---|---|---:|---:|---:|---:|\n");
                for r in &e5.rows {
                    md.push_str(&format!(
                        "| {} | {} | {:.2} | {:.4} | {:.5} | {:.5} |\n",
                        r.family, r.subspace_mode, r.mean_rank_d, r.mean_captured_energy, r.median_x_miss, r.worst_x_miss
                    ));
                }
                md.push('\n');
            }

            if let Some(e6) = &m.exp_8_6 {
                md.push_str("### Exp 8.6 — Adaptive `expert_route_block` Tolerance Sweep\n\n");
                md.push_str("| Config | eps_block | Blocks M | Boundaries | Mean Capture Gap | Mean Capture |\n|---|---:|---:|---|---:|---:|\n");
                for r in &e6.rows {
                    md.push_str(&format!(
                        "| {} | {:.3} | {} | `{:?}` | {:.5} | {:.5} |\n",
                        r.label, r.epsilon_block, r.num_blocks, r.boundaries, r.mean_held_capture_gap, r.mean_held_capture
                    ));
                }
                md.push('\n');
            }

            if let Some(e7) = &m.exp_8_7 {
                md.push_str("### Exp 8.7 — Stage 3C Multi-Level Adjust & `.mummu` v2 Round-Trip\n\n");
                md.push_str("| Mode | Initial KL | Best KL | Initial Residual | Best Residual | Payload Bytes |\n|---|---:|---:|---:|---:|---:|\n");
                md.push_str(&format!("| SharedMultiLevel | {:.5} | {:.5} | {:.5} | {:.5} | {} |\n", e7.shared_initial_kl, e7.shared_best_kl, e7.shared_initial_residual, e7.shared_best_residual, e7.shared_delta_bytes));
                md.push_str(&format!("| PerLevelDeltas | {:.5} | {:.5} | {:.5} | {:.5} | {} |\n", e7.per_level_initial_kl, e7.per_level_best_kl, e7.per_level_initial_residual, e7.per_level_best_residual, e7.per_level_delta_bytes));
                md.push_str(&format!("| Dense Rival (F16) | — | — | — | — | {} |\n\n", e7.dense_rival_bytes));
                md.push_str(&format!(
                    "- **`.mummu` v2 artifact:** `{}` ({} bytes, round-trip `V2Graph::open` ok=`{}`, SubMoEs=`{}`, units=`{}`, fwd L2=`{:.5}`)\n\n",
                    e7.v2_artifact_path, e7.v2_artifact_bytes, e7.v2_roundtrip_ok, e7.v2_sub_moes, e7.v2_total_units, e7.v2_forward_l2_norm
                ));
            }
        }
        md
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args()?;
        let device = resolve_device(&args.device)?;
        fs::create_dir_all(&args.out_dir)
            .map_err(|e| format!("failed to create {}: {e}", args.out_dir.display()))?;

        let corpus = CalibrationCorpus::load_default();
        let corpus_source = match corpus.source() {
            CorpusSource::Builtin => "builtin".to_string(),
            CorpusSource::LocalDir(p) => format!("local:{}", p.display()),
            CorpusSource::Hybrid { dir, external_count, builtin_count } => {
                format!("hybrid:{} (ext={external_count}, builtin={builtin_count})", dir.display())
            }
        };

        let mut model_reports = Vec::new();
        if args.smoke {
            eprintln!("[phase8-sweep] running --smoke synthetic validation across {:?}...", args.exps);
            model_reports.push(run_for_smoke(&corpus, &args.exps, &args.out_dir, &device)?);
        } else {
            let ckpts = discover_checkpoints(&args.models);
            if ckpts.is_empty() {
                eprintln!("[phase8-sweep] no local checkpoints found; falling back to synthetic smoke validation");
                model_reports.push(run_for_smoke(&corpus, &args.exps, &args.out_dir, &device)?);
            } else {
                for ckpt in ckpts {
                    match run_for_checkpoint(&ckpt, &corpus, &args.exps, &args.out_dir, &device) {
                        Ok(r) => model_reports.push(r),
                        Err(err) => {
                            eprintln!("[phase8-sweep] WARN skipping {}: {err}", ckpt.display());
                        }
                    }
                }
            }
        }

        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let report = SweepReport {
            timestamp_utc: format!("epoch-{secs}"),
            device: args.device,
            smoke: args.smoke,
            corpus_source,
            corpus_passages: corpus.len(),
            corpus_domains: corpus.domain_counts(),
            models: model_reports,
        };

        let json_str = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize report JSON: {e}"))?;
        let md_str = render_markdown(&report);

        let tag = if report.smoke { "smoke" } else { "overnight" };
        let json_path = args.out_dir.join(format!("phase8-{tag}-{secs}.json"));
        let latest_json = args.out_dir.join("latest.json");
        let md_path = args.out_dir.join("SUMMARY.md");

        fs::write(&json_path, &json_str).map_err(|e| format!("write {}: {e}", json_path.display()))?;
        fs::write(&latest_json, &json_str).map_err(|e| format!("write {}: {e}", latest_json.display()))?;
        fs::write(&md_path, &md_str).map_err(|e| format!("write {}: {e}", md_path.display()))?;

        println!("Wrote JSON: {}", json_path.display());
        println!("Wrote JSON: {}", latest_json.display());
        println!("Wrote MD:   {}", md_path.display());
        Ok(())
    }
}
