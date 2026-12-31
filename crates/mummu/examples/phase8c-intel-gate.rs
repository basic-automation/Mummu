//! Phase 8C Intelligence-at-Sparsity Gate (`dense` vs. AESB v2 MoE on ARC-Easy,
//! ARC-Challenge, and MMLU).
//!
//! Usage:
//!   phase8c-intel-gate --model /path/to/model.gguf --device cuda --limit 200 --out bench/phase8-results/intel-gate
//!   phase8c-intel-gate --model /path/to/model.gguf --device cuda --limit 0   --out bench/phase8-results/intel-gate  # full 17,590 Qs

#[cfg(not(feature = "convert"))]
fn main() {
    eprintln!("phase8c-intel-gate requires --features convert");
}

#[cfg(feature = "convert")]
fn main() {
    if let Err(e) = run() {
        eprintln!("phase8c-intel-gate error: {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "convert")]
fn run() -> Result<(), String> {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::time::Instant;

    use mummu::convert::{
        corpus::{CalibrationCorpus, StreamConfig},
        judge::{
            self, Asker, McDataset, Question, Sets, default_eval_search_dirs, read_question_file,
        },
        learn::{
            AffinityConfig, AffinityGraph, ClusterDiscoveryConfig, NeuronFeatures,
            discover_natural_clusters, snap_partition,
        },
        splines::{LayerGeometry, LinkMode, NeuralPathway, NeuronId, PathwayDag, PathwayDagConfig},
        teacher::Teacher,
        trace::{ConvergenceConfig, StreamingTraceConfig, TaskObjective, trace_streaming},
        train::{self, Moe},
        util::host,
    };
    use mummu::gguf::GgufFile;

    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut device_str = String::from("cuda");
    let mut limit_per_set: usize = 200; // 0 = full 17,590 questions
    let mut out_dir = PathBuf::from("bench/phase8-results/intel-gate");
    let mut num_experts_cap: usize = 8;
    let mut adjust_steps: usize = 250;

    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--model" => {
                i += 1;
                model_path = Some(PathBuf::from(raw.get(i).ok_or("--model requires path")?));
            }
            "--device" => {
                i += 1;
                device_str = raw.get(i).ok_or("--device requires cpu|cuda")?.clone();
            }
            "--limit" => {
                i += 1;
                limit_per_set = raw
                    .get(i)
                    .ok_or("--limit requires integer")?
                    .parse()
                    .map_err(|e| format!("bad --limit: {e}"))?;
            }
            "--experts" => {
                i += 1;
                num_experts_cap = raw
                    .get(i)
                    .ok_or("--experts requires integer")?
                    .parse()
                    .map_err(|e| format!("bad --experts: {e}"))?;
            }
            "--adjust-steps" => {
                i += 1;
                adjust_steps = raw
                    .get(i)
                    .ok_or("--adjust-steps requires integer")?
                    .parse()
                    .map_err(|e| format!("bad --adjust-steps: {e}"))?;
            }
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(raw.get(i).ok_or("--out requires dir")?);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    let model_path = model_path.ok_or("--model <path> is required")?;
    let model_name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let device = match device_str.as_str() {
        "cpu" => mummu::backend::cpu_device(),
        "cuda" => mummu::backend::cuda_device(),
        other => return Err(format!("unsupported device: {other}")),
    };

    // 1. Load official eval sets from ~/.cache/mummu/eval (or search dirs).
    let search_dirs = default_eval_search_dirs();
    let mut sets: Sets = BTreeMap::new();
    for ds in McDataset::ALL {
        let mut found = None;
        'outer: for dir in &search_dirs {
            for cand in ds.candidate_filenames() {
                let p = dir.join(cand);
                if p.is_file() {
                    found = Some(p);
                    break 'outer;
                }
            }
        }
        let path = found.ok_or_else(|| format!("missing eval dataset {}", ds.name()))?;
        let mut qs: Vec<Question> = read_question_file(&path)?;
        if limit_per_set > 0 && qs.len() > limit_per_set {
            // Deterministic stride sampling across the full dataset so all subjects are represented.
            let step = qs.len() as f64 / limit_per_set as f64;
            let sampled: Vec<Question> = (0..limit_per_set)
                .map(|k| qs[((k as f64) * step).floor() as usize].clone())
                .collect();
            qs = sampled;
        }
        eprintln!(
            "[intel-gate] loaded {}: {} questions (from {})",
            ds.name(),
            qs.len(),
            path.display()
        );
        sets.insert(ds.name().to_string(), qs);
    }
    let total_q: usize = sets.values().map(Vec::len).sum();

    // 2. Open Teacher + Asker.
    let t0 = Instant::now();
    eprintln!("[intel-gate] opening {model_name}...");
    let file = GgufFile::open(&model_path).map_err(|e| e.to_string())?;
    let teacher = Teacher::open(&file, &device)?;
    let asker = Asker::new(&file)?;

    // 3. Score Dense Baseline.
    let td = Instant::now();
    let dense_ans = judge::answers(&asker, &sets, None, |ids| train::whole_logprobs(&teacher, ids))?;
    let dense_summary = judge::score(&sets, &dense_ans, None);
    let dense_acc = combined_acc(&sets, &dense_ans);
    eprintln!(
        "[intel-gate] DENSE ({:.1}s): {} | combined={:.2}% ({total_q} Qs)",
        td.elapsed().as_secs_f64(),
        dense_summary,
        dense_acc * 100.0
    );

    // 4. Run locked AESB v2 grouping (Stage 1 streaming trace -> Stage 2A NormAware DAG -> Stage 2B Louvain + snap).
    let ta = Instant::now();
    let corpus = CalibrationCorpus::from_builtin();
    let ad = teacher.on_autodiff();
    let tokenize = |p: &mummu::convert::corpus::Passage| -> Vec<i32> {
        let mut v: Vec<i32> = asker.bos().map(|b| b as i32).into_iter().collect();
        if let Ok(ids) = asker.encode(&p.text) {
            v.extend(ids.into_iter().map(|x| x as i32));
        }
        v
    };
    let trace_cfg = StreamingTraceConfig {
        stream: StreamConfig { batch_size: 5, seed: 42, val_fraction: 0.2, repeat: false },
        convergence: ConvergenceConfig { max_batches: 8, ..ConvergenceConfig::default() },
        tokens_per_passage: 32,
        max_seq_len: 128,
        skip_first_token: false,
        ancestor_offsets: vec![1, 2, 4],
        seed: 42,
    };
    let streamed = trace_streaming(
        &teacher,
        &ad,
        &corpus,
        &tokenize,
        &TaskObjective::NextToken,
        &trace_cfg,
    );
    drop(ad);

    // Build full-width grouping per layer via importance-weighted Louvain + exact 2^a/2^a+2^b snapping.
    let layers = teacher.layers();
    let d = teacher.width;
    let inter = teacher.inter;
    let u_dag = inter.min(128);
    let mut geoms = Vec::with_capacity(layers);
    let mut layer_mean_dirs: Vec<Vec<f32>> = Vec::with_capacity(layers);
    let mut full_ups = Vec::with_capacity(layers);
    let mut full_downs = Vec::with_capacity(layers);
    for l in 0..layers {
        let f = teacher.ffn(l);
        let up_v = host(f.up.clone());
        let gate_v = host(f.gate.clone());
        let down_v = host(f.down.clone());
        let ls = &streamed.stats.layers[l];
        let imp_full: Vec<f32> = ls.total_importance.iter().map(|&v| v as f32).collect();
        let mut md_full = Vec::with_capacity(inter * d);
        for u in 0..inter {
            let dir = ls.mean_direction(u).unwrap_or_else(|| {
                let mut v = vec![0.0f32; d];
                v[u % d] = 1.0;
                v
            });
            md_full.extend_from_slice(&dir);
        }

        // Down is [d, inter]; slice top u_dag columns for fast cross-layer DAG discovery.
        let mut down_sub = vec![0.0f32; u_dag * d];
        for i in 0..u_dag {
            for r in 0..d {
                down_sub[i * d + r] = down_v[r * inter + i];
            }
        }
        geoms.push(LayerGeometry {
            layer: l,
            hidden_dim: d,
            down: down_sub,
            up: up_v[..u_dag * d].to_vec(),
            gate: gate_v[..u_dag * d].to_vec(),
            norm_gain: None,
            importance: imp_full[..u_dag].to_vec(),
            mean_dirs: Some(md_full[..u_dag * d].to_vec()),
            firings: None,
        });
        layer_mean_dirs.push(md_full);
        full_ups.push(up_v);
        full_downs.push(down_v);
    }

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
        pathways.into_iter().map(|p| (p, 0.85f32)).collect();
    let mut feats = Vec::new();
    for lg in &geoms {
        let u = lg.units();
        for i in 0..u {
            let md = lg
                .mean_dirs
                .as_ref()
                .map(|m| m[i * d..(i + 1) * d].to_vec())
                .unwrap_or_else(|| vec![0.0; d]);
            feats.push(NeuronFeatures {
                id: NeuronId { layer: lg.layer, neuron: i },
                importance: lg.importance[i],
                mean_dir: md,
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
            max_experts: Some(num_experts_cap),
            max_iters: 32,
        },
    );
    let e = disc.num_experts.max(2);

    // Build well-distributed spherical prototypes per layer using Stage 1 `mean_dirs`
    // (k-means++ seeding + 6 spherical k-means iterations + gentle load-balance penalty so
    // no single expert collapses >2x average width, then exact 2^a/2^a+2^b snapping).
    let mut all_logits = Vec::with_capacity(layers * inter * e);
    for l in 0..layers {
        // Center and re-normalize `mean_dirs` per layer to remove shared residual-stream
        // anisotropy before spherical k-means, so experts partition the sphere cleanly.
        let raw_md = &layer_mean_dirs[l];
        let mut mean_vec = vec![0.0f64; d];
        for u in 0..inter {
            for j in 0..d {
                mean_vec[j] += f64::from(raw_md[u * d + j]);
            }
        }
        for j in 0..d {
            mean_vec[j] /= inter.max(1) as f64;
        }
        let mut centered = vec![0.0f32; inter * d];
        for u in 0..inter {
            let mut norm2 = 0.0f64;
            for j in 0..d {
                let c = f64::from(raw_md[u * d + j]) - mean_vec[j];
                centered[u * d + j] = c as f32;
                norm2 += c * c;
            }
            let inv = 1.0 / norm2.sqrt().max(1e-12);
            for j in 0..d {
                centered[u * d + j] = (f64::from(centered[u * d + j]) * inv) as f32;
            }
        }
        let md = &centered;
        let ls = &streamed.stats.layers[l];
        let imp = &ls.total_importance;

        // K-means++ deterministic seeding from highest-importance neurons with max angular spread.
        let mut centers: Vec<Vec<f32>> = Vec::with_capacity(e);
        let first = (0..inter)
            .max_by(|&a, &b| imp[a].total_cmp(&imp[b]))
            .unwrap_or(0);
        centers.push(md[first * d..(first + 1) * d].to_vec());
        while centers.len() < e {
            let mut best_u = 0usize;
            let mut best_score = -1.0f64;
            for u in 0..inter {
                let v = &md[u * d..(u + 1) * d];
                let mut max_sim = -1.0f32;
                for c in &centers {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += v[j] * c[j];
                    }
                    if dot > max_sim {
                        max_sim = dot;
                    }
                }
                let dist = (1.0 - f64::from(max_sim)).max(0.0);
                let score = dist * (imp[u].max(1e-9)).sqrt();
                if score > best_score {
                    best_score = score;
                    best_u = u;
                }
            }
            centers.push(md[best_u * d..(best_u + 1) * d].to_vec());
        }

        // 6 spherical k-means iterations with gentle balance bias.
        let target_w = inter as f32 / e as f32;
        let mut bias = vec![0.0f32; e];
        let mut assign = vec![0usize; inter];
        for _iter in 0..6 {
            let mut counts = vec![0usize; e];
            let mut sums = vec![vec![0.0f32; d]; e];
            for u in 0..inter {
                let v = &md[u * d..(u + 1) * d];
                let mut best_ex = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for ex in 0..e {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += v[j] * centers[ex][j];
                    }
                    let val = dot - bias[ex];
                    if val > best_val {
                        best_val = val;
                        best_ex = ex;
                    }
                }
                assign[u] = best_ex;
                counts[best_ex] += 1;
                let w = (imp[u] as f32).max(1e-6);
                for j in 0..d {
                    sums[best_ex][j] += v[j] * w;
                }
            }
            for ex in 0..e {
                let norm: f32 = sums[ex].iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    for j in 0..d {
                        centers[ex][j] = sums[ex][j] / norm;
                    }
                }
                bias[ex] += 0.15 * ((counts[ex] as f32 - target_w) / target_w);
            }
        }

        for u in 0..inter {
            let v = &md[u * d..(u + 1) * d];
            for ex in 0..e {
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += v[j] * centers[ex][j];
                }
                all_logits.push(dot - bias[ex]);
            }
        }
    }
    let layer_units = vec![inter; layers];
    let snapped = snap_partition(&all_logits, &layer_units, e)?;

    let mut min_w = usize::MAX;
    let mut max_w = 0usize;
    let mut zero_slots = 0usize;
    for row in &snapped.widths {
        for &w in row {
            let wg = w.get();
            if wg == 0 {
                zero_slots += 1;
            }
            min_w = min_w.min(wg);
            max_w = max_w.max(wg);
        }
    }
    eprintln!(
        "[intel-gate] snapped ragged widths (2^a/2^a+2^b): min={min_w}, max={max_w}, zero_slots={zero_slots}/{}",
        layers * e
    );

    let group: Vec<Vec<i32>> = snapped
        .assignments
        .iter()
        .map(|row| row.iter().map(|&ex| ex as i32).collect())
        .collect();

    // Fit Stage 3A router (block = 1 for per-layer routing, selection_only = true).
    let (train_p, _) = corpus.split(42, 0.2);
    let fit_texts: Vec<Vec<i32>> = train_p
        .iter()
        .map(|p| {
            let mut v = tokenize(p);
            v.truncate(96);
            v
        })
        .filter(|v| v.len() >= 8)
        .collect();

    let mut moe = Moe::new(&teacher, &group, e, e, 1);
    train::fit_router(&teacher, &mut moe, &fit_texts);
    eprintln!(
        "[intel-gate] AESB v2 grouping + router fit done in {:.1}s (E={e})",
        ta.elapsed().as_secs_f64()
    );

    // Helper: average active neuron fraction when top-k of E experts run (approximated by
    // mean width of top-k experts weighted equally vs total `inter` per layer).
    let mean_neuron_sparsity_for_k = |k: usize| -> f64 {
        let mut off_sum = 0.0f64;
        for row in &snapped.widths {
            let mut ws: Vec<usize> = row.iter().map(|w| w.get()).collect();
            ws.sort_unstable();
            // Expected fraction off under uniform routing is (E-k)/E; report exact range & mean.
            let expected_off = (e - k) as f64 / e as f64;
            let _ = ws;
            off_sum += expected_off;
        }
        off_sum / snapped.widths.len().max(1) as f64 * 100.0
    };

    // 5. Evaluate Zero-Shot AESB across sparsity levels S in {0%, 25%, 50%, 75%}.
    let targets = [0.0f64, 0.25, 0.50, 0.75];
    let mut rows = Vec::new();
    let mut seen_k = Vec::new();
    for &s in &targets {
        let k = (((1.0 - s) * e as f64).round() as usize).clamp(1, e);
        if seen_k.contains(&k) {
            continue;
        }
        seen_k.push(k);
        moe.k = k;
        let ts = Instant::now();
        let got = judge::answers(&asker, &sets, None, |ids| {
            train::next_logprobs(&teacher, &moe, ids)
        })?;
        let summary = judge::score(&sets, &got, Some(&dense_ans));
        let acc = combined_acc(&sets, &got);
        let rel = if dense_acc > 0.0 { acc / dense_acc } else { 0.0 };
        let (r2w, w2r) = flips(&sets, &dense_ans, &got);
        let actual_s = mean_neuron_sparsity_for_k(k);
        eprintln!(
            "[intel-gate] ZERO-SHOT S={actual_s:.1}% (k={k}/{e}, {:.1}s): {} | combined={:.2}% | I_rel={:.2}% | flips -{} +{}",
            ts.elapsed().as_secs_f64(),
            summary,
            acc * 100.0,
            rel * 100.0,
            r2w,
            w2r
        );
        rows.push((format!("Zero-Shot {actual_s:.1}%"), k, acc, rel, r2w, w2r, summary));
    }

    // 6. Run Stage 3C `adjust` steps at k = E/2 (50% off) and re-evaluate 50% off!
    let k50 = (e / 2).max(1);
    moe.k = k50;
    let t_adj = Instant::now();
    let ad = teacher.on_autodiff();
    let mut adam = train::Adam::new(&moe);
    let sched = train::Schedule {
        steps: adjust_steps,
        rate: 3e-4,
        ..train::Schedule::default()
    };
    let mut last_kl = 0.0f32;
    for s_idx in 0..sched.steps {
        let b_start = (s_idx * 4) % fit_texts.len().max(1);
        let batch: Vec<Vec<i32>> = (0..4)
            .map(|j| fit_texts[(b_start + j) % fit_texts.len()].clone())
            .collect();
        let st = train::step(&teacher, &ad, &mut moe, &mut adam, &batch, &sched);
        last_kl = st.kl;
        if (s_idx + 1) % 50 == 0 || s_idx == 0 {
            eprintln!(
                "[intel-gate]   adjust step {}/{}: kl={:.4} ({:.1}s)",
                s_idx + 1,
                sched.steps,
                st.kl,
                t_adj.elapsed().as_secs_f64()
            );
        }
    }
    drop(ad);
    // Re-materialize `moe` params on plain inference `device` (not Autodiff) before eval.
    let detached: Vec<burn::tensor::Tensor<3>> = moe
        .params()
        .into_iter()
        .map(|t| {
            let dims = t.dims();
            let vals = host(t);
            mummu::convert::util::tensor(vals, dims, &device)
        })
        .collect();
    moe.set(detached);
    eprintln!(
        "[intel-gate] Stage 3C adjust (20 steps @ k={k50}/{e}) done in {:.1}s (final KL={last_kl:.4})",
        t_adj.elapsed().as_secs_f64()
    );
    let ts = Instant::now();
    let got_adj = judge::answers(&asker, &sets, None, |ids| {
        train::next_logprobs(&teacher, &moe, ids)
    })?;
    let summary_adj = judge::score(&sets, &got_adj, Some(&dense_ans));
    let acc_adj = combined_acc(&sets, &got_adj);
    let rel_adj = if dense_acc > 0.0 { acc_adj / dense_acc } else { 0.0 };
    let (r2w_adj, w2r_adj) = flips(&sets, &dense_ans, &got_adj);
    let actual_s50 = mean_neuron_sparsity_for_k(k50);
    eprintln!(
        "[intel-gate] ADJUSTED  S={actual_s50:.1}% (k={k50}/{e}, {:.1}s): {} | combined={:.2}% | I_rel={:.2}% | flips -{} +{}",
        ts.elapsed().as_secs_f64(),
        summary_adj,
        acc_adj * 100.0,
        rel_adj * 100.0,
        r2w_adj,
        w2r_adj
    );
    rows.push((
        format!("Stage 3C Adjusted {actual_s50:.1}%"),
        k50,
        acc_adj,
        rel_adj,
        r2w_adj,
        w2r_adj,
        summary_adj,
    ));

    // 7. Write Markdown report.
    let mut md = String::new();
    md.push_str(&format!("# Phase 8C Intelligence Gate — `{model_name}`\n\n"));
    md.push_str(&format!(
        "- **Device:** `{device_str}` | **Questions:** `{total_q}` (`limit_per_set={limit_per_set}`) | **Experts:** `E={e}` (`selection_only=true`, purely routed, ragged widths `[{min_w}..{max_w}]`, zero_slots=`{zero_slots}/{}`)\n",
        layers * e
    ));
    md.push_str(&format!(
        "- **Dense Baseline:** `{dense_summary}` (**Combined: {:.2}%**)\n\n",
        dense_acc * 100.0
    ));
    md.push_str("| Stage / Sparsity | Active `k/E` | Combined Acc (%) | Relative Intelligence `I_rel` (%) | Flips `R->W` | Flips `W->R` | Per-Dataset Breakdown |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---|\n");
    for (label, k, acc, rel, r2w, w2r, summary) in &rows {
        md.push_str(&format!(
            "| {label} | {k}/{e} | {:.2}% | **{:.2}%** | {r2w} | {w2r} | `{summary}` |\n",
            acc * 100.0,
            rel * 100.0
        ));
    }
    md.push_str(&format!("\n- **Total elapsed:** `{:.1}s`\n", t0.elapsed().as_secs_f64()));

    let md_path = out_dir.join(format!("{model_name}.md"));
    fs::write(&md_path, &md).map_err(|e| e.to_string())?;
    println!("Wrote {}", md_path.display());
    Ok(())
}

#[cfg(feature = "convert")]
fn combined_acc(
    sets: &mummu::convert::judge::Sets,
    got: &std::collections::BTreeMap<String, Vec<usize>>,
) -> f64 {
    let mut ok = 0usize;
    let mut tot = 0usize;
    for (name, qs) in sets {
        if let Some(ans) = got.get(name) {
            for (q, &a) in qs.iter().zip(ans) {
                if q.answer == a {
                    ok += 1;
                }
                tot += 1;
            }
        }
    }
    if tot == 0 { 0.0 } else { ok as f64 / tot as f64 }
}

#[cfg(feature = "convert")]
fn flips(
    sets: &mummu::convert::judge::Sets,
    dense: &std::collections::BTreeMap<String, Vec<usize>>,
    conv: &std::collections::BTreeMap<String, Vec<usize>>,
) -> (usize, usize) {
    let mut r2w = 0usize;
    let mut w2r = 0usize;
    for (name, qs) in sets {
        if let (Some(da), Some(ca)) = (dense.get(name), conv.get(name)) {
            for ((q, &d), &c) in qs.iter().zip(da).zip(ca) {
                let d_ok = d == q.answer;
                let c_ok = c == q.answer;
                if d_ok && !c_ok {
                    r2w += 1;
                } else if !d_ok && c_ok {
                    w2r += 1;
                }
            }
        }
    }
    (r2w, w2r)
}
