//! Planner introspection: the placement decision and the readiness checks,
//! as API a consumer UI renders (`plan` / `doctor`, colibri parity).
//!
//! [`plan`] reads a model's header — never its weights — and projects what
//! loading it would ask of each device: how many bytes are trunk (must be
//! resident where the model runs), how many are expert banks (the part
//! placement may keep on the host), the KV state at the trained context,
//! and a verdict per device with the reason. It is a projection, not the
//! decision: placement itself is raced and measured at load ([`crate::auto`],
//! [`crate::onboard::place`]), and a plan that says "fits" can still be
//! placed partly on the host because that timed faster. What a plan rules
//! out is the surprise — a model whose trunk alone exceeds every device,
//! named before a load is attempted.
//!
//! [`doctor`] is the preflight over the same facts: weights present, header
//! readable, model supported, hash verified when the caller knows the
//! expected one, VRAM/RAM headroom against the plan, `SHADER_F16`, and the
//! largest tensor against each adapter's buffer bound. Every check carries
//! a [`CheckKind`] so a UI can group and icon them without parsing prose.

use std::path::{Path, PathBuf};

use crate::backend::{DeviceInventory, GpuAdapter};
use crate::gguf::GgufFile;
use crate::onboard::features::{Features, Kind};
use crate::vram::Memory;

/// Bytes held back from a card's free memory in projections, for the
/// desktop and for allocations that are not weights (activations, kernel
/// workspaces). KV state is projected separately and added on top.
pub const RESERVE_BYTES: u64 = 1 << 30;

/// What a model's header says, without loading a weight.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ModelFacts {
    pub path: PathBuf,
    pub architecture: Option<String>,
    /// Trunk layers, when the header's features read cleanly.
    pub layers: Option<usize>,
    pub hidden: Option<usize>,
    pub vocab: Option<usize>,
    pub tensors: usize,
    /// Every tensor's payload bytes, as stored.
    pub weight_bytes: u64,
    /// Expert-bank bytes: the part placement may keep on the host.
    pub expert_bytes: u64,
    /// Everything else — token table, trunk matrices, head, norms. This
    /// must be resident wherever the model runs.
    pub trunk_bytes: u64,
    /// KV state at the trained context, f16 keys and values, when the
    /// header states the geometry.
    pub kv_bytes: Option<u64>,
    pub context: Option<u64>,
    /// The largest single tensor, against adapters' buffer bounds.
    pub largest_tensor: Option<(String, u64)>,
    /// Stored types by bytes, largest first: `(type, bytes)`.
    pub types: Vec<(String, u64)>,
    /// Why the features did not read, when they did not — the same refusal
    /// a load would give.
    pub unsupported: Option<String>,
}

/// How one device stands against a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Trunk, experts and KV all fit the budget.
    Fits,
    /// The trunk and KV fit; expert banks stay (partly) on the host.
    ExpertsOnHost,
    /// The trunk and KV alone exceed the budget.
    TooBig,
    /// The device will not say its capacity, so no verdict is honest.
    Unknown,
}

/// One device's line in a [`Plan`].
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DevicePlan {
    pub name: String,
    /// `Vulkan`, `Dx12`, `Metal`, `Cpu`, …
    pub backend: String,
    pub shader_f16: bool,
    /// Capacity the projection is against: free VRAM where the driver
    /// says, else dedicated VRAM, else total RAM for the host.
    pub budget_bytes: Option<u64>,
    /// Trunk + KV + reserve: what must be resident.
    pub resident_bytes: u64,
    /// Resident + every expert bank.
    pub whole_bytes: u64,
    pub verdict: Verdict,
    /// The reason, in one line, for a UI to show verbatim.
    pub why: String,
}

/// The placement projection for one model on this machine.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Plan {
    pub model: ModelFacts,
    pub devices: Vec<DevicePlan>,
    /// The device a load would try first: the first GPU that fits, else
    /// the first that holds the trunk, else the host.
    pub chosen: Option<String>,
}

fn meta_u64(f: &GgufFile, arch: &str, key: &str) -> Option<u64> {
    f.get(&format!("{arch}.{key}")).and_then(crate::gguf::GgufValue::as_u64)
}

/// The facts of an open header. Expert bytes come from the features'
/// tensor kinds where they read; a header whose features refuse falls
/// back to the bank naming every converter writes (`*_exps*`), so the
/// projection still separates trunk from experts.
fn facts(path: &Path, f: &GgufFile) -> ModelFacts {
    let arch = f.architecture().map(str::to_owned);
    let features = Features::of(f);
    let banks: std::collections::HashSet<String> = match &features {
        Ok(x) => x.tensors().into_iter().filter(|w| w.kind == Kind::Bank).map(|w| w.name).collect(),
        Err(_) => f.tensors.iter().filter(|t| t.name.contains("_exps")).map(|t| t.name.clone()).collect(),
    };
    let (mut weight, mut expert) = (0u64, 0u64);
    let mut largest: Option<(String, u64)> = None;
    let mut types: Vec<(String, u64)> = Vec::new();
    for t in &f.tensors {
        let bytes = t.byte_len();
        weight += bytes;
        if banks.contains(&t.name) {
            expert += bytes;
        }
        if largest.as_ref().is_none_or(|(_, b)| bytes > *b) {
            largest = Some((t.name.clone(), bytes));
        }
        let name = t.dtype.canonical_name().to_owned();
        match types.iter_mut().find(|(n, _)| *n == name) {
            Some((_, b)) => *b += bytes,
            None => types.push((name, bytes)),
        }
    }
    types.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
    let (context, kv_bytes) = match &arch {
        Some(a) => {
            let context = meta_u64(f, a, "context_length");
            let kv = (|| {
                let layers = meta_u64(f, a, "block_count")?;
                let heads = meta_u64(f, a, "attention.head_count_kv").or_else(|| meta_u64(f, a, "attention.head_count"))?;
                let dim = meta_u64(f, a, "attention.key_length").or_else(|| {
                    let hidden = meta_u64(f, a, "embedding_length")?;
                    let q = meta_u64(f, a, "attention.head_count")?;
                    (q > 0).then(|| hidden / q)
                })?;
                // Keys and values, f16, every layer, the whole context.
                Some(layers.checked_mul(heads)?.checked_mul(dim)?.checked_mul(context?)?.checked_mul(4)?)
            })();
            (context, kv)
        }
        None => (None, None),
    };
    let (layers, hidden, vocab, unsupported) = match &features {
        Ok(x) => (Some(x.layers.len()), Some(x.hidden), Some(x.vocab), None),
        Err(e) => (None, None, None, Some(e.clone())),
    };
    ModelFacts {
        path: path.to_path_buf(),
        architecture: arch,
        layers,
        hidden,
        vocab,
        tensors: f.tensors.len(),
        weight_bytes: weight,
        expert_bytes: expert,
        trunk_bytes: weight - expert,
        kv_bytes,
        context,
        largest_tensor: largest,
        types,
        unsupported,
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn judge(name: &str, backend: &str, shader_f16: bool, budget: Option<u64>, facts: &ModelFacts) -> DevicePlan {
    let resident = facts.trunk_bytes + facts.kv_bytes.unwrap_or(0) + RESERVE_BYTES;
    let whole = resident + facts.expert_bytes;
    let (verdict, why) = match budget {
        None => (Verdict::Unknown, format!("{name} will not say its capacity; the trunk needs {}", gib(resident))),
        Some(b) if whole <= b => (Verdict::Fits, format!("whole model {} within {}", gib(whole), gib(b))),
        Some(b) if resident <= b => (
            Verdict::ExpertsOnHost,
            format!("trunk {} fits {}; {} of experts stay on the host", gib(resident), gib(b), gib(facts.expert_bytes)),
        ),
        Some(b) => (Verdict::TooBig, format!("trunk alone {} exceeds {}", gib(resident), gib(b))),
    };
    DevicePlan { name: name.to_owned(), backend: backend.to_owned(), shader_f16, budget_bytes: budget, resident_bytes: resident, whole_bytes: whole, verdict, why }
}

/// Project `facts` onto an inventory. `vram` is the primary card's live
/// memory where the driver says; it sharpens the first GPU's budget from
/// dedicated capacity to what is actually free.
#[must_use]
pub fn project(facts: &ModelFacts, inventory: &DeviceInventory, vram: Option<Memory>) -> Plan {
    let mut devices: Vec<DevicePlan> = inventory
        .gpus
        .iter()
        .enumerate()
        .map(|(i, g): (usize, &GpuAdapter)| {
            let budget = if i == 0 { vram.map(|m| m.free).or(g.vram_bytes) } else { g.vram_bytes };
            judge(&g.name, &format!("{:?}", g.backend), g.shader_f16, budget, facts)
        })
        .collect();
    devices.push(judge("CPU", "Cpu", false, inventory.cpu.total_ram_bytes, facts));
    let chosen = devices
        .iter()
        .find(|d| d.verdict == Verdict::Fits)
        .or_else(|| devices.iter().find(|d| d.verdict == Verdict::ExpertsOnHost))
        .or_else(|| devices.last())
        .map(|d| d.name.clone());
    Plan { model: facts.clone(), devices, chosen }
}

/// Open a model's header: a GGUF file (a split set by any shard) or a
/// checkpoint directory.
fn header(path: &Path) -> Result<GgufFile, String> {
    if path.is_dir() {
        crate::onboard::hf::open(path, true).map_err(|e| e.to_string())
    } else {
        GgufFile::open_sharded(path).map_err(|e| e.to_string())
    }
}

/// The plan for the model at `path` on this machine, from its header alone.
///
/// # Errors
/// The header does not read; the message is the loader's own.
pub fn plan(path: &Path) -> Result<Plan, String> {
    let f = header(path)?;
    Ok(project(&facts(path, &f), crate::backend::inventory(), crate::vram::memory()))
}

/// What a doctor check is about, for a UI to group by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckKind {
    WeightsPresent,
    HeaderReadable,
    SupportedModel,
    HashVerified,
    VramHeadroom,
    RamHeadroom,
    ShaderF16,
    LargestTensor,
}

/// How one check came out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
    Skipped,
}

/// One readiness check.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Check {
    pub kind: CheckKind,
    pub status: CheckStatus,
    pub detail: String,
}

/// The preflight for one model: every check, and the plan they read.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Doctor {
    pub checks: Vec<Check>,
    /// No check failed. Warnings do not block a load.
    pub ready: bool,
    pub plan: Option<Plan>,
}

fn check(kind: CheckKind, status: CheckStatus, detail: String) -> Check {
    Check { kind, status, detail }
}

/// The readiness checks for the model at `path`. `expected_sha256` is the
/// hash the caller announced (a Hub LFS etag, a release manifest); without
/// one the hash check is skipped, never silently passed. Hashing reads
/// every weight byte — the one check that is not header-only — so it runs
/// only when an expected hash is given.
#[must_use]
pub fn doctor(path: &Path, expected_sha256: Option<&str>) -> Doctor {
    let mut checks = Vec::new();
    if !path.exists() {
        checks.push(check(CheckKind::WeightsPresent, CheckStatus::Fail, format!("{} is not there", path.display())));
        return Doctor { checks, ready: false, plan: None };
    }
    checks.push(check(CheckKind::WeightsPresent, CheckStatus::Pass, format!("{} is present", path.display())));
    let f = match header(path) {
        Ok(f) => {
            checks.push(check(CheckKind::HeaderReadable, CheckStatus::Pass, format!("{} tensors in the header", f.tensors.len())));
            f
        }
        Err(e) => {
            checks.push(check(CheckKind::HeaderReadable, CheckStatus::Fail, e));
            return Doctor { checks, ready: false, plan: None };
        }
    };
    let facts = facts(path, &f);
    match &facts.unsupported {
        None => checks.push(check(
            CheckKind::SupportedModel,
            CheckStatus::Pass,
            format!("{} layers of {}", facts.layers.unwrap_or(0), facts.architecture.as_deref().unwrap_or("unknown")),
        )),
        Some(e) => checks.push(check(CheckKind::SupportedModel, CheckStatus::Fail, e.clone())),
    }
    match expected_sha256 {
        None => checks.push(check(CheckKind::HashVerified, CheckStatus::Skipped, "no expected hash given".into())),
        Some(expected) if path.is_dir() => checks.push(check(
            CheckKind::HashVerified,
            CheckStatus::Skipped,
            "a checkpoint directory hashes per file; give the file".into(),
        )),
        Some(expected) => match crate::hub::sha256_hex_of_file(path) {
            Ok(got) if got.eq_ignore_ascii_case(expected) => {
                checks.push(check(CheckKind::HashVerified, CheckStatus::Pass, "sha256 matches".into()));
            }
            Ok(got) => checks.push(check(
                CheckKind::HashVerified,
                CheckStatus::Fail,
                format!("sha256 mismatch — expected {expected}, computed {got}"),
            )),
            Err(e) => checks.push(check(CheckKind::HashVerified, CheckStatus::Fail, e.to_string())),
        },
    }
    let inventory = crate::backend::inventory();
    let plan = project(&facts, inventory, crate::vram::memory());
    let gpu = plan.devices.iter().find(|d| d.backend != "Cpu");
    match gpu {
        None => checks.push(check(CheckKind::VramHeadroom, CheckStatus::Warn, "no GPU; the host carries the model".into())),
        Some(d) => {
            let (status, detail) = match d.verdict {
                Verdict::Fits | Verdict::ExpertsOnHost => (CheckStatus::Pass, d.why.clone()),
                Verdict::TooBig => (CheckStatus::Warn, format!("{}; the host may still carry it", d.why)),
                Verdict::Unknown => (CheckStatus::Warn, d.why.clone()),
            };
            checks.push(check(CheckKind::VramHeadroom, status, detail));
        }
    }
    if let Some(host) = plan.devices.iter().find(|d| d.backend == "Cpu") {
        let (status, detail) = match host.verdict {
            Verdict::Fits | Verdict::ExpertsOnHost => (CheckStatus::Pass, host.why.clone()),
            Verdict::TooBig => (CheckStatus::Fail, host.why.clone()),
            Verdict::Unknown => (CheckStatus::Warn, host.why.clone()),
        };
        checks.push(check(CheckKind::RamHeadroom, status, detail));
    }
    if inventory.has_gpu() {
        let (status, detail) = if inventory.any_shader_f16() {
            (CheckStatus::Pass, "an adapter advertises SHADER_F16".into())
        } else {
            (CheckStatus::Warn, "no adapter advertises SHADER_F16; f16 runs widened".into())
        };
        checks.push(check(CheckKind::ShaderF16, status, detail));
    }
    if let Some((name, bytes)) = &facts.largest_tensor {
        let over: Vec<&str> = inventory.gpus.iter().filter(|g| *bytes > g.max_buffer_bytes).map(|g| g.name.as_str()).collect();
        let (status, detail) = if over.is_empty() {
            (CheckStatus::Pass, format!("largest tensor {name} ({}) within every buffer bound", gib(*bytes)))
        } else {
            (CheckStatus::Warn, format!("largest tensor {name} ({}) exceeds the buffer bound of {}", gib(*bytes), over.join(", ")))
        };
        checks.push(check(CheckKind::LargestTensor, status, detail));
    }
    let ready = checks.iter().all(|c| c.status != CheckStatus::Fail);
    Doctor { checks, ready, plan: Some(plan) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuInfo;

    fn facts(trunk: u64, expert: u64) -> ModelFacts {
        ModelFacts {
            path: PathBuf::from("model.gguf"),
            architecture: Some("qwen3moe".into()),
            layers: Some(48),
            hidden: Some(2048),
            vocab: Some(151_936),
            tensors: 100,
            weight_bytes: trunk + expert,
            expert_bytes: expert,
            trunk_bytes: trunk,
            kv_bytes: Some(1 << 30),
            context: Some(32_768),
            largest_tensor: Some(("blk.0.ffn_gate_exps.weight".into(), expert / 48)),
            types: vec![("Q4_K".into(), trunk + expert)],
            unsupported: None,
        }
    }

    fn inventory(vram: Option<u64>, ram: Option<u64>) -> DeviceInventory {
        DeviceInventory {
            gpus: vec![GpuAdapter {
                name: "Card".into(),
                backend: wgpu::Backend::Vulkan,
                device_type: wgpu::DeviceType::DiscreteGpu,
                shader_f16: true,
                max_buffer_bytes: 4 << 30,
                vram_bytes: vram,
            }],
            cpu: CpuInfo { logical_cores: 16, total_ram_bytes: ram },
        }
    }

    #[test]
    fn verdicts_follow_the_trunk_expert_split() {
        let gib = 1u64 << 30;
        // Trunk 4 + KV 1 + reserve 1 = 6 resident; experts 20.
        let f = facts(4 * gib, 20 * gib);
        let fits = project(&f, &inventory(Some(32 * gib), Some(64 * gib)), None);
        assert_eq!(fits.devices[0].verdict, Verdict::Fits);
        assert_eq!(fits.chosen.as_deref(), Some("Card"));
        let offload = project(&f, &inventory(Some(16 * gib), Some(64 * gib)), None);
        assert_eq!(offload.devices[0].verdict, Verdict::ExpertsOnHost);
        assert!(offload.devices[0].why.contains("stay on the host"));
        let too_big = project(&f, &inventory(Some(4 * gib), Some(64 * gib)), None);
        assert_eq!(too_big.devices[0].verdict, Verdict::TooBig);
        assert_eq!(too_big.chosen.as_deref(), Some("CPU"), "the host is the fallback");
        let unknown = project(&f, &inventory(None, None), None);
        assert_eq!(unknown.devices[0].verdict, Verdict::Unknown);
        assert_eq!(unknown.devices[1].verdict, Verdict::Unknown);
    }

    #[test]
    fn live_free_vram_sharpens_the_first_card() {
        let gib = 1u64 << 30;
        let f = facts(4 * gib, 20 * gib);
        let busy = Memory { total: 32 * gib, used: 24 * gib, free: 8 * gib };
        let p = project(&f, &inventory(Some(32 * gib), Some(64 * gib)), Some(busy));
        assert_eq!(p.devices[0].budget_bytes, Some(8 * gib));
        assert_eq!(p.devices[0].verdict, Verdict::ExpertsOnHost, "free memory, not capacity, decides");
    }

    #[test]
    fn doctor_names_a_missing_model_and_stops() {
        let d = doctor(Path::new("/nonexistent/model.gguf"), None);
        assert!(!d.ready);
        assert_eq!(d.checks.len(), 1);
        assert_eq!(d.checks[0].kind, CheckKind::WeightsPresent);
        assert_eq!(d.checks[0].status, CheckStatus::Fail);
        assert!(d.plan.is_none());
    }

    #[test]
    fn doctor_fails_an_unreadable_header() {
        let dir = std::env::temp_dir().join("mummu-plan-doctor-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("not-a-model.gguf");
        std::fs::write(&path, b"hello").unwrap();
        let d = doctor(&path, None);
        assert!(!d.ready);
        assert!(d.checks.iter().any(|c| c.kind == CheckKind::HeaderReadable && c.status == CheckStatus::Fail));
        let _ = std::fs::remove_file(&path);
    }
}
