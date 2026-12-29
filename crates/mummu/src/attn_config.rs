//! Attention-shaping configuration a checkpoint may declare: **`RoPE`
//! frequency scaling** (`rope_scaling`: linear, llama3 and yarn become factors
//! on the shared rotary table, [`crate::nn::Rope`]; dynamic and longrope
//! become a [`crate::nn::Stretch`] settled per table length; any other mode
//! is refused by name) and **sliding-window attention** (`sliding_window`), which no
//! block does: [`crate::nn::causal_mask`] is a full causal mask, so an
//! *enabled* window is refused. Passed over, either would load clean, pass
//! short prompts and degrade only far out in the context, where nothing looks.
//!
//! The trap this module exists to not fall into: **`sliding_window` being
//! present does not mean it is on**. Every Qwen2.5 checkpoint ships
//! `"sliding_window": 32768` together with `"use_sliding_window": false` — the
//! window is inert, and rejecting on the field's presence would refuse two
//! models Mummu has parity-verified for a month. Each family therefore decides
//! *enabled* by its own convention and passes the answer here; see
//! [`check_sliding_window`].

use crate::gguf::{GgufFile, GgufValue};
use crate::nn::Stretch;

/// The `rope_scaling` object of an HF `config.json`, in both spellings that
/// appear in the wild: transformers ≥ 4.38 writes `rope_type`, older
/// checkpoints write `type`, and some carry both.
///
/// Deliberately lenient about the *payload* (`factor` and friends stay
/// `Option`) and strict about the *mode*: an unknown mode must be refused, and
/// refusing it does not require understanding its parameters.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct RopeScaling {
    /// transformers ≥ 4.38 spelling.
    #[serde(default)]
    pub rope_type: Option<String>,
    /// Pre-4.38 spelling. Kept separate rather than aliased so a checkpoint
    /// carrying both disagreeing values is visible instead of arbitrated.
    #[serde(default, rename = "type")]
    pub legacy_type: Option<String>,
    /// Context-extension factor.
    #[serde(default)]
    pub factor: Option<f64>,
    /// The context length the checkpoint was trained at, before scaling.
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    /// Everything else the object carries. Kept, not discarded, because the
    /// *shape* of the leftovers is load-bearing: transformers lets a
    /// Gemma-3-style config nest one `RoPE` object **per layer type**
    /// (`{"full_attention": {…}, "sliding_attention": {…}}`), and a nested map
    /// deserializes into this struct with every named field absent — which
    /// would read as "plain rotary" and sail through [`Self::check`]. Seeing
    /// the nested objects is what lets that be refused instead.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// The spellings that mean "no scaling — plain rotary". `default` is what
/// transformers writes for an unscaled `rope_parameters`; `none`/`null` show
/// up in hand-written and converted configs.
const PLAIN_ROPE_TYPES: [&str; 3] = ["default", "none", "null"];

impl RopeScaling {
    /// The declared mode, lowercased, or `"default"` when the object names
    /// none. Both spellings are consulted; `rope_type` wins when they agree in
    /// meaning, and a disagreement is reported by [`Self::factors`] rather than
    /// silently resolved.
    #[must_use]
    pub fn kind(&self) -> String {
        self.rope_type
            .as_deref()
            .or(self.legacy_type.as_deref())
            .unwrap_or("default")
            .trim()
            .to_ascii_lowercase()
    }

    /// Is this object just "plain rotary, no scaling"?
    #[must_use]
    pub fn is_plain(&self) -> bool {
        let k = self.kind();
        PLAIN_ROPE_TYPES.contains(&k.as_str())
    }

    /// Refuse what cannot be honored, without needing the rotated width:
    /// a per-layer-type map, two disagreeing spellings, a factor with no
    /// mode, an unimplemented mode, a mode missing what it needs, or a field
    /// nothing here computes.
    ///
    /// # Errors
    ///
    /// A message naming `whose` and the offending mode or field.
    pub fn check(&self, whose: &str) -> Result<(), String> {
        debug_assert!(!whose.is_empty(), "check: `whose` must name a source");
        // A per-layer-type map (Gemma 3 and friends) names no mode of its own,
        // so it would otherwise read as plain. Refuse on the nesting itself —
        // whatever the sub-objects say, per-layer RoPE is not implemented.
        let nested: Vec<&str> = self
            .extra
            .iter()
            .filter(|(_, v)| v.is_object())
            .map(|(k, _)| k.as_str())
            .collect();
        if !nested.is_empty() {
            return Err(format!(
                "{whose}: rope_scaling nests a RoPE object per layer type ({}) — Mummu computes one rotary table for every layer, so a per-layer-type map cannot be honored",
                nested.join(", ")
            ));
        }
        // Both spellings present and disagreeing: neither is safe to believe.
        if let (Some(new), Some(old)) = (self.rope_type.as_deref(), self.legacy_type.as_deref())
            && !new.trim().eq_ignore_ascii_case(old.trim())
        {
            return Err(format!(
                "{whose}: rope_scaling names two different modes — rope_type '{new}' vs type \
                 '{old}'; refusing rather than guessing which one the weights were trained with"
            ));
        }
        let kind = self.kind();
        let whole = self.factor.unwrap_or(1.0);
        if self.is_plain() {
            // A factor without a mode would be passed over.
            return if (whole - 1.0).abs() < 1e-9 { Ok(()) } else { Err(format!("{whose}: rope_scaling has a factor of {whole} and no mode")) };
        }
        if !["linear", "llama3", "yarn", "dynamic", "longrope"].contains(&kind.as_str()) {
            return Err(format!("{whose}: rope_scaling mode '{kind}' is not implemented (linear, llama3, yarn, dynamic and longrope are)"));
        }
        // LongRoPE's divisors are its factor arrays; its `factor` is carried
        // by checkpoints but computes nothing, so it is not required.
        if kind != "longrope" && (self.factor.is_none() || !(whole.is_finite() && whole >= 1.0)) {
            return Err(format!("{whose}: rope_scaling mode '{kind}' with factor {:?}", self.factor));
        }
        if kind == "longrope" && self.factor.is_some_and(|f| !(f.is_finite() && f >= 1.0)) {
            return Err(format!("{whose}: rope_scaling mode 'longrope' with factor {:?}", self.factor));
        }
        const KNOWN: [&str; 17] = [
            "low_freq_factor", "high_freq_factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim", "yarn_log_multiplier", "attention_factor",
            "attn_factor", "finetuned", "truncate", "rope_theta", "partial_rotary_factor", "mrope_section", "short_factor", "long_factor",
            // Queries scaled by position; read where the rotation is built.
            "llama_4_scaling_beta",
        ];
        if let Some(k) = self.extra.keys().find(|k| !KNOWN.contains(&k.as_str())) {
            return Err(format!("{whose}: rope_scaling mode '{kind}' has a '{k}', which nothing here computes"));
        }
        if kind == "longrope" {
            for k in ["short_factor", "long_factor"] {
                let Some(v) = self.extra.get(k) else {
                    return Err(format!("{whose}: rope_scaling mode 'longrope' without a '{k}'"));
                };
                let ok = v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|x| x.as_f64().is_some_and(|f| f.is_finite() && f > 0.0)));
                if !ok {
                    return Err(format!("{whose}: rope_scaling mode 'longrope' with a '{k}' that is not a list of positive factors"));
                }
            }
        } else if let Some(k) = ["short_factor", "long_factor"].into_iter().find(|k| self.extra.contains_key(*k)) {
            return Err(format!("{whose}: rope_scaling mode '{kind}' has a '{k}', which nothing here computes"));
        }
        if kind != "linear" && self.original_max_position_embeddings.is_none_or(|n| n == 0) {
            return Err(format!("{whose}: rope_scaling mode '{kind}' without the context length it was trained at"));
        }
        Ok(())
    }

    /// What the declared mode does to the frequencies of `dim` rotated
    /// components at base `theta`: a divisor for each pair and a factor on
    /// the cosines and sines, or a [`Stretch`] when either depends on the
    /// sequence length. `None` when it changes nothing.
    ///
    /// `whose` labels the source in the message (`"qwen2 config.json"`,
    /// `"GGUF qwen2.rope.scaling.type"`) so a consumer knows which file to
    /// look at.
    ///
    /// # Errors
    ///
    /// As [`Self::check`], or a `longrope` factor list that is not one a pair.
    pub fn factors(&self, dim: usize, theta: f32, whose: &str) -> Result<Option<(Option<Vec<f32>>, f32, Option<Stretch>)>, String> {
        self.check(whose)?;
        if self.is_plain() {
            return Ok(None);
        }
        let kind = self.kind();
        let whole = self.factor.unwrap_or(1.0);
        let extra = |k: &str| self.extra.get(k).and_then(serde_json::Value::as_f64);
        let pairs = dim / 2;
        #[allow(clippy::cast_precision_loss)]
        let (trained, d, base) = (self.original_max_position_embeddings.map(|n| n as f64), dim as f64, f64::from(theta));
        let trained = || trained.filter(|&n| n > 0.0).ok_or_else(|| format!("{whose}: rope_scaling mode '{kind}' without the context length it was trained at"));
        let tau = std::f64::consts::TAU;
        let mut gain = 1.0;
        #[allow(clippy::cast_precision_loss)]
        let divide: Vec<f64> = match kind.as_str() {
            "linear" => vec![whole; pairs],
            // Slow pairs by the whole factor, fast ones not at all, those
            // between by how often they turn in the trained context.
            "llama3" => {
                let (trained, low, high) = (trained()?, extra("low_freq_factor").unwrap_or(1.0), extra("high_freq_factor").unwrap_or(4.0));
                let one = |k: usize| {
                    let turns = trained / (tau * base.powf(2.0 * k as f64 / d));
                    let kept = ((turns - low) / (high - low)).clamp(0.0, 1.0);
                    1.0 / (kept + (1.0 - kept) / whole)
                };
                (0..pairs).map(one).collect()
            }
            "yarn" => {
                let trained = trained()?;
                let at = |beta: f64| d * (trained / (beta * tau)).ln() / (2.0 * base.ln());
                let low = at(extra("beta_fast").unwrap_or(32.0)).floor().max(0.0);
                let high = at(extra("beta_slow").unwrap_or(1.0)).ceil().min(d - 1.0);
                let span = (high - low).max(0.001);
                let grown = |by: f64| if whole <= 1.0 { 1.0 } else { 0.1 * by * whole.ln() + 1.0 };
                gain = extra("attention_factor").unwrap_or_else(|| {
                    let all = extra("mscale_all_dim").or_else(|| extra("yarn_log_multiplier")).filter(|&m| m != 0.0);
                    all.map_or_else(|| grown(1.0), |all| grown(extra("mscale").unwrap_or(1.0)) / grown(all)) * extra("attn_factor").unwrap_or(1.0)
                });
                let one = |k: usize| {
                    let slow = ((k as f64 - low) / span).clamp(0.0, 1.0);
                    1.0 / ((1.0 - slow) + slow / whole)
                };
                (0..pairs).map(one).collect()
            }
            // Settled per table length, in `Stretch::at`.
            "dynamic" => {
                let trained = self.original_max_position_embeddings.filter(|&n| n > 0).ok_or_else(|| format!("{whose}: rope_scaling mode 'dynamic' without the context length it was trained at"))?;
                return Ok(Some((None, 1.0, Some(Stretch::Dynamic { factor: whole, trained }))));
            }
            _ => {
                let trained = self.original_max_position_embeddings.filter(|&n| n > 1).ok_or_else(|| format!("{whose}: rope_scaling mode 'longrope' without the context length it was trained at"))?;
                let list = |k: &str| -> Result<std::sync::Arc<[f32]>, String> {
                    let a = self.extra[k].as_array().expect("checked a list of positive factors");
                    if a.len() != pairs {
                        return Err(format!("{whose}: rope_scaling mode 'longrope' has {} '{k}' factors for {pairs} rotated pairs", a.len()));
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    Ok(a.iter().map(|x| x.as_f64().expect("checked positive") as f32).collect())
                };
                let stretch = Stretch::Long { short: list("short_factor")?, long: list("long_factor")?, trained, attention_factor: extra("attention_factor") };
                return Ok(Some((None, 1.0, Some(stretch))));
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        Ok(Some((Some(divide.into_iter().map(|v| v as f32).collect()), gain as f32, None)))
    }

    /// Every position divided by `factor`.
    #[must_use]
    pub fn linear(factor: f64) -> Self {
        Self { rope_type: Some("linear".into()), factor: Some(factor), ..Self::default() }
    }

    /// Read `<arch>.rope.scaling.*` out of a GGUF header. `None` when the
    /// header declares no scaling at all — llama.cpp omits the keys for an
    /// unscaled model rather than writing `"none"`.
    #[must_use]
    pub fn from_gguf(f: &GgufFile, arch: &str) -> Option<Self> {
        debug_assert!(!arch.is_empty(), "from_gguf: arch must be named");
        let ty = f
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(GgufValue::as_str)
            .map(str::to_owned);
        let factor = f
            .get(&format!("{arch}.rope.scaling.factor"))
            .and_then(GgufValue::as_f32)
            .map(f64::from);
        let original = f
            .get(&format!("{arch}.rope.scaling.original_context_length"))
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let prefix = format!("{arch}.rope.scaling.");
        // Scalars, and lists of them (`longrope`'s factor arrays).
        let number = |v: &GgufValue| match v {
            GgufValue::Array(items) => Some(serde_json::Value::Array(items.iter().filter_map(|i| i.as_f32().map(serde_json::Value::from)).collect())),
            _ => v.as_f32().map(serde_json::Value::from).or_else(|| v.as_u64().map(serde_json::Value::from)).or_else(|| v.as_bool().map(serde_json::Value::from)),
        };
        let extra: std::collections::BTreeMap<_, _> = f
            .metadata
            .iter()
            .filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?, v)))
            .filter(|(k, _)| !["type", "factor", "original_context_length"].contains(k))
            .map(|(k, v)| (k.to_owned(), number(v).unwrap_or_default()))
            .collect();
        if ty.is_none() && factor.is_none() && original.is_none() && extra.is_empty() {
            return None;
        }
        Some(Self {
            rope_type: ty,
            legacy_type: None,
            factor,
            original_max_position_embeddings: original,
            extra,
        })
    }
}

/// Refuse an **enabled** sliding window, naming the span.
///
/// `enabled` is the family's own answer, not a guess from `window.is_some()`:
/// Qwen2/Qwen3 gate their `sliding_window` behind `use_sliding_window` and
/// ship it `false`, while a Gemma-style config has no such flag and a present
/// window is live. Passing `enabled: false` with a `Some(window)` is the
/// normal, correct call for every Qwen checkpoint in the zoo.
///
/// A window at least as long as the trained context is also inert — it can
/// never clip a position the model is allowed to reach — so it is accepted
/// even when enabled, with `max_positions` supplying that ceiling.
///
/// # Errors
///
/// A message naming `whose` when the window is enabled and either zero or
/// shorter than `max_positions` (or `max_positions` is unknown), since the
/// full causal mask Mummu builds would then attend to keys the trained
/// model masks.
pub fn check_sliding_window(
    window: Option<usize>,
    enabled: bool,
    max_positions: Option<usize>,
    whose: &str,
) -> Result<(), String> {
    debug_assert!(!whose.is_empty(), "check_sliding_window: name a source");
    let Some(window) = window else {
        return Ok(());
    };
    if !enabled {
        return Ok(());
    }
    if window == 0 {
        return Err(format!(
            "{whose}: sliding_window is enabled but zero — no query could attend to any key"
        ));
    }
    // A window that spans the whole trained context masks nothing.
    if max_positions.is_some_and(|max| window >= max) {
        return Ok(());
    }
    Err(format!(
        "{whose}: sliding-window attention is enabled (window {window} tokens) but Mummu builds a \
         full causal mask — past {window} tokens this checkpoint would attend to keys the trained \
         model masks, and answer wrong without failing. Run it under {window} tokens of context, \
         or wait for windowed attention (ROADMAP P2)"
    ))
}

/// The sliding-window span a GGUF header declares
/// (`<arch>.attention.sliding_window`), if any.
///
/// llama.cpp writes the key only for architectures that use it, so `None`
/// means "full attention" — the same convention the `rope.scaling.*` keys
/// follow.
#[must_use]
pub fn sliding_window_from_gguf(f: &GgufFile, arch: &str) -> Option<usize> {
    debug_assert!(
        !arch.is_empty(),
        "sliding_window_from_gguf: arch must be named"
    );
    f.get(&format!("{arch}.attention.sliding_window"))
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&w| w > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> RopeScaling {
        serde_json::from_str(json).expect("rope_scaling parses")
    }

    #[test]
    fn absent_mode_reads_as_plain_and_passes() {
        let s = RopeScaling::default();
        assert_eq!(s.kind(), "default");
        assert!(s.is_plain());
        assert_eq!(s.factors(64, 1e4, "test"), Ok(None));
    }

    #[test]
    fn plain_spellings_all_pass() {
        for ty in ["default", "none", "NULL", " Default "] {
            let s = parse(&format!(r#"{{"rope_type": "{ty}"}}"#));
            assert!(s.is_plain(), "{ty} should read as plain");
            assert_eq!(s.factors(64, 1e4, "test"), Ok(None));
        }
    }

    /// Divisors as transformers' `_compute_*_parameters` give them.
    #[test]
    fn llama3_yarn_and_linear_give_a_divisor_for_each_pair() {
        let near = |got: &[f32], at: [usize; 4], want: [f32; 4]| {
            for (i, w) in at.into_iter().zip(want) {
                assert!((got[i] / w - 1.0).abs() < 1e-5, "pair {i}: {} for {w}", got[i]);
            }
        };
        let s = parse(r#"{"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}"#);
        let (Some(d), gain, None) = s.factors(128, 5e5, "test").unwrap().unwrap() else { panic!("fixed divisors") };
        near(&d, [20, 28, 30, 40], [1.000000, 1.000000, 1.553415, 8.000000]);
        assert!(d.len() == 64 && (gain - 1.0).abs() < 1e-9);

        let s = parse(r#"{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}"#);
        let (Some(d), gain, None) = s.factors(128, 1e6, "test").unwrap().unwrap() else { panic!("fixed divisors") };
        near(&d, [10, 30, 35, 60], [1.000000, 1.446809, 2.125000, 4.000000]);
        assert!((gain - 1.138629).abs() < 1e-5, "{gain}");
        // Said outright, or cancelled by the other scale.
        for more in [r#""attention_factor": 1.0"#, r#""mscale": 1.0, "mscale_all_dim": 1.0"#] {
            let s = parse(&format!(r#"{{"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, {more}}}"#));
            assert!((s.factors(128, 1e6, "test").unwrap().unwrap().1 - 1.0).abs() < 1e-6);
        }

        let (Some(d), _, None) = parse(r#"{"type": "linear", "factor": 2.0}"#).factors(8, 1e4, "test").unwrap().unwrap() else { panic!("fixed divisors") };
        assert_eq!(d, [2.0; 4]);
    }

    #[test]
    fn a_mode_without_what_it_needs_is_refused() {
        for (json, says) in [
            (r#"{"rope_type": "yarn", "factor": 4.0}"#, "trained"),
            (r#"{"rope_type": "yarn", "original_max_position_embeddings": 32768}"#, "factor"),
            (r#"{"rope_type": "linear", "factor": 2.0, "mystery": 1.0}"#, "mystery"),
            (r#"{"factor": 2.0}"#, "no mode"),
        ] {
            let e = parse(json).factors(64, 1e4, "qwen2 config.json").expect_err(json);
            assert!(e.contains(says) && e.contains("qwen2 config.json"), "{e}");
        }
    }

    #[test]
    fn the_legacy_type_spelling_is_read_too() {
        let s = parse(r#"{"type": "linear", "factor": 2.0}"#);
        assert_eq!(s.kind(), "linear");
        assert!(s.factors(64, 1e4, "test").unwrap().is_some());
    }

    #[test]
    fn other_modes_are_refused_by_name() {
        for ty in ["someone_invented_this"] {
            let s = parse(&format!(r#"{{"rope_type": "{ty}"}}"#));
            let err = s.factors(64, 1e4, "test").expect_err("must be refused");
            assert!(err.contains(ty), "message should name '{ty}': {err}");
        }
    }

    #[test]
    fn two_disagreeing_spellings_are_refused_rather_than_arbitrated() {
        let s = parse(r#"{"rope_type": "yarn", "type": "linear"}"#);
        let err = s.factors(64, 1e4, "test").expect_err("disagreement must be refused");
        assert!(err.contains("yarn") && err.contains("linear"), "{err}");
        // The same mode written twice is not a disagreement.
        let same = parse(r#"{"rope_type": "Linear", "type": "linear", "factor": 2.0}"#);
        assert!(same.factors(64, 1e4, "test").is_ok());
    }

    /// The hole this `extra` map exists to close: a Gemma-3-style per-layer
    /// map names no mode, so without the nesting check it would deserialize to
    /// an all-default struct and read as plain rotary.
    #[test]
    fn a_per_layer_type_rope_map_is_refused_rather_than_read_as_plain() {
        let s = parse(
            r#"{"full_attention": {"rope_type": "dynamic", "factor": 8.0},
                "sliding_attention": {"rope_type": "default"}}"#,
        );
        assert_eq!(s.rope_type, None, "the nested map names no top-level mode");
        let err = s
            .factors(64, 1e4, "gemma3 config.json")
            .expect_err("nesting must refuse");
        assert!(err.contains("full_attention"), "{err}");
        assert!(err.contains("sliding_attention"), "{err}");
    }

    /// Scalar extras (`YaRN`'s `beta_fast`, an `attention_factor`) are NOT
    /// nesting, and must not be mistaken for it — the mode still decides.
    #[test]
    fn scalar_extras_do_not_trip_the_nesting_check() {
        let s = parse(r#"{"rope_type": "default", "beta_fast": 32, "attention_factor": 1.0}"#);
        assert_eq!(s.factors(64, 1e4, "test"), Ok(None), "scalar extras are harmless");
        let yarn = parse(r#"{"rope_type": "yarn", "factor": 4.0, "beta_slow": 1, "original_max_position_embeddings": 2048}"#);
        assert!(yarn.factors(64, 1e4, "test").unwrap().is_some());
    }

    /// Dynamic and longrope come back as a stretch, settled per length
    /// (`Stretch::at` pins the arithmetic); what they need is refused by name.
    #[test]
    fn dynamic_and_longrope_become_a_stretch() {
        let s = parse(r#"{"rope_type": "dynamic", "factor": 2.0, "original_max_position_embeddings": 100}"#);
        let (None, gain, Some(Stretch::Dynamic { factor, trained })) = s.factors(4, 1e4, "test").unwrap().unwrap() else { panic!("a dynamic stretch") };
        assert_eq!((factor, trained), (2.0, 100));
        assert!((gain - 1.0).abs() < 1e-9);

        let s = parse(r#"{"rope_type": "longrope", "factor": 8.0, "original_max_position_embeddings": 100, "short_factor": [1.0, 2.0], "long_factor": [3.0, 4.0]}"#);
        let (None, _, Some(Stretch::Long { short, long, trained, attention_factor })) = s.factors(4, 1e4, "test").unwrap().unwrap() else { panic!("a longrope stretch") };
        assert_eq!(&*short, [1.0, 2.0]);
        assert_eq!(&*long, [3.0, 4.0]);
        assert_eq!((trained, attention_factor), (100, None));

        for (json, says) in [
            (r#"{"rope_type": "dynamic", "factor": 2.0}"#, "trained"),
            (r#"{"rope_type": "dynamic", "original_max_position_embeddings": 100}"#, "factor"),
            (r#"{"rope_type": "longrope", "original_max_position_embeddings": 100, "short_factor": [1.0]}"#, "long_factor"),
            (r#"{"rope_type": "longrope", "original_max_position_embeddings": 100, "short_factor": [1.0, -2.0], "long_factor": [3.0, 4.0]}"#, "short_factor"),
            (r#"{"rope_type": "linear", "factor": 2.0, "short_factor": [1.0]}"#, "short_factor"),
        ] {
            let e = parse(json).factors(4, 1e4, "test").expect_err(json);
            assert!(e.contains(says), "{e}");
        }
        // One factor a pair, or refused.
        let s = parse(r#"{"rope_type": "longrope", "original_max_position_embeddings": 100, "short_factor": [1.0], "long_factor": [3.0, 4.0]}"#);
        assert!(s.factors(4, 1e4, "test").unwrap_err().contains("short_factor"));
    }

    #[test]
    fn an_inert_window_loads_and_an_enabled_one_does_not() {
        // The Qwen2.5 shape: present, but `use_sliding_window: false`.
        assert!(check_sliding_window(Some(32768), false, Some(32768), "qwen2").is_ok());
        // Enabled and shorter than the trained context: refused, span named.
        let err = check_sliding_window(Some(4096), true, Some(131_072), "mistral")
            .expect_err("an enabled window must be refused");
        assert!(err.contains("4096"), "{err}");
        assert!(err.contains("mistral"), "{err}");
        // No window at all is the common case.
        assert!(check_sliding_window(None, true, Some(4096), "x").is_ok());
    }

    #[test]
    fn a_window_spanning_the_whole_context_masks_nothing() {
        assert!(check_sliding_window(Some(4096), true, Some(4096), "x").is_ok());
        assert!(check_sliding_window(Some(8192), true, Some(4096), "x").is_ok());
        assert!(check_sliding_window(Some(4095), true, Some(4096), "x").is_err());
        // Unknown ceiling: cannot prove it is inert, so it is refused.
        assert!(check_sliding_window(Some(4096), true, None, "x").is_err());
    }

    #[test]
    fn a_zero_window_is_refused_as_degenerate() {
        let err = check_sliding_window(Some(0), true, Some(4096), "x")
            .expect_err("a zero window is nonsense");
        assert!(err.contains("zero"), "{err}");
    }
}
