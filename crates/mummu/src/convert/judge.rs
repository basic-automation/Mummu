//! Judging a converted model by questions (never perplexity): multiple-choice
//! sets asked in the model's own chat turn, answered by the most likely
//! letter, compared with the right answer and with the whole model's answer.

use std::collections::BTreeMap;

use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::gguf::{GgufFile, GgufValue};

/// One multiple-choice question.
#[derive(Debug, Clone, Deserialize)]
pub struct Question {
    pub q: String,
    pub choices: Vec<String>,
    pub answer: usize,
}

/// Named sets of questions, in a fixed order.
pub type Sets = BTreeMap<String, Vec<Question>>;

/// Read `{"set": [{"q", "choices", "answer"}]}`.
///
/// # Errors
/// The file cannot be read or parsed.
pub fn read_sets(path: &std::path::Path) -> Result<Sets, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())
}

const LETTERS: [&str; 5] = ["A", "B", "C", "D", "E"];

/// The question as a user turn, ready for the model's answer.
#[must_use]
pub fn ask(q: &Question) -> String {
    let mut s = format!("Question: {}\n", q.q);
    for (l, c) in LETTERS.iter().zip(&q.choices) {
        s.push_str(&format!("{l}. {c}\n"));
    }
    s.push_str("Answer with the letter only.");
    s
}

/// Asking a model: its tokenizer, its start token and its chat turn.
pub struct Asker {
    tok: Tokenizer,
    bos: Option<u32>,
    arch: String,
    letters: Vec<u32>,
}

impl Asker {
    /// From the model file's own tokenizer.
    ///
    /// # Errors
    /// The tokenizer cannot be built, or a letter is not one token.
    pub fn new(f: &GgufFile) -> Result<Self, String> {
        let tok = crate::tokenizer::tokenizer_from_gguf(f)?;
        let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
        let bos = f.get("tokenizer.ggml.bos_token_id").and_then(|v| match v {
            GgufValue::U32(x) => Some(*x),
            GgufValue::I32(x) => u32::try_from(*x).ok(),
            _ => None,
        });
        let add_bos = f.get("tokenizer.ggml.add_bos_token").is_none_or(|v| matches!(v, GgufValue::Bool(true)));
        let mut a = Self { tok, bos: bos.filter(|_| add_bos), arch, letters: Vec::new() };
        for l in LETTERS {
            let ids = a.encode(l)?;
            if ids.len() != 1 {
                return Err(format!("letter {l} is {} tokens", ids.len()));
            }
            a.letters.push(ids[0]);
        }
        Ok(a)
    }

    /// Token ids of a text, nothing added.
    ///
    /// # Errors
    /// The tokenizer fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.tok.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    }

    /// The chat turn this family is trained on.
    #[must_use]
    pub fn turn(&self, user: &str) -> String {
        match self.arch.as_str() {
            a if a.starts_with("gemma") => format!("<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"),
            "lfm2" => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
            "qwen35" | "qwen3" => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            _ => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
        }
    }

    /// What ends the model's turn.
    #[must_use]
    pub fn end(&self) -> &'static str {
        if self.arch.starts_with("gemma") { "<end_of_turn>\n" } else { "<|im_end|>\n" }
    }

    /// The start token, if the family puts one before a text.
    #[must_use]
    pub const fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// Token ids of a question, start token first.
    ///
    /// # Errors
    /// The tokenizer fails.
    pub fn ids(&self, q: &Question) -> Result<Vec<i32>, String> {
        let mut v: Vec<i32> = self.bos.map(|b| b as i32).into_iter().collect();
        v.extend(self.encode(&self.turn(&ask(q)))?.into_iter().map(|i| i as i32));
        Ok(v)
    }

    /// The letter a model picks from its next-token log-probabilities.
    #[must_use]
    pub fn pick(&self, q: &Question, logprobs: &[f32]) -> usize {
        (0..q.choices.len()).max_by(|&a, &b| logprobs[self.letters[a] as usize].total_cmp(&logprobs[self.letters[b] as usize])).unwrap_or(0)
    }
}

/// Every set's answers from `model` (next-token log-probabilities of ids);
/// `only`: a set name, or several separated by commas.
///
/// # Errors
/// The tokenizer fails.
pub fn answers(asker: &Asker, sets: &Sets, only: Option<&str>, mut model: impl FnMut(&[i32]) -> Vec<f32>) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let mut out = BTreeMap::new();
    for (name, qs) in sets {
        if only.is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let mut v = Vec::with_capacity(qs.len());
        for q in qs {
            v.push(asker.pick(q, &model(&asker.ids(q)?)));
        }
        out.insert(name.clone(), v);
    }
    Ok(out)
}

/// Right answers a set, and agreement with `whole` when given.
#[must_use]
pub fn score(sets: &Sets, got: &BTreeMap<String, Vec<usize>>, whole: Option<&BTreeMap<String, Vec<usize>>>) -> String {
    let mut s = String::new();
    for (name, a) in got {
        let qs = &sets[name];
        let right = a.iter().zip(qs).filter(|(x, q)| **x == q.answer).count();
        s.push_str(&format!("{name} {right}/{}", qs.len()));
        if let Some(w) = whole.and_then(|w| w.get(name)) {
            let same = a.iter().zip(w).filter(|(x, y)| x == y).count();
            s.push_str(&format!(" (same as whole {:.1}%)", 100.0 * same as f64 / a.len() as f64));
        }
        s.push_str("; ");
    }
    s
}

/// Right answers in one set.
#[must_use]
pub fn right(sets: &Sets, got: &BTreeMap<String, Vec<usize>>, name: &str) -> usize {
    got.get(name).map_or(0, |a| a.iter().zip(&sets[name]).filter(|(x, q)| **x == q.answer).count())
}
