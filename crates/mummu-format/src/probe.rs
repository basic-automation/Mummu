//! Versioned canonical probe set for cross-model [`crate::capsule::AlignmentAnchor`] computation.
//!
//! Any two independently converted `.mummu` v2 models whose alignment anchors were computed
//! over the same [`ProbeSetId`] can fit a Procrustes or low-rank [`crate::capsule::Bridge`]
//! without re-running the source model.

use sha2::{Digest, Sha256};

use crate::capsule::ProbeSetId;

/// Version 1 canonical diverse probe snippets (prose, code, math, structured JSON, reasoning).
pub const CANONICAL_PROBE_SET_V1: &[&str] = &[
    "The quick brown fox jumps over the lazy dog near the quiet riverbank at dawn.",
    "In a distributed consensus system, nodes must tolerate network partitions while preserving safety.",
    "fn fib(n: u64) -> u64 { match n { 0 | 1 => n, _ => fib(n - 1) + fib(n - 2) } }",
    "SELECT user_id, COUNT(*) AS orders FROM purchases WHERE amount > 50 GROUP BY user_id;",
    "Let A be an n x n real symmetric matrix; then all eigenvalues of A are real and eigenvectors are orthogonal.",
    "{\"status\":\"ok\",\"items\":[{\"id\":1,\"weight\":0.75},{\"id\":2,\"weight\":0.25}]}",
    "If all bloops are razzies and all razzies are lazzies, then all bloops are definitely lazzies.",
    "Photosynthesis converts light energy, water, and carbon dioxide into glucose and molecular oxygen.",
    "def merge_sort(xs):\n    if len(xs) <= 1: return xs\n    m = len(xs) // 2\n    return merge(merge_sort(xs[:m]), merge_sort(xs[m:]))",
    "The integral from 0 to pi of sin(x) dx equals 2.",
    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store",
    "A Mixture-of-Experts layer routes each token to a sparse subset of specialized sub-networks.",
    "When water freezes at standard atmospheric pressure, its volume expands by roughly nine percent.",
    "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
    "Given f(x) = 3x^2 - 12x + 7, the global minimum occurs at x = 2 with value f(2) = -5.",
    "Translate the following greeting into French, Spanish, and Japanese: Good morning, how are you?",
];

/// Compute the deterministic SHA-256 [`ProbeSetId`] for any probe snippet list.
#[must_use]
pub fn probe_set_id(snippets: &[&str]) -> ProbeSetId {
    let mut hasher = Sha256::new();
    hasher.update(b"mummu-probe-set-v1\0");
    for s in snippets {
        hasher.update((s.len() as u64).to_le_bytes());
        hasher.update(s.as_bytes());
    }
    hasher.finalize().into()
}

/// Deterministic [`ProbeSetId`] of [`CANONICAL_PROBE_SET_V1`].
#[must_use]
pub fn canonical_v1_id() -> ProbeSetId {
    probe_set_id(CANONICAL_PROBE_SET_V1)
}
