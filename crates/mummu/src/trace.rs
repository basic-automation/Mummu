//! One switch for every diagnostic: `MUMMU_TRACE=<list>`, comma-separated,
//! each item `name` or `name=value`. Off by default; tuning stays under
//! `MUMMU_AUTO`. Items:
//!
//! | item | what it does |
//! |---|---|
//! | `graph` | llama.cpp `eval-callback`-style summaries of every tagged graph node |
//! | `layer` | sum and first values of every tagged node / traced tensor |
//! | `teacher=<dir>` | teacher forcing against a llama.cpp dump at tagged nodes |
//! | `teacher-compare` | with `teacher`: compare only, never replace |
//! | `pool` | accelerator pool reserved / in-use peaks per prefill span |
//! | `residual` | residual geometry at each remote FFN merge |
//! | `lookahead` | radial lookahead verify at remote FFN merges |
//! | `timeline=<layer>` | enqueue / worker / join timestamps for one layer |
//!
//! Example: `MUMMU_TRACE=graph,teacher=/tmp/dump,timeline=12`.

use std::sync::OnceLock;

fn items() -> &'static Vec<(String, Option<String>)> {
    static ITEMS: OnceLock<Vec<(String, Option<String>)>> = OnceLock::new();
    ITEMS.get_or_init(|| {
        std::env::var("MUMMU_TRACE")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| match s.split_once('=') {
                Some((k, v)) => (k.trim().to_ascii_lowercase(), Some(v.trim().to_string())),
                None => (s.to_ascii_lowercase(), None),
            })
            .collect()
    })
}

/// Is item `name` in `MUMMU_TRACE`?
#[must_use]
pub fn on(name: &str) -> bool {
    items().iter().any(|(k, _)| k == name)
}

/// The value of item `name=value` in `MUMMU_TRACE`.
#[must_use]
pub fn value(name: &str) -> Option<&'static str> {
    items().iter().find(|(k, _)| k == name).and_then(|(_, v)| v.as_deref())
}
