//! The one check of what this crate runs: mixtures of experts. Every way in
//! passes it, a file's header in [`Features::of`] and a pack's manifest in
//! [`crate::disk`], before a weight is read.
//!
//! A layer counts as split when a router picks some of its experts for each
//! token. A layer without a router is taken only ahead of the routed ones, in
//! a model that mostly routes: some mixtures are trained with such a start.

use super::features::{Features, FeedForward};
use crate::gguf::{GgufFile, GgufValue};

/// The refusal of `whose` model, which `why`.
fn dense(whose: &str, why: &str) -> String {
    format!("{whose} is a dense model ({why}). Only mixtures of experts run here: it must be converted to a mixture of experts first")
}

/// What to call the model of a header: its name, and the file it is in.
fn named(f: &GgufFile) -> String {
    let at = f.path.display();
    match f.get("general.name").and_then(GgufValue::as_str).filter(|n| !n.is_empty()) {
        Some(n) => format!("'{n}' ({at})"),
        None => format!("'{at}'"),
    }
}

/// Is the model `x` read off `f` a mixture?
///
/// # Errors
/// It is not; the message names it and the first layer that is not split.
pub(super) fn check(x: &Features, f: &GgufFile) -> Result<(), String> {
    let lead = x.layers.iter().take_while(|l| matches!(l.ffn, FeedForward::Leading { .. })).count();
    // The draft layer is the last block, after every routed one.
    let odd = x.blocks().skip(lead).find(|(_, l)| !matches!(l.ffn, FeedForward::Routed { .. })).map(|(l, _)| l);
    let first = if x.layers.len() < 2 * lead { Some(0) } else { odd };
    first.map_or(Ok(()), |l| Err(dense(&named(f), &format!("no router picks experts in blk.{l}'s feed-forward part"))))
}

/// Is `pack` one this crate runs, as far as its manifest says? Its header
/// goes through [`check`] like any other.
///
/// Neuron clusters ([`crate::pack::FfnPartition`]) are spans that every token
/// runs all of: the manifest has no router to pick among them, so they are
/// the dense layer in another order. Where a converted pack would say it has
/// one, this is the place to read it.
///
/// # Errors
/// A pack of clusters; the message names it.
pub(crate) fn check_pack(pack: &crate::pack::Pack) -> Result<(), String> {
    match &pack.manifest.ffn_partition {
        Some(_) => Err(dense(&format!("'{}'", pack.dir.display()), "its neuron clusters have no router, every token runs them all")),
        None => Ok(()),
    }
}
