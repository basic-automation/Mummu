//! The one check of what this crate runs: mixtures of experts. Every way in
//! passes it, a file's header in [`Features::of`] and a pack's manifest in
//! [`crate::disk`], before a weight is read.
//!
//! Every layer, a draft layer too, needs a router that picks some of its
//! experts for each token, never all of them. Mixtures trained with layers
//! without a router ahead of the routed ones are refused as well.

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
    let whole = x.blocks().find_map(|(l, layer)| match layer.ffn {
        FeedForward::Routed { experts, top_k, .. } if top_k < experts => None,
        FeedForward::Routed { experts, .. } => Some(format!("the router of blk.{l} picks all {experts} experts for every token")),
        FeedForward::Unrouted { .. } | FeedForward::Tower { .. } => Some(format!("no router picks experts in blk.{l}'s feed-forward part")),
    });
    whole.map_or(Ok(()), |why| Err(dense(&named(f), &why)))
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
