//! The one check of what this crate runs: mixtures of experts. Every way in
//! passes it, a file's header in [`Features::of`] and a pack's manifest in
//! [`crate::disk`], before a weight is read.
//!
//! Every layer, a draft layer too, needs a router that picks among its
//! experts. How many it runs is not limited here: tuning turns experts on and
//! off for the hardware (the user: "There shouldn't be any limit to how many
//! are on or off"), and a model not yet tuned on comparable hardware runs
//! every expert. Mixtures trained with layers without a router ahead of the
//! routed ones are refused as well.
//!
//! The router itself is read when the graph is built ([`check_router`]): one
//! that scores every expert alike, or whose stored bias outweighs any score,
//! gives every token the same experts. That is as far as weights tell. A
//! router whose rows differ and still picks the same few experts for every
//! text shows only in what runs ([`crate::nn::ExpertPool::take_hits`]), so
//! [`check_hits`] reads the counts a tuning sample leaves behind.

use super::features::{Chosen, Features, FeedForward};
use crate::gguf::{GgufFile, GgufValue};

/// The refusal of `whose` model, which `why`.
fn dense(whose: &str, why: &str) -> String {
    format!("{whose} is a dense model ({why}). Only mixtures of experts run here: it must be converted to a mixture of experts first")
}

/// What to call the model of a header: its name, and the file it is in.
pub(super) fn named(f: &GgufFile) -> String {
    let at = f.path.display();
    match f.get("general.name").and_then(GgufValue::as_str).filter(|n| !n.is_empty()) {
        Some(n) => format!("'{n}' ({at})"),
        None => format!("'{at}'"),
    }
}

/// The same for a pack.
pub(crate) fn named_pack(pack: &crate::pack::Pack) -> String {
    format!("'{}'", pack.dir.display())
}

/// Is the model `x` read off `f` a mixture?
///
/// # Errors
/// It is not; the message names it and the first layer that is not split.
pub(super) fn check(x: &Features, f: &GgufFile) -> Result<(), String> {
    let whole = x.blocks().find_map(|(l, layer)| match layer.ffn {
        FeedForward::Routed { .. } => None,
        FeedForward::Unrouted { .. } | FeedForward::Tower { .. } => Some(format!("no router picks experts in blk.{l}'s feed-forward part")),
    });
    whole.map_or_else(|| x.blocks().try_for_each(|(l, layer)| follows(x, l, layer.ffn)).map_err(|e| format!("{}: {e}", named(f))), |why| Err(dense(&named(f), &why)))
}

/// Does any tensor of a checkpoint's header hold a router? Asked ahead of
/// [`check`], before anything else about the checkpoint can be wrong.
///
/// # Errors
/// It has feed-forward parts and no router.
pub(super) fn check_routers(f: &GgufFile) -> Result<(), String> {
    let has = |part: &str| f.tensors.iter().any(|t| t.name.contains(part));
    if has(".ffn_") && !has(".ffn_gate_inp.") { Err(dense(&named(f), "no layer has a router that picks experts")) } else { Ok(()) }
}

/// A layer without a router runs the choice of one that has one, over as
/// many experts, of which as many are picked.
fn follows(x: &Features, l: usize, ffn: FeedForward) -> Result<(), String> {
    let FeedForward::Routed { by: Chosen::Block { leader }, experts, top_k, .. } = ffn else { return Ok(()) };
    match x.blocks().find(|(i, _)| *i == leader).map(|(_, layer)| layer.ffn) {
        Some(FeedForward::Routed { by: Chosen::Router(_), experts: n, top_k: k, .. }) if leader < l => {
            if (n, k) == (experts, top_k) { Ok(()) } else { Err(format!("blk.{l} runs {top_k} of {experts} experts by the choice of blk.{leader}, which picks {k} of {n}")) }
        }
        _ => Err(format!("blk.{l} has no router, and blk.{leader}, whose choice it would run, has none either")),
    }
}

/// Can the router of `blk.{l}` in `whose` model choose? `rows`: its matrix, a
/// row an expert; `bias`: what is added to every token's scores.
///
/// # Errors
/// It gives every token the same experts, whatever the token.
pub(super) fn check_router(whose: &str, l: usize, rows: &[f32], bias: Option<&[f32]>, experts: usize, top_k: usize) -> Result<(), String> {
    check_scores(whose, &format!("blk.{l}"), rows, bias, experts, top_k)
}

/// [`check_router`] for the router of the part `part` (a name the message
/// gives). One expert, or rows all alike, cannot choose.
///
/// # Errors
/// It gives every input the same experts, whatever the input.
pub(super) fn check_scores(whose: &str, part: &str, rows: &[f32], bias: Option<&[f32]>, experts: usize, top_k: usize) -> Result<(), String> {
    let mut each = rows.chunks_exact((rows.len() / experts.max(1)).max(1));
    let first = each.next();
    if each.all(|r| Some(r) == first) {
        return Err(dense(whose, &format!("the router of {part} scores every expert alike, whatever the token")));
    }
    // A score is between 0 and 1: none makes up for a bias one lower.
    let mut order = bias.unwrap_or_default().to_vec();
    order.sort_by(|a, b| b.total_cmp(a));
    match order.get(top_k.saturating_sub(1)..=top_k) {
        Some(&[last, next]) if last - next >= 1.0 => Err(dense(whose, &format!("the bias on {part}'s router picks the same {top_k} experts for every token"))),
        _ => Ok(()),
    }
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
        Some(_) => Err(dense(&named_pack(pack), "its neuron clusters have no router, every token runs them all")),
        None => Ok(()),
    }
}

/// Counted tokens a layer needs before its hit counts can refuse it: the
/// tuning sample runs far more, and a handful of tokens may honestly agree.
const COUNTED: u64 = 32;

/// Did `whose` model's routers choose while the tuning sample ran?
/// `layers`: a routed layer's number, its hits an expert, the tokens those
/// hits were counted over, and how many experts a token runs. A layer whose
/// hits name no more experts than one token runs picked the same set for
/// every counted token, whatever its rows say. Running every expert is
/// allowed and is not this.
///
/// # Errors
/// A layer picked the same experts for every counted token.
pub(crate) fn check_hits(whose: &str, layers: &[(usize, Vec<u64>, u64, usize)]) -> Result<(), String> {
    for (l, hits, counted, top_k) in layers {
        let ran = hits.iter().filter(|h| **h > 0).count();
        if *counted >= COUNTED && *top_k < hits.len() && ran <= *top_k {
            return Err(dense(whose, &format!("the router of blk.{l} picked the same {top_k} of {} experts for every one of {counted} counted tokens of the tuning sample", hits.len())));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_hits;

    #[test]
    fn hits_that_never_vary_refuse_and_the_rest_do_not() {
        let same = vec![(0, vec![64, 64, 0, 0], 64, 2)];
        let e = check_hits("'m'", &same).unwrap_err();
        assert!(e.contains("blk.0") && e.contains("same 2 of 4 experts"), "{e}");
        // One token chose otherwise, every expert runs, too few counted, and
        // a later layer varying while an earlier one does not.
        assert!(check_hits("'m'", &[(0, vec![64, 63, 1, 0], 64, 2)]).is_ok());
        assert!(check_hits("'m'", &[(0, vec![64, 64, 64, 64], 64, 4)]).is_ok());
        assert!(check_hits("'m'", &[(0, vec![8, 8, 0, 0], 8, 2)]).is_ok());
        assert!(check_hits("'m'", &[(0, vec![64, 64, 0, 0], 64, 2), (1, vec![32, 32, 32, 32], 64, 2)]).is_err());
    }
}
