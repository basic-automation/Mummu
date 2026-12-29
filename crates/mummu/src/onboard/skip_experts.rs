//! Whole experts off at a level: an expert a selection empties leaves
//! the router's choices, so it costs nothing.
//!
//! [`super::skip`] narrows an expert to the neurons that stay, and
//! refuses to narrow one to none. That refusal is this item: once a
//! level switches off every neuron of an expert, there is no expert
//! left to run cheaper — the win is not running it at all. The expert
//! is marked off in the layer's [`Gate`] ([`Gate::off`]), the router
//! picks the next best instead, and because it is never chosen it is
//! never loaded, placed or multiplied: for converted models, whose
//! files run every expert until tuned, that is the main prize of a
//! level, where skipping neurons only shaves the experts that run.
//!
//! What the router picks instead is the honest part, and it is not
//! the original computation with the expert zeroed: the choice itself
//! changes. A token that would have run the emptied expert runs the
//! best expert still on, at that expert's own score — renormalized
//! over the new choice where the gate renormalizes, plainly added
//! where a split layer adds its parts. Whether that answer is good
//! is the selection's question (the x% rule kept the expert's points
//! only while every path through them stayed within x%); what is
//! checked here is that the replacement is exactly the next best,
//! never the emptied expert at a zero weight still costing its run.
//!
//! The always-on expert is never a candidate: it is not routed, so
//! it has no group here and cannot be marked off. A level that would
//! empty every routed expert of a layer is refused by name — there
//! is nothing left for the router to pick, and quietly keeping one
//! would run an expert the selection emptied.

use super::skip::Order;
use crate::nn::Gate;

/// Whether a level empties group `g`: every neuron switched off, so
/// [`super::skip::narrow`] has nothing to keep and the whole expert
/// goes instead. Only a group whose order names every neuron can
/// empty, and only at a level that reaches the last of them.
#[must_use]
pub fn emptied(order: &Order, g: usize, level: f32) -> bool {
    order.kept(g, level).is_empty()
}

/// Which of a layer's routed experts are off at `level`: `groups` is
/// each routed expert's group in the order, in router order, and the
/// result is the [`Gate::off`] mask for that layer. Experts with
/// neurons left stay on, narrowed by [`super::skip`] as before.
///
/// # Errors
/// Every routed expert emptied: the router would have nothing to pick.
pub fn off_experts(order: &Order, groups: &[usize], level: f32) -> Result<Vec<bool>, String> {
    let off: Vec<bool> = groups.iter().map(|&g| emptied(order, g, level)).collect();
    if !off.is_empty() && off.iter().all(|&o| o) {
        return Err(format!("a level of {level} empties every routed expert of the layer"));
    }
    Ok(off)
}

/// `gate` with the emptied experts taken out of its choice. The
/// scores, the bias and the weighting are the layer's own, untouched:
/// only the choice loses the experts that are gone. A mask with
/// nothing off returns the gate as it was, device routing included.
///
/// # Errors
/// Every expert off, as [`off_experts`].
pub fn gate_without(gate: &Gate, off: Vec<bool>) -> Result<Gate, String> {
    if !off.is_empty() && off.iter().all(|&o| o) {
        return Err("every routed expert of the layer is off".into());
    }
    Ok(Gate { off, ..gate.clone() })
}

/// How many experts a level takes whole out of the choice, over the
/// groups named: the count the prize is measured in, beside
/// [`Order::saved`]'s neurons.
#[must_use]
pub fn experts_off(order: &Order, groups: &[usize], level: f32) -> usize {
    groups.iter().filter(|&&g| emptied(order, g, level)).count()
}

#[cfg(test)]
mod tests {
    use super::super::skip::Group;
    use super::*;
    use crate::nn::{Score, route_by};
    use burn::tensor::{Tensor, TensorData};

    // Three routed experts of four neurons: the first's order names
    // every neuron, the second's half, the third's none.
    fn order() -> Order {
        Order::new(vec![
            Group { width: 4, order: vec![2, 0, 3, 1] },
            Group { width: 4, order: vec![1, 3] },
            Group { width: 4, order: vec![] },
        ])
        .expect("a sound order")
    }

    fn logits(rows: Vec<f32>) -> Tensor<2> {
        let n = rows.len() / 3;
        Tensor::<2>::from_data(TensorData::new(rows, [n, 3]), &crate::backend::cpu_device())
    }

    #[test]
    fn an_expert_empties_only_when_the_level_reaches_its_last_neuron() {
        let order = order();
        assert_eq!(off_experts(&order, &[0, 1, 2], 0.0).expect("level 0"), [false, false, false], "level 0 is the original choice");
        assert_eq!(off_experts(&order, &[0, 1, 2], 0.75).expect("three of four"), [false, false, false], "one neuron left is still an expert");
        assert_eq!(off_experts(&order, &[0, 1, 2], 1.0).expect("the first empties"), [true, false, false]);
        assert_eq!(experts_off(&order, &[0, 1, 2], 1.0), 1);
        assert!(off_experts(&order, &[0], 1.0).is_err(), "nothing left to pick is refused, not quietly kept");
        assert!(gate_without(&Gate::softmax(true), vec![true, true]).is_err());
    }

    #[test]
    fn the_router_picks_the_next_best_instead() {
        // Expert 0 scores highest for both tokens and is off: the
        // choice is the best two still on, at their own scores
        // renormalized over the new choice — not expert 0 at zero.
        let gate = gate_without(&Gate::softmax(true), vec![true, false, false]).expect("one off of three");
        let routing = route_by(&gate, logits(vec![3.0, 2.0, 1.0, 3.0, 0.0, 2.0]), 3, 2);
        assert!(routing.per_expert[0].0.is_empty(), "the emptied expert is never chosen");
        assert_eq!(routing.per_expert[1].0, [0, 1]);
        assert_eq!(routing.per_expert[2].0, [0, 1]);
        let (w1, w2) = (routing.per_expert[1].1[0], routing.per_expert[2].1[0]);
        assert!(w1 > w2 && (w1 + w2 - 1.0).abs() < 1e-6, "renormalized over the replacement choice: {w1} {w2}");
        assert!(routing.per_expert[2].1[1] > routing.per_expert[1].1[1], "the second token's next best is expert 2");
    }

    #[test]
    fn a_split_layer_adds_the_replacement_plainly() {
        // Converted models: every expert on, parts plainly added. With
        // one emptied, the parts that remain still add at weight one —
        // the prize is the run that no longer happens, not a rescaling.
        let split = Gate { score: Score::Softmax, renormalize: false, bias: None, weighted: false, off: Vec::new() };
        let gate = gate_without(&split, vec![false, true, false]).expect("the middle empties");
        let routing = route_by(&gate, logits(vec![1.0, 5.0, 2.0]), 3, 2);
        assert!(routing.per_expert[1].0.is_empty(), "the highest score does not resurrect it");
        assert_eq!(routing.per_expert[0].1, [1.0]);
        assert_eq!(routing.per_expert[2].1, [1.0]);
    }

    #[test]
    fn a_choice_bias_cannot_bring_an_emptied_expert_back() {
        let device = crate::backend::cpu_device();
        let bias = burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(vec![0.0, 10.0, 0.0], [3]), &device));
        let gate = Gate { score: Score::Sigmoid, renormalize: true, bias: Some(bias), weighted: true, off: vec![false, true, false] };
        let routing = route_by(&gate, logits(vec![1.0, 1.0, 0.0]), 3, 1);
        assert!(routing.per_expert[1].0.is_empty());
        assert_eq!(routing.per_expert[0].0, [0], "the best still on is picked");
    }
}
