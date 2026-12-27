//! Turning a dense model into a mixture of experts: the only way a dense
//! model's weights become something this crate runs.
//!
//! The experts follow paths through the whole model: splines fitted to how
//! each neuron's firing follows the neurons of every layer join neurons into
//! paths that cross all layers, and one router choice picks a path for every
//! layer of a block. The router and the experts are then trained together by
//! back-propagation against the whole model (its answers and its state after
//! every layer). An expert the router does not pick runs nothing.
//!
//! The reference this follows is the PyTorch experiment of 2026-12-26
//! (`any-model-to-moe.md` in the Tang session notes).

pub mod teacher;
