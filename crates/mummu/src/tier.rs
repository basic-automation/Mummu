//! The label of a pool unit's storage: which device it is on and at what
//! precision. Where units go is decided by [`crate::nn::placement`].

pub use crate::pack::Precision;

/// A unit's device index and the stored level it is loaded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Tier {
    pub device: usize,
    pub precision: Precision,
}
