//! Multi-precision weight source handle for placement (`onboard::place` /
//! `onboard::rehome`).
//!
//! Legacy v1 directory-pack backing (`Pack`, `manifest.json`, `*.bin`) has been
//! removed (Phase 1). Phase 2 plugs `mummu-format::MummuFile` zero-copy `mmap`
//! backing in here.

use burn::module::ParamId;
use burn::tensor::{Device, Tensor};

use crate::nn::ExpertPool;

/// The source's own values: floats, or a ternary checkpoint's native level.
pub const EXACT: u16 = 0;
/// Block-32 Q8.
pub const Q8: u16 = 1;
/// Block-32 Q4.
pub const Q4: u16 = 2;
/// How many ranks there are.
pub const RANKS: u16 = 3;

/// Stub handle where Phase 2's `.mummu` v2 `MummuFile` weight source plugs in.
#[derive(Debug)]
pub struct Sources {
    _private: (),
}

impl Sources {
    /// Is `id` read from here?
    #[must_use]
    pub const fn has(&self, _id: &ParamId) -> bool {
        false
    }

    /// Does `rank` name a level of `id` of its own?
    #[must_use]
    pub const fn differs(&self, _id: &ParamId, _rank: u16) -> bool {
        false
    }

    /// Bytes `id` takes on `device` at `rank`; `None`: not from here.
    #[must_use]
    pub const fn bytes(&self, _id: &ParamId, _rank: u16, _device: &Device) -> Option<u64> {
        None
    }

    /// `id`'s values on `device` at `rank`; `None`: not from here.
    pub(crate) const fn read<const D: usize>(
        &self,
        _id: &ParamId,
        _rank: u16,
        _shape: [usize; D],
        _device: &Device,
    ) -> Option<Result<Tensor<D>, String>> {
        None
    }

    /// Give every routed row of `pool` its experts at `rank`, on the host.
    ///
    /// # Errors
    /// Always returns an error in Phase 1 until `.mummu` v2 `MummuFile` is wired in Phase 2.
    pub(crate) fn experts_at(&self, _pool: &ExpertPool, _rank: u16) -> Result<(), String> {
        Err("legacy v1 pack sources are removed; use `.mummu` v2 single-file format".into())
    }

    /// Does this source store experts?
    #[must_use]
    pub const fn has_experts(&self) -> bool {
        false
    }

    /// The first load is over.
    ///
    /// # Errors
    /// Never fails on the Phase 1 stub.
    pub(crate) const fn loaded(&self) -> Result<(), String> {
        Ok(())
    }
}
