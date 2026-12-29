//! **Residency arithmetic: measure, don't guess.**
//!
//! [`p2`] keeps an online quantile of ambient VRAM consumption in five
//! numbers; [`watermark`] turns it into a chance-constrained reserve
//! `Pr[usage + ambient > VRAM] <= alpha` with hysteresis, replacing the
//! one-NVML-sample-at-load guess that once drifted 1.9 -> 8.9 GiB
//! mid-session; and [`choices`] picks one option per item (device,
//! precision) under that budget, and prices the activation peak a prompt
//! chunk needs left free.
//!
//! The work-dividing scheduler that used to live at this crate's root
//! (`divide`, water-filling units across devices by throughput) was deleted
//! 2026-12-29 (roadmap M-429): it had no caller outside its own tests, and
//! placement is priced by [`choices`] and the joint solver in `mummu-mix`.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

pub mod choices;
pub mod p2;
pub mod watermark;
