//! Burn-free single-file `.mummu` v2 format reader, writer, buddy layout packer,
//! kind-less `SubMoE` graph topology, required $N$-D curve metadata, and portable capsules.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

pub mod capsule;
pub mod curve;
pub mod graph;
pub mod header;
pub mod io;
pub mod layout;
pub mod probe;

pub use capsule::{
    AlignmentAnchor, Bridge, CapsuleError, CapsuleManifest, InterfaceSpec, OverlayMode,
    OverlayMount, ProbeSetId, RouterPrototype,
};
pub use curve::{AdjustLevel, CouplingHint, CurveFamily, CurveMissEntry, CurveSection, DeltaTensorRef};
pub use graph::{
    ActivationKind, AdaptiveBlock, ElementwiseKind, GraphTopology, NormKind, Op, RouteRate,
    RouterSpec, StateSpec, SubMoE, TokenizerBlock,
};
pub use header::{CACHE_ALIGN, FORMAT_VERSION, HEADER_SIZE, Header, HeaderError, MAGIC, PAGE_ALIGN, align_up};
pub use io::{BlobHandle, FormatError, Manifest, MummuFile, MummuWriter, OverlaySession, TensorEntry};
pub use layout::{BuddyPacker, ByteSpan, ExpertWidth, LayoutError, Precision, TensorRole};
pub use probe::{CANONICAL_PROBE_SET_V1, canonical_v1_id, probe_set_id};
