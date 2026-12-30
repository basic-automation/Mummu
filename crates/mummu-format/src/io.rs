//! Single-file `.mummu` v2 writer (`MummuWriter`) and zero-copy `mmap` reader (`MummuFile`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::capsule::{AlignmentAnchor, Bridge, CapsuleError, CapsuleManifest, InterfaceSpec, OverlayMode, OverlayMount, RouterPrototype};
use crate::curve::{AdjustLevel, CurveSection};
use crate::graph::{GraphTopology, TokenizerBlock};
use crate::header::{FORMAT_VERSION, HEADER_SIZE, Header, HeaderError, PAGE_ALIGN, align_up};
use crate::layout::{BuddyPacker, ByteSpan, ExpertWidth, LayoutError, Precision, TensorRole};

/// Errors reading, writing, or validating a `.mummu` v2 file.
#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("header error: {0}")]
    Header(#[from] HeaderError),
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("capsule error: {0}")]
    Capsule(#[from] CapsuleError),
    #[error("manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("content SHA-256 mismatch: file is corrupted or modified")]
    ChecksumMismatch,
    #[error("byte span [{offset}..{end}) exceeds payload length {payload_len}")]
    SpanOutOfBounds { offset: u64, end: u64, payload_len: u64 },
}

/// One stored tensor entry in the `.mummu` v2 manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub role: TensorRole,
    pub shape: Vec<usize>,
    /// Native precision of the source tensor (no tier higher than this may be stored).
    pub source_native: Precision,
    /// Stored precision tiers (`<= source_native`) mapped to payload byte spans.
    pub tiers: BTreeMap<Precision, ByteSpan>,
}

/// Top-level JSON manifest stored immediately after the 72-byte binary header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub model_name: String,
    pub topology: GraphTopology,
    pub tensors: Vec<TensorEntry>,
    pub capsules: Vec<CapsuleManifest>,
    pub overlays: Vec<OverlayMount>,
}

impl Manifest {
    /// Validate all structural, precision, and required-curve invariants.
    ///
    /// # Errors
    /// Returns [`FormatError`] if any invariant fails.
    pub fn validate(&self, payload_len: u64) -> Result<(), FormatError> {
        if self.version != FORMAT_VERSION {
            return Err(FormatError::Validation(format!(
                "manifest version {} != {FORMAT_VERSION}",
                self.version
            )));
        }
        if self.topology.sub_moes.is_empty() && self.capsules.is_empty() {
            return Err(FormatError::Validation(
                "a .mummu file must contain at least one SubMoE or portable Capsule".into(),
            ));
        }
        for sub in &self.topology.sub_moes {
            sub.validate().map_err(FormatError::Validation)?;
            check_span(sub.alignment_anchor.basis_span, payload_len)?;
            for level in &sub.curve.adjust_levels {
                for delta in &level.deltas {
                    check_span(delta.span, payload_len)?;
                }
            }
        }
        for t in &self.tensors {
            if t.tiers.is_empty() {
                return Err(FormatError::Validation(format!("tensor '{}' has no stored precision tiers", t.name)));
            }
            for (&prec, &span) in &t.tiers {
                prec.check_not_upcast(t.source_native)?;
                check_span(span, payload_len)?;
            }
        }
        Ok(())
    }
}

const fn check_span(span: ByteSpan, payload_len: u64) -> Result<(), FormatError> {
    let end = span.offset.saturating_add(span.len);
    if end > payload_len {
        return Err(FormatError::SpanOutOfBounds {
            offset: span.offset,
            end,
            payload_len,
        });
    }
    Ok(())
}

/// Queued raw byte slice waiting to be buddy-packed into a `.mummu` file.
struct PendingBlob {
    bytes: Vec<u8>,
    page_aligned: bool,
}

/// Single-file `.mummu` v2 builder that buddy-packs all blobs onto 64B/4 KiB
/// boundaries, validates all invariants, and writes one self-contained file.
#[derive(Default)]
pub struct MummuWriter {
    blobs: Vec<PendingBlob>,
}

/// Handle returned by [`MummuWriter::push_blob`] to resolve final [`ByteSpan`]s after packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobHandle(usize);

impl MummuWriter {
    #[must_use]
    pub const fn new() -> Self {
        Self { blobs: Vec::new() }
    }

    /// Queue a binary payload blob (e.g. an expert tensor tier, alignment anchor, or adjust delta).
    pub fn push_blob(&mut self, bytes: Vec<u8>, page_aligned: bool) -> BlobHandle {
        let idx = self.blobs.len();
        self.blobs.push(PendingBlob { bytes, page_aligned });
        BlobHandle(idx)
    }

    /// Buddy-pack all queued blobs, let `build_manifest` populate [`ByteSpan`]s from
    /// the resolved slice positions, validate, and write the complete `.mummu` file to `path`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if validation or file I/O fails.
    pub fn write_to<F>(self, path: &Path, build_manifest: F) -> Result<Header, FormatError>
    where
        F: FnOnce(&dyn Fn(BlobHandle) -> ByteSpan) -> Manifest,
    {
        let mut packer = BuddyPacker::new();
        for blob in &self.blobs {
            packer.push(blob.bytes.len() as u64, blob.page_aligned);
        }
        let (spans, payload_len) = packer.pack();
        let resolve = |h: BlobHandle| spans[h.0];
        let manifest = build_manifest(&resolve);
        manifest.validate(payload_len)?;

        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_offset = HEADER_SIZE as u64;
        let manifest_len = manifest_bytes.len() as u64;
        let payload_offset = align_up(manifest_offset + manifest_len, PAGE_ALIGN);

        let mut payload = vec![0u8; usize::try_from(payload_len).map_err(|_| FormatError::Validation("payload exceeds usize".into()))?];
        for (blob, span) in self.blobs.iter().zip(&spans) {
            let start = usize::try_from(span.offset).map_err(|_| FormatError::Validation("offset exceeds usize".into()))?;
            let end = start + blob.bytes.len();
            payload[start..end].copy_from_slice(&blob.bytes);
        }

        let mut hasher = Sha256::new();
        hasher.update(&manifest_bytes);
        hasher.update(&payload);
        let content_id: [u8; 32] = hasher.finalize().into();

        let header = Header {
            version: FORMAT_VERSION,
            flags: 0,
            manifest_offset,
            manifest_len,
            payload_offset,
            payload_len,
            content_id,
        };

        let mut file = File::create(path)?;
        file.write_all(&header.to_bytes())?;
        file.write_all(&manifest_bytes)?;
        let pad_len = usize::try_from(payload_offset - (manifest_offset + manifest_len))
            .map_err(|_| FormatError::Validation("padding exceeds usize".into()))?;
        if pad_len > 0 {
            file.write_all(&vec![0u8; pad_len])?;
        }
        file.write_all(&payload)?;
        file.flush()?;
        Ok(header)
    }
}

/// Zero-copy `mmap`-backed `.mummu` v2 file reader.
pub struct MummuFile {
    mmap: Mmap,
    header: Header,
    manifest: Manifest,
}

impl MummuFile {
    /// Open and validate a single-file `.mummu` v2 artifact via `mmap`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the file cannot be opened/mapped or fails header/manifest validation.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        // SAFETY: The file is opened read-only and treated as immutable while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let header = Header::from_bytes(&mmap)?;
        let m_start = usize::try_from(header.manifest_offset).map_err(|_| FormatError::Validation("manifest offset exceeds usize".into()))?;
        let m_end = m_start
            .checked_add(usize::try_from(header.manifest_len).map_err(|_| FormatError::Validation("manifest len exceeds usize".into()))?)
            .ok_or_else(|| FormatError::Validation("manifest range overflow".into()))?;
        let p_start = usize::try_from(header.payload_offset).map_err(|_| FormatError::Validation("payload offset exceeds usize".into()))?;
        let p_end = p_start
            .checked_add(usize::try_from(header.payload_len).map_err(|_| FormatError::Validation("payload len exceeds usize".into()))?)
            .ok_or_else(|| FormatError::Validation("payload range overflow".into()))?;
        if m_end > mmap.len() || p_end > mmap.len() {
            return Err(FormatError::Validation(format!(
                "file truncated: len {} < required {}",
                mmap.len(),
                m_end.max(p_end)
            )));
        }

        let manifest: Manifest = serde_json::from_slice(&mmap[m_start..m_end])?;
        manifest.validate(header.payload_len)?;
        Ok(Self { mmap, header, manifest })
    }

    /// Verify the full SHA-256 `content_id` over `(manifest || payload)`.
    ///
    /// # Errors
    /// Returns [`FormatError::ChecksumMismatch`] if the digest does not match [`Header::content_id`].
    pub fn verify_checksum(&self) -> Result<(), FormatError> {
        let m_start = usize::try_from(self.header.manifest_offset).map_err(|_| FormatError::Validation("manifest offset exceeds usize".into()))?;
        let m_end = m_start + usize::try_from(self.header.manifest_len).map_err(|_| FormatError::Validation("manifest len exceeds usize".into()))?;
        let p_start = usize::try_from(self.header.payload_offset).map_err(|_| FormatError::Validation("payload offset exceeds usize".into()))?;
        let p_end = p_start + usize::try_from(self.header.payload_len).map_err(|_| FormatError::Validation("payload len exceeds usize".into()))?;
        let mut hasher = Sha256::new();
        hasher.update(&self.mmap[m_start..m_end]);
        hasher.update(&self.mmap[p_start..p_end]);
        let got: [u8; 32] = hasher.finalize().into();
        if got != self.header.content_id {
            return Err(FormatError::ChecksumMismatch);
        }
        Ok(())
    }

    #[must_use]
    pub const fn header(&self) -> &Header {
        &self.header
    }

    #[must_use]
    pub const fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Return a zero-copy byte slice from the 4 KiB-aligned `mmap` payload for `span`.
    ///
    /// # Errors
    /// Returns [`FormatError::SpanOutOfBounds`] if `span` exceeds the payload.
    pub fn slice(&self, span: ByteSpan) -> Result<&[u8], FormatError> {
        check_span(span, self.header.payload_len)?;
        let base = usize::try_from(self.header.payload_offset).map_err(|_| FormatError::Validation("payload offset exceeds usize".into()))?;
        let start = base + usize::try_from(span.offset).map_err(|_| FormatError::Validation("span offset exceeds usize".into()))?;
        let end = start + usize::try_from(span.len).map_err(|_| FormatError::Validation("span len exceeds usize".into()))?;
        Ok(&self.mmap[start..end])
    }

    /// Look up a tensor by name and precision tier, returning its zero-copy `mmap` byte slice.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the tensor or precision tier is missing or out of bounds.
    pub fn tensor_bytes(&self, name: &str, precision: Precision) -> Result<&[u8], FormatError> {
        let entry = self
            .manifest
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| FormatError::Validation(format!("tensor '{name}' not found")))?;
        let &span = entry
            .tiers
            .get(&precision)
            .ok_or_else(|| FormatError::Validation(format!("tensor '{name}' has no {precision:?} tier")))?;
        self.slice(span)
    }

    /// Extract a single expert from `sub_moe_id` into a standalone, content-addressed
    /// `.mummu` v2 capsule file at `out_path` without mutating this base file.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `sub_moe_id` or `expert_id` does not exist, or if writing fails.
    #[allow(clippy::too_many_lines)]
    pub fn extract_capsule(
        &self,
        sub_moe_id: &str,
        expert_id: usize,
        prototypes: Vec<RouterPrototype>,
        hints: Vec<String>,
        out_path: &Path,
    ) -> Result<Header, FormatError> {
        let sub = self
            .manifest
            .topology
            .sub_moes
            .iter()
            .find(|s| s.id == sub_moe_id)
            .ok_or_else(|| FormatError::Validation(format!("SubMoE '{sub_moe_id}' not found")))?;

        let mut writer = MummuWriter::new();
        let anchor_bytes = self.slice(sub.alignment_anchor.basis_span)?.to_vec();
        let anchor_handle = writer.push_blob(anchor_bytes, false);

        // Collect every tensor belonging to `expert_id` across all layers of `sub`.
        let mut tensor_names: Vec<String> = Vec::new();
        let mut max_width = ExpertWidth::SKIP;
        for (l, layer_tensors) in sub.expert_tensors.iter().enumerate() {
            let Some(names) = layer_tensors.get(expert_id) else {
                return Err(FormatError::Validation(format!(
                    "SubMoE '{sub_moe_id}' layer {l} has no expert {expert_id}"
                )));
            };
            tensor_names.extend(names.iter().cloned());
            if let Some(&w) = sub.expert_widths.get(l).and_then(|row| row.get(expert_id))
                && w > max_width
            {
                max_width = w;
            }
        }

        let mut staged: Vec<(TensorEntry, Vec<(Precision, BlobHandle)>)> = Vec::new();
        let mut precisions: Vec<Precision> = Vec::new();
        for name in &tensor_names {
            let entry = self
                .manifest
                .tensors
                .iter()
                .find(|t| &t.name == name)
                .ok_or_else(|| FormatError::Validation(format!("tensor '{name}' missing from manifest")))?;
            let mut tier_handles = Vec::with_capacity(entry.tiers.len());
            for (&prec, &span) in &entry.tiers {
                let bytes = self.slice(span)?.to_vec();
                let h = writer.push_blob(bytes, true);
                tier_handles.push((prec, h));
                if !precisions.contains(&prec) {
                    precisions.push(prec);
                }
            }
            staged.push((entry.clone(), tier_handles));
        }
        precisions.sort();

        let curve_entry = sub
            .curve
            .hierarchy
            .iter()
            .find(|e| e.expert_id as usize == expert_id)
            .cloned()
            .ok_or_else(|| FormatError::Validation(format!("expert {expert_id} missing from curve hierarchy")))?;

        let cap_curve = CurveSection {
            family: sub.curve.family,
            tangent_dim: sub.curve.tangent_dim,
            hierarchy: vec![curve_entry],
            adjust_levels: vec![AdjustLevel { miss_threshold: 0.0, deltas: Vec::new() }],
            coupling_hints: Vec::new(),
        };

        let mut id_hasher = Sha256::new();
        id_hasher.update(sub_moe_id.as_bytes());
        id_hasher.update((expert_id as u64).to_le_bytes());
        for (entry, _) in &staged {
            id_hasher.update(entry.name.as_bytes());
            for &span in entry.tiers.values() {
                id_hasher.update(self.slice(span)?);
            }
        }
        let capsule_content_id: [u8; 32] = id_hasher.finalize().into();

        writer.write_to(out_path, |resolve| {
            let anchor = AlignmentAnchor {
                probe_set_id: sub.alignment_anchor.probe_set_id,
                basis_dim: sub.alignment_anchor.basis_dim,
                basis_span: resolve(anchor_handle),
            };
            let tensors: Vec<TensorEntry> = staged
                .iter()
                .map(|(entry, handles)| TensorEntry {
                    name: entry.name.clone(),
                    role: entry.role.clone(),
                    shape: entry.shape.clone(),
                    source_native: entry.source_native,
                    tiers: handles.iter().map(|&(p, h)| (p, resolve(h))).collect(),
                })
                .collect();
            let capsule = CapsuleManifest {
                content_id: capsule_content_id,
                interface: InterfaceSpec {
                    op_graph: sub.op_graph.clone(),
                    in_dim: sub.in_dim,
                    out_dim: sub.out_dim,
                    width: max_width,
                    state_spec: sub.state_spec.clone(),
                    precisions: precisions.clone(),
                    route_rate: sub.route_rate,
                },
                anchor,
                prototypes,
                curve: cap_curve,
                hints,
            };
            Manifest {
                version: FORMAT_VERSION,
                model_name: format!("{}-{sub_moe_id}-e{expert_id}", self.manifest.model_name),
                topology: GraphTopology {
                    execution_order: Vec::new(),
                    sub_moes: Vec::new(),
                    norm_tensors: Vec::new(),
                    tokenizer: TokenizerBlock {
                        tokenizer_json: String::new(),
                        bos_id: None,
                        eos_ids: Vec::new(),
                        chat_template: None,
                    },
                },
                tensors,
                capsules: vec![capsule],
                overlays: Vec::new(),
            }
        })
    }
}

/// Immutable base `.mummu` file combined with zero or more hot-mounted portable capsules.
pub struct OverlaySession {
    base: MummuFile,
    mounted: Vec<(OverlayMount, MummuFile)>,
}

impl OverlaySession {
    /// Start an overlay session backed by an immutable base `.mummu` v2 file.
    #[must_use]
    pub const fn new(base: MummuFile) -> Self {
        Self { base, mounted: Vec::new() }
    }

    #[must_use]
    pub const fn base(&self) -> &MummuFile {
        &self.base
    }

    #[must_use]
    pub fn mounts(&self) -> &[(OverlayMount, MummuFile)] {
        &self.mounted
    }

    /// Hot-mount a standalone capsule `.mummu` file onto `target_sub_moe` with a required [`Bridge`].
    ///
    /// # Errors
    /// Returns [`FormatError`] if the capsule file is invalid, `target_sub_moe` does not exist,
    /// or the capsule's structural `InterfaceSpec` is incompatible with `target_sub_moe` and `bridge`.
    pub fn mount_overlay(
        &mut self,
        capsule_file: MummuFile,
        target_sub_moe: &str,
        mode: OverlayMode,
        bridge: Bridge,
    ) -> Result<(), FormatError> {
        let cap = capsule_file
            .manifest()
            .capsules
            .first()
            .ok_or_else(|| FormatError::Validation("overlay file contains no CapsuleManifest".into()))?;
        let target = self
            .base
            .manifest()
            .topology
            .sub_moes
            .iter()
            .find(|s| s.id == target_sub_moe)
            .ok_or_else(|| FormatError::Validation(format!("target SubMoE '{target_sub_moe}' not found")))?;
        cap.check_compatible(target, &bridge)?;
        let mount = OverlayMount {
            capsule_id: cap.content_id,
            target_sub_moe: target_sub_moe.to_string(),
            mode,
            bridge,
        };
        self.mounted.push((mount, capsule_file));
        Ok(())
    }

    /// Unmount any overlay matching `capsule_id`, returning `true` if one was removed.
    pub fn unmount(&mut self, capsule_id: &[u8; 32]) -> bool {
        let before = self.mounted.len();
        self.mounted.retain(|(m, _)| &m.capsule_id != capsule_id);
        self.mounted.len() != before
    }

    /// Resolve a tensor's zero-copy bytes: most-recently mounted overlay wins over base.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the tensor or precision tier is not present in any mounted layer or base.
    pub fn resolve_tensor_bytes(&self, name: &str, precision: Precision) -> Result<&[u8], FormatError> {
        for (mount, file) in self.mounted.iter().rev() {
            if mount.mode == OverlayMode::Remove {
                continue;
            }
            if let Ok(bytes) = file.tensor_bytes(name, precision) {
                return Ok(bytes);
            }
        }
        self.base.tensor_bytes(name, precision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capsule::{AlignmentAnchor, Bridge, InterfaceSpec, RouterPrototype};
    use crate::curve::{AdjustLevel, CouplingHint, CurveFamily, CurveMissEntry, CurveSection};
    use crate::graph::{
        ActivationKind, AdaptiveBlock, Op, RouteRate, RouterSpec, StateSpec, SubMoE, TokenizerBlock,
    };
    use crate::layout::ExpertWidth;

    fn sample_sub_moe(anchor_span: ByteSpan) -> SubMoE {
        SubMoE {
            id: "moe_block_0".into(),
            in_dim: 64,
            out_dim: 64,
            route_rate: RouteRate::Token,
            op_graph: vec![
                Op::Linear { in_dim: 64, out_dim: 48, bias: false },
                Op::Activation { name: ActivationKind::Silu },
                Op::Linear { in_dim: 48, out_dim: 64, bias: false },
            ],
            router: RouterSpec::Linear { in_dim: 64, expert_count: 3, selection_only: true },
            state_spec: StateSpec::Stateless,
            blocks: vec![AdaptiveBlock { start_layer: 0, end_layer: 2, router_tensor: "r0".into() }],
            expert_widths: vec![
                vec![ExpertWidth::new(48).unwrap(), ExpertWidth::new(16).unwrap(), ExpertWidth::SKIP],
                vec![ExpertWidth::new(32).unwrap(), ExpertWidth::new(24).unwrap(), ExpertWidth::new(8).unwrap()],
            ],
            expert_tensors: vec![
                vec![vec!["e0_l0".into()], vec!["e1_l0".into()], vec![]],
                vec![vec!["e0_l1".into()], vec!["e1_l1".into()], vec!["e2_l1".into()]],
            ],
            alignment_anchor: AlignmentAnchor { probe_set_id: [7u8; 32], basis_dim: 16, basis_span: anchor_span },
            curve: CurveSection {
                family: CurveFamily::CubicHermite,
                tangent_dim: 8,
                hierarchy: vec![
                    CurveMissEntry { expert_id: 2, worst_miss: 0.01, unit_count: 8, native_bytes: 512, tangent_summary: vec![0.1; 8] },
                    CurveMissEntry { expert_id: 1, worst_miss: 0.04, unit_count: 40, native_bytes: 2048, tangent_summary: vec![0.2; 8] },
                    CurveMissEntry { expert_id: 0, worst_miss: 0.19, unit_count: 80, native_bytes: 4096, tangent_summary: vec![0.3; 8] },
                ],
                adjust_levels: vec![AdjustLevel { miss_threshold: 0.05, deltas: Vec::new() }],
                coupling_hints: vec![CouplingHint { from_sub_moe: "attn_0".into(), to_sub_moe: "moe_block_0".into(), strength: 0.72 }],
            },
        }
    }

    #[test]
    fn expert_width_power_of_two_and_sum_of_two_validation() {
        for good in [0, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768] {
            let w = ExpertWidth::new(good).expect("valid width");
            let (hi, lo) = w.tiles();
            assert_eq!(hi + lo, good);
            assert!(hi == 0 || hi.is_power_of_two());
            assert!(lo == 0 || lo.is_power_of_two());
        }
        for bad in [1, 7, 11, 13, 14, 15, 28, 30, 50, 100] {
            assert!(ExpertWidth::new(bad).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn round_trip_single_file_mmap_and_checksum() {
        let dir = std::env::temp_dir().join(format!("mummu-format-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("toy.mummu");

        let mut writer = MummuWriter::new();
        let h_e0_q4 = writer.push_blob(vec![0xAB; 4096], true);
        let h_e0_q2 = writer.push_blob(vec![0xCD; 2048], false);
        let h_anchor = writer.push_blob(vec![0x11; 256], false);
        let h_lookup = writer.push_blob(vec![0x22; 8192], true);

        let hdr = writer
            .write_to(&path, |at| {
                let mut e0_tiers = BTreeMap::new();
                e0_tiers.insert(Precision::Q4, at(h_e0_q4));
                e0_tiers.insert(Precision::Q2, at(h_e0_q2));
                let mut lookup_tiers = BTreeMap::new();
                lookup_tiers.insert(Precision::F16, at(h_lookup));
                Manifest {
                    version: FORMAT_VERSION,
                    model_name: "toy-moe2".into(),
                    topology: GraphTopology {
                        execution_order: vec!["moe_block_0".into()],
                        sub_moes: vec![sample_sub_moe(at(h_anchor))],
                        norm_tensors: Vec::new(),
                        tokenizer: TokenizerBlock {
                            tokenizer_json: "{}".into(),
                            bos_id: Some(1),
                            eos_ids: vec![2],
                            chat_template: None,
                        },
                    },
                    tensors: vec![
                        TensorEntry {
                            name: "e0_l0".into(),
                            role: TensorRole::ExpertWeight,
                            shape: vec![48, 64],
                            source_native: Precision::Q4,
                            tiers: e0_tiers,
                        },
                        TensorEntry {
                            name: "ple_lookup".into(),
                            role: TensorRole::Lookup { ndim: 3 },
                            shape: vec![128, 2, 16],
                            source_native: Precision::F16,
                            tiers: lookup_tiers,
                        },
                    ],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .expect("write .mummu");

        assert_eq!(hdr.payload_offset % PAGE_ALIGN, 0);

        let opened = MummuFile::open(&path).expect("open .mummu");
        opened.verify_checksum().expect("sha256 matches");
        assert_eq!(opened.tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0xAB; 4096][..]);
        assert_eq!(opened.tensor_bytes("e0_l0", Precision::Q2).unwrap(), &vec![0xCD; 2048][..]);
        assert_eq!(opened.tensor_bytes("ple_lookup", Precision::F16).unwrap(), &vec![0x22; 8192][..]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upcast_precision_is_forbidden() {
        assert!(Precision::Q4.check_not_upcast(Precision::Q8).is_ok());
        assert!(Precision::Q4.check_not_upcast(Precision::Q4).is_ok());
        assert!(Precision::F16.check_not_upcast(Precision::Q4).is_err());
        assert!(Precision::F32.check_not_upcast(Precision::Q8).is_err());
    }

    #[test]
    fn capsule_structural_compatibility_uses_ops_state_and_bridge() {
        let sub = sample_sub_moe(ByteSpan { offset: 0, len: 256 });
        let cap = CapsuleManifest {
            content_id: [9u8; 32],
            interface: InterfaceSpec {
                op_graph: sub.op_graph.clone(),
                in_dim: 128, // cross-dimension capsule!
                out_dim: 128,
                width: ExpertWidth::new(32).unwrap(),
                state_spec: StateSpec::Stateless,
                precisions: vec![Precision::Q4],
                route_rate: RouteRate::Token,
            },
            anchor: sub.alignment_anchor.clone(),
            prototypes: vec![RouterPrototype { expert_id: 0, direction: vec![1.0, 0.0], concentration: 0.9 }],
            curve: sub.curve.clone(),
            hints: vec!["code".into()],
        };
        // Identity bridge must reject cross-dimension mount.
        assert!(cap.check_compatible(&sub, &Bridge::Identity).is_err());
        // Procrustes bridge allows cross-dimension mount cleanly.
        let procrustes = Bridge::Procrustes {
            in_proj: ByteSpan { offset: 0, len: 64 },
            out_proj: ByteSpan { offset: 64, len: 64 },
        };
        assert!(cap.check_compatible(&sub, &procrustes).is_ok());
    }

    #[test]
    fn canonical_probe_set_id_is_deterministic_and_extract_overlay_round_trips() {
        let p1 = crate::probe::canonical_v1_id();
        let p2 = crate::probe::canonical_v1_id();
        assert_eq!(p1, p2);
        assert_ne!(p1, [0u8; 32]);

        let dir = std::env::temp_dir().join(format!("mummu-format-capsule-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let base_path = dir.join("base.mummu");
        let cap_path = dir.join("expert0.capsule.mummu");

        let mut writer = MummuWriter::new();
        let h_e0_l0 = writer.push_blob(vec![0x5A; 4096], true);
        let h_e0_l1 = writer.push_blob(vec![0xA5; 4096], true);
        let h_anchor = writer.push_blob(vec![0x33; 256], false);

        writer
            .write_to(&base_path, |at| {
                let mut t0 = BTreeMap::new();
                t0.insert(Precision::Q4, at(h_e0_l0));
                let mut t1 = BTreeMap::new();
                t1.insert(Precision::Q4, at(h_e0_l1));
                let mut sub = sample_sub_moe(at(h_anchor));
                sub.alignment_anchor.probe_set_id = p1;
                Manifest {
                    version: FORMAT_VERSION,
                    model_name: "base".into(),
                    topology: GraphTopology {
                        execution_order: vec!["moe_block_0".into()],
                        sub_moes: vec![sub],
                        norm_tensors: Vec::new(),
                        tokenizer: TokenizerBlock {
                            tokenizer_json: "{}".into(),
                            bos_id: Some(1),
                            eos_ids: vec![2],
                            chat_template: None,
                        },
                    },
                    tensors: vec![
                        TensorEntry { name: "e0_l0".into(), role: TensorRole::ExpertWeight, shape: vec![48, 64], source_native: Precision::Q4, tiers: t0 },
                        TensorEntry { name: "e0_l1".into(), role: TensorRole::ExpertWeight, shape: vec![32, 64], source_native: Precision::Q4, tiers: t1 },
                    ],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .expect("write base");

        let base = MummuFile::open(&base_path).expect("open base");
        base.extract_capsule(
            "moe_block_0",
            0,
            vec![RouterPrototype { expert_id: 0, direction: vec![1.0; 64], concentration: 0.85 }],
            vec!["code".into()],
            &cap_path,
        )
        .expect("extract capsule");

        let cap_file = MummuFile::open(&cap_path).expect("open capsule");
        cap_file.verify_checksum().expect("capsule checksum ok");
        let cap_id = cap_file.manifest().capsules[0].content_id;

        let mut session = OverlaySession::new(base);
        session
            .mount_overlay(cap_file, "moe_block_0", OverlayMode::Replace, Bridge::Identity)
            .expect("mount identity overlay");
        assert_eq!(session.mounts().len(), 1);
        assert_eq!(session.resolve_tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0x5A; 4096][..]);
        assert!(session.unmount(&cap_id));
        assert!(session.mounts().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
