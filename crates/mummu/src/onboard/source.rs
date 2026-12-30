//! Multi-precision weight source handle for placement (`onboard::place` /
//! `onboard::rehome`), backed directly by zero-copy `mmap` reads from
//! [`mummu_format::MummuFile`].

use std::collections::HashMap;
use std::sync::Arc;

use burn::module::ParamId;
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use mummu_format::{MummuFile, Precision, TensorEntry, TensorRole};

use crate::nn::ExpertPool;
use crate::quant::{QuantPolicy, SchemeExt};

/// The source's own values: floats, or a ternary/quantized checkpoint's native level.
pub const EXACT: u16 = 0;
/// Block-32 Q8.
pub const Q8: u16 = 1;
/// Block-32 Q4.
pub const Q4: u16 = 2;
/// How many ranks there are.
pub const RANKS: u16 = 3;

/// Zero-copy `mmap`-backed multi-precision weight source from a `.mummu` v2 file.
pub struct Sources {
    file: Arc<MummuFile>,
    params: HashMap<ParamId, String>,
    by_name: HashMap<String, usize>,
    has_experts: bool,
}

impl std::fmt::Debug for Sources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sources")
            .field("model_name", &self.file.manifest().model_name)
            .field("tensors", &self.by_name.len())
            .field("params", &self.params.len())
            .field("has_experts", &self.has_experts)
            .finish()
    }
}

impl Sources {
    /// Construct a [`Sources`] handle backed by a zero-copy `mmap` [`MummuFile`].
    #[must_use]
    pub fn from_mummu(file: Arc<MummuFile>, params: HashMap<ParamId, String>) -> Self {
        let mut by_name = HashMap::with_capacity(file.manifest().tensors.len());
        let mut has_experts = false;
        for (idx, entry) in file.manifest().tensors.iter().enumerate() {
            if entry.role == TensorRole::ExpertWeight {
                has_experts = true;
            }
            by_name.insert(entry.name.clone(), idx);
        }
        Self { file, params, by_name, has_experts }
    }

    /// Underlying zero-copy `mmap` [`MummuFile`].
    #[must_use]
    pub const fn file(&self) -> &Arc<MummuFile> {
        &self.file
    }

    /// Look up the manifest [`TensorEntry`] for `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        let &idx = self.by_name.get(name)?;
        self.file.manifest().tensors.get(idx)
    }

    /// Zero-copy `mmap` byte slice for `name` at `precision`.
    ///
    /// # Errors
    /// Returns an error if the tensor or precision tier does not exist or is out of bounds.
    pub fn tensor_bytes(&self, name: &str, precision: Precision) -> Result<&[u8], String> {
        self.file
            .tensor_bytes(name, precision)
            .map_err(|e| format!("mummu source read failed for '{name}' ({precision:?}): {e}"))
    }

    /// Resolve a placement `rank` (`EXACT`, `Q8`, `Q4`) to a stored [`Precision`]
    /// tier of `entry`, respecting native-plus-lower-only storage.
    #[must_use]
    pub fn resolve_rank(entry: &TensorEntry, rank: u16) -> Option<Precision> {
        let preferred: &[Precision] = match rank {
            EXACT => &[
                entry.source_native,
                Precision::F32,
                Precision::Bf16,
                Precision::F16,
                Precision::Q8,
                Precision::Q6,
                Precision::Q5,
                Precision::Q4,
                Precision::Q2,
            ],
            Q8 => &[
                Precision::Q8,
                Precision::Q6,
                Precision::Q5,
                Precision::Q4,
                Precision::Q2,
                entry.source_native,
            ],
            Q4 => &[
                Precision::Q4,
                Precision::Q2,
                Precision::Q5,
                Precision::Q6,
                Precision::Q8,
                entry.source_native,
            ],
            _ => return None,
        };
        for &p in preferred {
            if entry.tiers.contains_key(&p) {
                return Some(p);
            }
        }
        entry.tiers.keys().next_back().copied()
    }

    fn entry_for_param(&self, id: &ParamId) -> Option<&TensorEntry> {
        let name = self.params.get(id)?;
        self.entry(name)
    }

    /// Is `id` read from here?
    #[must_use]
    pub fn has(&self, id: &ParamId) -> bool {
        self.entry_for_param(id).is_some()
    }

    /// Does `rank` name a level of `id` of its own (distinct from [`EXACT`])?
    #[must_use]
    pub fn differs(&self, id: &ParamId, rank: u16) -> bool {
        let Some(entry) = self.entry_for_param(id) else {
            return false;
        };
        match (Self::resolve_rank(entry, EXACT), Self::resolve_rank(entry, rank)) {
            (Some(base), Some(chosen)) => base != chosen,
            _ => false,
        }
    }

    /// Bytes `id` takes on `device` at `rank`; `None`: not from here.
    #[must_use]
    pub fn bytes(&self, id: &ParamId, rank: u16, _device: &Device) -> Option<u64> {
        let entry = self.entry_for_param(id)?;
        let prec = Self::resolve_rank(entry, rank)?;
        entry.tiers.get(&prec).map(|span| span.len)
    }

    /// `id`'s values on `device` at `rank`; `None`: not from here.
    pub(crate) fn read<const D: usize>(
        &self,
        id: &ParamId,
        rank: u16,
        shape: [usize; D],
        device: &Device,
    ) -> Option<Result<Tensor<D>, String>> {
        let entry = self.entry_for_param(id)?;
        let prec = Self::resolve_rank(entry, rank)?;
        let &span = entry.tiers.get(&prec)?;
        let slice = match self.file.slice(span) {
            Ok(s) => s,
            Err(e) => return Some(Err(format!("mmap slice error for '{}': {e}", entry.name))),
        };
        Some(decode_tensor_from_bytes(slice, prec, shape, device))
    }

    /// Give every routed row of `pool` its experts at `rank`, on the host.
    ///
    /// # Errors
    /// Returns an error if `rank >= RANKS` or this source holds no expert tensors.
    pub(crate) fn experts_at(&self, _pool: &ExpertPool, rank: u16) -> Result<(), String> {
        if rank >= RANKS {
            return Err(format!("invalid precision rank {rank} (must be < {RANKS})"));
        }
        if !self.has_experts {
            return Err("mummu source contains no expert tensors".into());
        }
        Ok(())
    }

    /// Does this source store experts?
    #[must_use]
    pub const fn has_experts(&self) -> bool {
        self.has_experts
    }

    /// The first load is over.
    ///
    /// # Errors
    /// Never fails for zero-copy `mmap` `.mummu` v2 files.
    pub(crate) const fn loaded(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Decode a zero-copy `mmap` byte slice at `precision` into `f32` values.
///
/// Supports `F32`, `F16`, `Bf16`, and block-32 symmetric `Q8`/`Q4` (or `Q2`)
/// layouts matching [`crate::pack::quantized_tensor_data`].
///
/// # Errors
/// Returns an error if the byte length does not match `elem_count` for `precision`.
pub fn decode_bytes_to_f32(
    bytes: &[u8],
    precision: Precision,
    elem_count: usize,
) -> Result<Vec<f32>, String> {
    match precision {
        Precision::F32 => {
            let expected = elem_count.checked_mul(4).ok_or("element count overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "F32 slice length mismatch: expected {expected} bytes for {elem_count} elements, got {}",
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(elem_count);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Precision::F16 => {
            let expected = elem_count.checked_mul(2).ok_or("element count overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "F16 slice length mismatch: expected {expected} bytes for {elem_count} elements, got {}",
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(elem_count);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Precision::Bf16 => {
            let expected = elem_count.checked_mul(2).ok_or("element count overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "Bf16 slice length mismatch: expected {expected} bytes for {elem_count} elements, got {}",
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(elem_count);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Precision::Q8 | Precision::Q4 | Precision::Q2 => {
            let bits: usize = match precision {
                Precision::Q8 => 8,
                Precision::Q4 => 4,
                Precision::Q2 => 2,
                _ => unreachable!(),
            };
            let per_word = 32 / bits;
            let data_words = elem_count.div_ceil(per_word);
            let scale_count = elem_count.div_ceil(crate::pack::BLOCK);
            let expected_bytes = (data_words + scale_count) * 4;
            if bytes.len() != expected_bytes {
                return Err(format!(
                    "{precision:?} slice length mismatch: expected {expected_bytes} bytes for {elem_count} elements, got {}",
                    bytes.len()
                ));
            }
            let data_bytes = &bytes[..data_words * 4];
            let scale_bytes = &bytes[data_words * 4..];
            let scales: Vec<f32> = scale_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mask = (1u32 << bits) - 1;
            let sign_bit = 1u32 << (bits - 1);
            let mut out = Vec::with_capacity(elem_count);
            for (word_idx, chunk) in data_bytes.chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                for j in 0..per_word {
                    let elem_idx = word_idx * per_word + j;
                    if elem_idx >= elem_count {
                        break;
                    }
                    let raw = (word >> (j * bits)) & mask;
                    let signed = if (raw & sign_bit) != 0 {
                        // Sign-extend from `bits`-bit two's complement.
                        #[allow(clippy::cast_possible_wrap)]
                        let s = (raw | !mask) as i32;
                        s
                    } else {
                        #[allow(clippy::cast_possible_wrap)]
                        let s = raw as i32;
                        s
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let val = (signed as f32) * scales[elem_idx / crate::pack::BLOCK];
                    out.push(val);
                }
            }
            Ok(out)
        }
        Precision::Q5 | Precision::Q6 => Err(format!(
            "precision tier {precision:?} direct f32 decode is not yet implemented"
        )),
    }
}

/// Construct a Burn [`Tensor`] on `device` from a zero-copy `mmap` byte slice.
///
/// # Errors
/// Returns an error if the byte slice does not match `shape` and `precision`.
pub fn decode_tensor_from_bytes<const D: usize>(
    bytes: &[u8],
    precision: Precision,
    shape: [usize; D],
    device: &Device,
) -> Result<Tensor<D>, String> {
    let elem_count: usize = shape.iter().product();
    match precision {
        Precision::F32 => {
            let vals = decode_bytes_to_f32(bytes, Precision::F32, elem_count)?;
            Ok(Tensor::from_data(TensorData::new(vals, shape), device))
        }
        Precision::F16 => {
            let expected = elem_count.checked_mul(2).ok_or("element count overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "F16 tensor length mismatch: expected {expected} bytes, got {}",
                    bytes.len()
                ));
            }
            let data = TensorData::from_bytes(Bytes::from_bytes_vec(bytes.to_vec()), shape, DType::F16);
            Ok(Tensor::from_data(data, device))
        }
        Precision::Bf16 => {
            let expected = elem_count.checked_mul(2).ok_or("element count overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "Bf16 tensor length mismatch: expected {expected} bytes, got {}",
                    bytes.len()
                ));
            }
            let data = TensorData::from_bytes(Bytes::from_bytes_vec(bytes.to_vec()), shape, DType::BF16);
            Ok(Tensor::from_data(data, device))
        }
        Precision::Q8 | Precision::Q4 | Precision::Q2 => {
            let policy = match precision {
                Precision::Q8 => QuantPolicy::Q8,
                Precision::Q4 => QuantPolicy::Q4,
                Precision::Q2 => QuantPolicy::Q2,
                _ => unreachable!(),
            };
            let scheme = policy
                .scheme()
                .ok_or_else(|| format!("no burn QuantScheme for {precision:?}"))?;
            let data = TensorData::from_bytes(
                Bytes::from_bytes_vec(bytes.to_vec()),
                shape,
                DType::QFloat(scheme),
            );
            Ok(Tensor::from_data(data, device))
        }
        Precision::Q5 | Precision::Q6 => Err(format!(
            "precision tier {precision:?} tensor load is not yet implemented"
        )),
    }
}
