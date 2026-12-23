//! `PyTorch` state dicts (`.pth`, `.pt`, `.bin`) as payloads for the one
//! loader: each tensor's name, shape, type and bytes. A pickle may lay a
//! tensor out in strides of a storage others share, so the bytes are read in
//! once, in order, instead of mapped.

use std::path::Path;
use std::sync::Arc;

use burn::tensor::DType;

use crate::gguf::GgmlType;

/// One tensor of a state dict.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    /// Row-major, as `PyTorch` prints it.
    pub shape: Vec<usize>,
    /// `None`: not a float (a buffer of indices).
    pub dtype: Option<GgmlType>,
    /// Where its values begin in [`StateDict::bytes`].
    pub at: usize,
}

/// A state dict in memory.
#[derive(Debug)]
pub struct StateDict {
    /// Sorted by name: a pickle's order does not survive its reader.
    pub tensors: Vec<Entry>,
    pub bytes: Arc<Vec<u8>>,
}

impl StateDict {
    /// The values of `t`.
    ///
    /// # Errors
    /// It holds no floats.
    pub fn values(&self, t: &Entry) -> Result<Vec<f32>, String> {
        let kind = t.dtype.ok_or_else(|| format!("'{}' holds no floats", t.name))?;
        let len = t.shape.iter().product::<usize>() * usize::try_from(kind.bytes_per_block()).map_err(|e| e.to_string())?;
        crate::gguf::dequantize(kind, &self.bytes[t.at..t.at + len])
    }

    /// Read the state dict at `path`; nested dicts' keys are joined by dots.
    /// Doubles are kept as `f32`.
    ///
    /// # Errors
    /// A file that is no pickle of tensors.
    pub fn open(path: &Path) -> Result<Self, String> {
        let bad = |e: String| format!("{}: {e}", path.display());
        let reader = burn_store::pytorch::PytorchReader::new(path).map_err(|e| bad(e.to_string()))?;
        let mut all: Vec<_> = reader.into_tensors().into_iter().collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        let (mut tensors, mut bytes) = (Vec::with_capacity(all.len()), Vec::new());
        for (name, t) in all {
            let mut data = burn_store::bridge::into_data(t).map_err(|e| bad(format!("{name}: {e:?}")))?;
            if data.dtype == DType::F64 {
                data = data.convert::<f32>();
            }
            let dtype = match data.dtype {
                DType::F32 => Some(GgmlType::F32),
                DType::F16 => Some(GgmlType::F16),
                DType::BF16 => Some(GgmlType::BF16),
                _ => None,
            };
            let at = bytes.len();
            if dtype.is_some() {
                bytes.extend_from_slice(data.as_bytes());
            }
            tensors.push(Entry { name, shape: data.shape.to_vec(), dtype, at });
        }
        Ok(Self { tensors, bytes: Arc::new(bytes) })
    }
}
