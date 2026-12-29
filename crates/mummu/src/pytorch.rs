//! `PyTorch` state dicts (`.pth`, `.pt`, `.bin`) as payloads for the one
//! loader: each tensor's name, shape and type at once, its values only when
//! they are asked for. A pickle may lay a tensor out in strides of a storage
//! others share, so values are read in order instead of mapped, and a loader
//! that takes one tensor after the other never holds the file beside the
//! model it builds from it.

use std::path::Path;
use std::sync::Arc;

use burn::tensor::{DType, TensorData};

use crate::gguf::GgmlType;

/// One tensor of a state dict.
#[derive(Clone)]
pub struct Entry {
    pub name: String,
    /// Row-major, as `PyTorch` prints it.
    pub shape: Vec<usize>,
    /// `None`: not a float (a buffer of indices).
    pub dtype: Option<GgmlType>,
    /// Read from the file each time it is asked for.
    pub(crate) data: Arc<dyn Fn() -> Result<TensorData, String> + Send + Sync>,
}

impl Entry {
    fn read(&self) -> Result<TensorData, String> {
        if self.dtype.is_none() {
            return Err(format!("'{}' holds no floats", self.name));
        }
        let data = (self.data)().map_err(|e| format!("{}: {e}", self.name))?;
        Ok(if data.dtype == DType::F64 { data.convert::<f32>() } else { data })
    }

    /// Its values.
    ///
    /// # Errors
    /// It holds no floats, or the file cannot be read.
    pub fn values(&self) -> Result<Vec<f32>, String> {
        self.read()?.convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{}: {e:?}", self.name))
    }

    /// Add its bytes, of its [`Self::dtype`], to `to`.
    ///
    /// # Errors
    /// See [`Self::values`].
    pub fn append(&self, to: &mut Vec<u8>) -> Result<(), String> {
        to.extend_from_slice(self.read()?.as_bytes());
        Ok(())
    }
}

/// The tensors of a state dict file.
pub struct StateDict {
    /// Sorted by name: a pickle's order does not survive its reader.
    pub tensors: Vec<Entry>,
}

impl StateDict {
    /// Read the table of the state dict at `path`; nested dicts' keys are
    /// joined by dots. Doubles are given as `f32`.
    ///
    /// # Errors
    /// A file that is no pickle of tensors.
    pub fn open(path: &Path) -> Result<Self, String> {
        let reader = burn_store::pytorch::PytorchReader::new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut tensors: Vec<Entry> = reader
            .into_tensors()
            .into_iter()
            .map(|(name, t)| {
                let dtype = match t.dtype {
                    DType::F32 | DType::F64 => Some(GgmlType::F32),
                    DType::F16 => Some(GgmlType::F16),
                    DType::BF16 => Some(GgmlType::BF16),
                    _ => None,
                };
                let shape = t.shape.to_vec();
                let data = Arc::new(move || burn_store::bridge::to_data(&t).map_err(|e| format!("{e:?}")));
                Entry { name, shape, dtype, data }
            })
            .collect();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self { tensors })
    }
}
