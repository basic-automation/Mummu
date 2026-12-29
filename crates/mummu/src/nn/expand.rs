//! **Expand**: repeat rows by integer counts (row `i` appears `counts[i]`
//! times, in order). A gather from counts — the same gather the expert
//! pool dispatches tokens with ([`index_upload`] is the one upload both
//! use). Kokoro's duration alignment is this op (`d @ pred_aln_trg` with a
//! hard alignment); any model that upsamples a sequence by per-row lengths
//! uses it through [`crate::onboard::Block::Expand`], with the rounding of
//! lengths to counts its own ordinary step ([`crate::onboard::Block::Counts`]).

use burn::tensor::{Device, Int, Tensor, TensorData};

/// The gather indices of `counts`: `i` repeated `counts[i]` times.
#[must_use]
pub fn indices(counts: &[u32]) -> Vec<i32> {
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let mut idx = Vec::with_capacity(total);
    for (i, &c) in counts.iter().enumerate() {
        idx.extend(std::iter::repeat_n(i32::try_from(i).expect("row index fits i32"), c as usize));
    }
    idx
}

/// Row indices as a device index tensor: the one gather upload, shared by
/// expand and the expert pool's token dispatch.
#[must_use]
pub fn index_upload(device: &Device, idx: Vec<i32>) -> Tensor<1, Int> {
    let n = idx.len();
    Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), (device, crate::backend::int_dtype(device)))
}

/// [`indices`] as a device index tensor beside `like`.
#[must_use]
pub fn index_tensor<const D: usize>(like: &Tensor<D>, counts: &[u32]) -> Tensor<1, Int> {
    index_upload(&like.device(), indices(counts))
}

/// Rows of `x` along `dim` repeated by `counts` (`counts.len()` = the
/// axis length).
#[must_use]
pub fn expand<const D: usize>(x: Tensor<D>, dim: usize, counts: &[u32]) -> Tensor<D> {
    assert_eq!(x.dims()[dim], counts.len(), "expand: one count per row");
    let idx = index_tensor(&x, counts);
    x.select(dim, idx)
}

/// Counts from a float tensor of lengths (rounded half-to-even, at least
/// `min`): what a duration head's lengths become, in the open, before
/// anything repeats rows by them.
#[must_use]
pub fn counts_from(lengths: &[f32], min: u32) -> Vec<u32> {
    lengths.iter().map(|&v| (v.round_ties_even().max(min as f32)) as u32).collect()
}

/// Counts read back from a counts tensor: already whole numbers
/// ([`counts_from`] made them), taken as they stand.
#[must_use]
pub fn counts(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|&v| {
            debug_assert!(v >= 0.0 && v.fract() == 0.0, "counts: {v} is not a count (round lengths with counts_from first)");
            v as u32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_repeat_in_order() {
        assert_eq!(indices(&[2, 0, 3]), vec![0, 0, 2, 2, 2]);
        let dev = crate::backend::cpu_device();
        let x = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]), &dev);
        let y: Vec<f32> = expand(x, 0, &[1, 2, 0]).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(y, vec![1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
        assert_eq!(counts_from(&[0.2, 2.5, 3.5], 1), vec![1, 2, 4]);
        assert_eq!(counts(&[1.0, 2.0, 4.0]), vec![1, 2, 4]);
        // The shared upload gathers the rows expand names.
        let rows: Vec<f32> = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]), &dev)
            .select(0, index_upload(&dev, indices(&[0, 2])))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(rows, vec![3.0, 4.0, 3.0, 4.0]);
    }
}
