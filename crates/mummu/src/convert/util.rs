//! Small pieces the conversion shares: a seeded random order, reading tensors
//! back, token files.

use burn::tensor::{Device, Int, Tensor, TensorData};

/// A seeded random sequence (xorshift64*): the same choices every run.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// `0..n` in a random order.
    pub fn order(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
        v
    }
}

/// A tensor's values, read back.
#[must_use]
pub fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().into_vec::<f32>().expect("f32 values")
}

#[must_use]
pub fn host_int<const D: usize>(t: Tensor<D, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().into_vec::<i64>().expect("integer values")
}

/// `n` rounded up to a multiple of 16: matrix sides (a matmul's inner side
/// and its right operand's columns) padded with zeros to this, so the card's
/// matmuls (async copies need rows aligned to 16 bytes) take any count.
#[must_use]
pub fn pad16(n: usize) -> usize {
    n.next_multiple_of(16)
}

/// Rows of length `w` (`v.len() / w` of them) widened to `pw` with zeros, and
/// `extra` zero rows appended.
#[must_use]
pub fn padded(v: &[f32], w: usize, pw: usize, extra: usize) -> Vec<f32> {
    if w == pw && extra == 0 {
        return v.to_vec();
    }
    let n = if w == 0 { 0 } else { v.len() / w };
    let mut out = vec![0.0f32; (n + extra) * pw];
    for (r, o) in v.chunks(w.max(1)).zip(out.chunks_mut(pw)) {
        o[..w].copy_from_slice(r);
    }
    out
}

#[must_use]
pub fn tensor<const D: usize>(v: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, shape), device)
}

/// [`tensor`] stored f16, made on the host: an f32 copy on the card first
/// would leave its room in the memory pool (the split's curves ran out).
#[must_use]
pub fn tensor_f16<const D: usize>(v: &[f32], shape: [usize; D], device: &Device) -> Tensor<D> {
    let h: Vec<half::f16> = v.iter().map(|&x| half::f16::from_f32(x)).collect();
    Tensor::from_data(TensorData::new(h, shape), device)
}

#[must_use]
pub fn ints<const D: usize>(v: Vec<i64>, shape: [usize; D], device: &Device) -> Tensor<D, Int> {
    Tensor::from_data(TensorData::new(v, shape), device)
}

/// Token ids from a `.npy` file of int32 (numpy's own format, version 1 or 2).
///
/// # Errors
/// The file cannot be read or is not a little-endian int32 array.
pub fn read_npy_i32(path: &std::path::Path) -> Result<Vec<i32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(format!("{} is not a .npy file", path.display()));
    }
    let (len, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let header = std::str::from_utf8(&b[start..start + len]).map_err(|e| e.to_string())?;
    if !header.contains("'<i4'") {
        return Err(format!("{} is not little-endian int32 ({header})", path.display()));
    }
    Ok(b[start + len..].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// `count` passages of `seq` tokens from all over `ids`, `bos` first when
/// the family starts its texts with one.
#[must_use]
pub fn passages(ids: &[i32], seq: usize, count: usize, bos: Option<i32>, rng: &mut Rng) -> Vec<Vec<i32>> {
    let body = seq - usize::from(bos.is_some());
    let runs = ids.len() / body;
    rng.order(runs).into_iter().take(count).map(|r| bos.into_iter().chain(ids[r * body..(r + 1) * body].iter().copied()).collect()).collect()
}

/// Write token ids as a `.npy` file of little-endian int32.
///
/// # Errors
/// The file cannot be written.
pub fn write_npy_i32(path: &std::path::Path, ids: &[i32]) -> Result<(), String> {
    let mut header = format!("{{'descr': '<i4', 'fortran_order': False, 'shape': ({},), }}", ids.len());
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(header.len() as u16).to_le_bytes());
    b.extend_from_slice(header.as_bytes());
    b.extend(ids.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write `ts` as raw little-endian f32, `<dir>/<prefix>.<i>.bin` each.
///
/// # Errors
/// A file cannot be written.
pub fn save_list<const D: usize>(dir: &std::path::Path, prefix: &str, ts: &[Tensor<D>]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    for (i, t) in ts.iter().enumerate() {
        let bytes: Vec<u8> = host(t.clone()).iter().flat_map(|v| v.to_le_bytes()).collect();
        let to = dir.join(format!("{prefix}.{i}.bin"));
        let tmp = to.with_extension("new");
        std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &to).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Read back [`save_list`]'s files, shaped and placed like `like`.
///
/// # Errors
/// A file is missing or holds the wrong number of values.
pub fn load_list<const D: usize>(dir: &std::path::Path, prefix: &str, like: &[Tensor<D>]) -> Result<Vec<Tensor<D>>, String> {
    like.iter()
        .enumerate()
        .map(|(i, t)| {
            let path = dir.join(format!("{prefix}.{i}.bin"));
            let b = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let dims = t.dims();
            if v.len() != dims.iter().product::<usize>() {
                return Err(format!("{} holds {} values, {dims:?} wanted", path.display(), v.len()));
            }
            Ok(tensor(v, dims, &t.device()))
        })
        .collect()
}
