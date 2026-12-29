//! An encoder-decoder file as the two models it holds. Its header names the
//! tensors of one half `enc.` and of the other `dec.`, and their metadata
//! `{arch}.encoder.` and `{arch}.decoder.`; each half on its own is a header
//! like any other, so the one detector and builder take it from there.

use crate::gguf::{GgufFile, GgufShard, GgufTensorInfo};

/// Which half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Half {
    Encoder,
    Decoder,
}

impl Half {
    const fn tensors(self) -> &'static str {
        match self {
            Self::Encoder => "enc.",
            Self::Decoder => "dec.",
        }
    }

    const fn keys(self) -> &'static str {
        match self {
            Self::Encoder => "encoder.",
            Self::Decoder => "decoder.",
        }
    }
}

/// The header of `half` of `f`: its own tensors and keys under the plain
/// names, and every key both halves share.
///
/// # Errors
/// `f` has no such half, or a tensor of neither.
pub fn half(f: &GgufFile, half: Half) -> Result<GgufFile, String> {
    let arch = f.architecture().ok_or("the header names no architecture")?;
    let both = [Half::Encoder, Half::Decoder];
    if let Some(t) = f.tensors.iter().find(|t| !both.iter().any(|h| t.name.starts_with(h.tensors()))) {
        return Err(format!("'{}' is in neither the encoder nor the decoder", t.name));
    }
    let metadata = f
        .metadata
        .iter()
        .filter_map(|(k, v)| {
            let key = k.strip_prefix(arch).and_then(|k| k.strip_prefix('.')).and_then(|k| Some((k.strip_prefix(half.keys())?, k)));
            match key {
                Some((own, _)) => Some((format!("{arch}.{own}"), v.clone())),
                None if both.iter().any(|h| k.starts_with(&format!("{arch}.{}", h.keys()))) => None,
                None => Some((k.clone(), v.clone())),
            }
        })
        .collect();
    let out = with_tensors(f, metadata, half.tensors());
    if out.tensors.is_empty() {
        return Err(format!("{arch} has no {half:?}"));
    }
    Ok(out)
}

/// The tensors of `f` named `prefix…`, under the rest of their names, with
/// `metadata`: one model a file of several holds.
#[must_use]
pub fn with_tensors(f: &GgufFile, metadata: Vec<(String, crate::gguf::GgufValue)>, prefix: &str) -> GgufFile {
    let mut out = GgufFile { path: f.path.clone(), version: f.version, metadata, tensors: Vec::new(), alignment: f.alignment, data_offset: f.data_offset, shards: Vec::new() };
    let whole = [GgufShard { path: f.path.clone(), data_offset: f.data_offset, tensors: 0..f.tensors.len(), held: None }];
    for s in if f.shards.is_empty() { &whole[..] } else { &f.shards } {
        let start = out.tensors.len();
        let own = |t: &GgufTensorInfo| t.name.strip_prefix(prefix).map(|n| GgufTensorInfo { name: n.to_string(), ..t.clone() });
        out.tensors.extend(f.tensors[s.tensors.clone()].iter().filter_map(own));
        out.shards.push(GgufShard { tensors: start..out.tensors.len(), ..s.clone() });
    }
    out
}
