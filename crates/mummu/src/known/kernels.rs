//! What a card needs besides the tunes, in the same file: `CubeCL`'s picks
//! and compiled kernels for one model, and Mummu's own launch picks. A model
//! that meets an empty kernel cache compiles and races for seconds to minutes
//! before its first answer.
//!
//! Compiled kernels are programs, and nothing can check what one does. So
//! this part of a file is only taken where an app hands it over itself
//! ([`import_with_kernels`]), never from a file found beside weights.
//!
//! Kernels are keyed by `CubeCL`'s version, the card's generation and their
//! source: those that do not fit are never looked up, and a kernel this
//! machine compiles itself replaces an imported one.

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use cubecl_environment::bundle::{self, BundleFormat, EmbeddedBundle, ExportOptions};
use cubecl_environment::{bytes::Bytes, environment};
use serde::{Deserialize, Serialize};

use super::{Bundle, Entry, Hardware, Here, Start, stable_hash};

/// More than any model needs, unpacked: what goes on after it is not read.
const MAX_UNPACKED: u64 = 256 << 20;

/// The part of an [`Entry`] this module keeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Kernels {
    /// Launch picks ([`crate::nn::launch`]) by key, the machine a placeholder.
    launches: BTreeMap<String, String>,
    /// A flat `CubeCL` bundle, compressed.
    bundle: String,
    check: String,
}

impl Kernels {
    fn new(launches: BTreeMap<String, String>, bundle: &[u8]) -> Result<Self, String> {
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        let packed = z.write_all(bundle).and_then(|()| z.finish()).map_err(|e| e.to_string())?;
        let mut k = Self { launches, bundle: STANDARD.encode(packed), check: String::new() };
        k.check = k.sum();
        Ok(k)
    }

    fn sum(&self) -> String {
        format!("{:016x}", stable_hash(&[&serde_json::to_vec(&self.launches).unwrap_or_default(), self.bundle.as_bytes()]))
    }

    /// The `CubeCL` bundle, when this part is whole.
    fn unpack(&self) -> Option<Vec<u8>> {
        let packed = (self.check == self.sum()).then(|| STANDARD.decode(&self.bundle).ok())??;
        let mut v = Vec::new();
        flate2::read::GzDecoder::new(&packed[..]).take(MAX_UNPACKED).read_to_end(&mut v).ok()?;
        Some(v)
    }
}

/// A launch pick's form: three small numbers.
fn launch_pick(key: &str, v: &str) -> bool {
    let v: Vec<Option<u32>> = v.split_whitespace().map(|n| n.parse().ok()).collect();
    key.starts_with("launch-") && key.contains(super::MACHINE) && v.len() == 3 && v.iter().all(|n| n.is_some_and(|n| n <= 1 << 16))
}

/// Back to the kernel cache the process had, whatever happens.
struct Restore(std::sync::Arc<str>);
impl Drop for Restore {
    fn drop(&mut self) {
        environment::activate(&*self.0);
    }
}

fn save_to(dir: &Path, file: &str, namespaces: &[&str]) -> Result<Vec<u8>, String> {
    let out = dir.join(file);
    let options = ExportOptions { name: "mummu".into(), namespaces: namespaces.iter().map(ToString::to_string).collect(), format: BundleFormat::Flat, ..Default::default() };
    bundle::export(&[environment::path()], &out, &options).map_err(|e| e.to_string())?;
    let v = std::fs::read(&out).map_err(|e| e.to_string());
    let _ = std::fs::remove_file(&out);
    v
}

fn take_bundle(bytes: Vec<u8>) -> Option<usize> {
    Some(bundle::import(&EmbeddedBundle::open(Bytes::from_bytes_vec(bytes)).ok()?).imported)
}

/// [`super::export`], with what `run` needs of this machine's card: `run`
/// loads the model and has it answer the way an app will. It is run twice,
/// each time on an empty kernel cache of its own: the second knows the picks
/// of the first, and so compiles the kernels that won and no others.
///
/// # Errors
/// `run` failed, or the kernels could not be read back.
pub fn export_with_kernels(path: &Path, run: &mut dyn FnMut() -> Result<(), String>) -> Result<String, String> {
    crate::backend::configure_runtime();
    let _back = Restore(environment::active());
    let dir = std::env::temp_dir();
    let name = |n: u32| format!("mummu-export-{}-{n}", std::process::id());
    let mut fresh = |n: u32, picks: Option<Vec<u8>>| {
        environment::activate(name(n));
        picks.and_then(take_bundle);
        run()?;
        Ok::<_, String>(environment::path())
    };
    let bundle = (|| {
        let a = fresh(1, None)?;
        let picks = save_to(&dir, &name(1), &["autotune"]);
        let b = fresh(2, Some(picks?))?;
        let all = save_to(&dir, &name(2), &[]);
        for db in [a, b] {
            for end in ["", "-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{end}", db.display()));
            }
        }
        all
    })()?;
    let id = crate::auto::file_id(path);
    let here = Here::new();
    let launches = crate::nn::launch::picks()
        .into_iter()
        .map(|(k, v)| (here.template(&crate::persist::name_of(&k), &id), v))
        .filter(|(k, v)| launch_pick(k, v))
        .collect();
    let mut b = super::save(&here, &id, path);
    if !b.machines.iter().any(|e| e.hardware == here.hardware) {
        // A model with nothing to tune.
        b.machines.insert(0, Entry::new(&id, here.hardware.clone(), BTreeMap::new()));
    }
    let kernels = Kernels::new(launches, &bundle)?;
    b.machines.iter_mut().filter(|e| e.hardware == here.hardware).for_each(|e| e.kernels = Some(kernels.clone()));
    Ok(b.text())
}

/// [`super::import`], and the kernels and picks the file has for this
/// machine's card ([`export_with_kernels`]). For a file the app brought
/// itself: these are programs, and they are not checked. Also says how many
/// kernels and picks were new here.
///
/// # Errors
/// It is not a file of known tunes.
pub fn import_with_kernels(text: &str) -> Result<(Start, usize), String> {
    let start = super::import(text)?;
    let b = Bundle::parse(text)?;
    let here = Here::new();
    let Some((e, k)) = mine(&b, &here.hardware) else { return Ok((start, 0)) };
    let Some(bytes) = k.unpack() else { return Ok((start, 0)) };
    crate::backend::configure_runtime();
    let mut new = take_bundle(bytes).unwrap_or(0);
    if e.hardware.same_processor(&here.hardware) {
        for (t, v) in k.launches.iter().filter(|(t, v)| launch_pick(t, v)) {
            let key = here.key(t, &b.weights);
            if crate::persist::peek(&key).is_none() {
                crate::persist::note(&key, v);
                new += 1;
            }
        }
    }
    Ok((start, new))
}

/// The entry with kernels for the card of `h`, one of the same machine first.
fn mine<'a>(b: &'a Bundle, h: &Hardware) -> Option<(&'a Entry, &'a Kernels)> {
    let of = || b.machines.iter().filter(|e| !h.gpus.is_empty() && e.hardware.gpus == h.gpus).filter_map(|e| Some((e, e.kernels.as_ref()?)));
    of().find(|(e, _)| e.hardware.same_processor(h)).or_else(|| of().next())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_part_is_left_out() {
        let key = format!("launch-a-v1-{}-Cuda_0_-1x2", super::super::MACHINE);
        let k = Kernels::new([(key.clone(), "1 2 3".to_string())].into(), b"kernels").unwrap();
        assert_eq!(k.unpack().as_deref(), Some(&b"kernels"[..]));
        let mut other = k.clone();
        other.launches.insert(key.clone(), "1 2 4".into());
        assert!(other.unpack().is_none());
        let mut cut = k;
        cut.bundle.truncate(4);
        assert!(cut.unpack().is_none());
        assert!(launch_pick(&key, "4 1 0"));
        for bad in ["", "1 2", "1 2 x", "1 2 3 4", "1 2 99999999"] {
            assert!(!launch_pick(&key, bad), "{bad}");
        }
        assert!(!launch_pick("knobs-v1", "1 2 3"));
        assert!(take_bundle(b"kernels".to_vec()).is_none());
    }

    /// Tunes keep their meaning for a reader that knows no kernels, and the
    /// other way round.
    #[test]
    fn an_entry_without_kernels_says_nothing_of_them() {
        let e = Entry::new("00000000000000d1", Hardware::mine().clone(), BTreeMap::new());
        let text = serde_json::to_string(&e).unwrap();
        assert!(!text.contains("kernels"));
        let mut with = e.clone();
        with.kernels = Some(Kernels::new(BTreeMap::new(), b"x").unwrap());
        assert_eq!(with.sum("00000000000000d1"), e.check, "the tunes' own check");
        assert!(serde_json::from_str::<Entry>(&serde_json::to_string(&with).unwrap()).unwrap().kernels.is_some());
    }
}
