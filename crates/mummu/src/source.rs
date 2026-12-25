//! Which weights a model was made from.
//!
//! A folder keeps its name when the user puts another file in it, so neither
//! a path nor a model's name says what was loaded. [`SourceId`] does: it is
//! taken from the content of the files a load reads. Whatever is kept of a
//! model (the resident graph, a running batch, its vocabulary table, its
//! vision tower, its `.mummu` pack) keeps the id it was made from, and is
//! the asked model's exactly when the two are equal.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use sha2::{Digest, Sha256};

/// Read whole from the front of a file: every GGUF header fits, with its
/// vocabulary and its chat template.
const HEAD: u64 = 32 << 20;
/// Read of the rest: this many windows, spread evenly from its first byte to
/// its last.
const WINDOWS: u64 = 256;
const WINDOW: u64 = 16 << 10;

/// What a file's times can tell apart, with room to spare.
const TICK: Duration = Duration::from_secs(2);

/// The identity of the files a model is loaded from. Equal for a copy of
/// them under any name; another one for any other weights, also of the same
/// size.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct SourceId(String);

/// While this stands, a file is taken to be the same. Size and time do not
/// tell two files apart: both can be written within one tick of the clock,
/// and a copy can keep its old time. So it is also which file it is on the
/// disk, and when the system last changed anything about it, which nobody
/// can set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Stamp {
    len: u64,
    modified: Option<SystemTime>,
    /// Device, inode, and the seconds and nanoseconds of the last change.
    #[cfg(unix)]
    file: (u64, u64, i64, i64),
    #[cfg(not(unix))]
    file: Option<SystemTime>,
}

impl Stamp {
    pub(crate) fn of(m: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::MetadataExt as _;
            (m.dev(), m.ino(), m.ctime(), m.ctime_nsec())
        };
        #[cfg(not(unix))]
        let file = m.created().ok();
        Self { len: m.len(), modified: m.modified().ok(), file }
    }

    /// Of the file at `path` now; `None`: there is none.
    pub(crate) fn at(path: &Path) -> Option<Self> {
        std::fs::metadata(path).ok().map(|m| Self::of(&m))
    }

    /// Was the file last touched long enough ago that touching it again
    /// must change this?
    fn settled(&self) -> bool {
        let old = |t: SystemTime| t.elapsed().is_ok_and(|age| age > TICK);
        #[cfg(unix)]
        let changed = u64::try_from(self.file.2).ok().map(|s| SystemTime::UNIX_EPOCH + Duration::from_secs(s));
        #[cfg(not(unix))]
        let changed = self.file;
        self.modified.is_some_and(old) && changed.is_some_and(old)
    }
}

impl SourceId {
    /// The identity of `files`, in this order. A file is read again only
    /// when it changed on disk. One that cannot be read counts as
    /// missing: the load that wants it says why.
    #[must_use]
    pub fn of(files: &[PathBuf]) -> Self {
        if let [one] = files {
            return Self(content(one));
        }
        let mut h = Sha256::new();
        for f in files {
            h.update(content(f));
        }
        Self(hex(h))
    }

    /// Enough of it to name a directory by.
    pub(crate) fn short(&self) -> &str {
        self.0.get(..12).unwrap_or(&self.0)
    }
}

fn hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn content(path: &Path) -> String {
    static SEEN: Mutex<Option<HashMap<PathBuf, (Stamp, String)>>> = Mutex::new(None);
    let seen = || SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(now) = Stamp::at(path)
        && let Some((then, id)) = seen().get_or_insert_default().get(path)
        && *then == now
    {
        return id.clone();
    }
    // The stamp is of the file that is read, whatever the path leads to by
    // then, and stands only if nothing touched it meanwhile.
    let Ok((id, before, after)) = std::fs::File::open(path).and_then(|mut f| {
        let before = Stamp::of(&f.metadata()?);
        let id = digest(&mut f, before.len, HEAD)?;
        Ok((id, before, Stamp::of(&f.metadata()?)))
    }) else {
        return "missing".into();
    };
    // A file written a moment ago can be written again without its time
    // moving: it is not remembered yet.
    if before == after && before.settled() {
        seen().get_or_insert_default().insert(path.to_path_buf(), (before, id.clone()));
    }
    id
}

/// Of `len` bytes: their count, the first `head`, and [`WINDOWS`] of the rest.
fn digest(f: &mut (impl Read + Seek), len: u64, head: u64) -> std::io::Result<String> {
    let mut h = Sha256::new();
    h.update(len.to_le_bytes());
    let mut chunk = vec![0u8; 1 << 20];
    let mut add = |at: u64, bytes: u64| -> std::io::Result<()> {
        f.seek(SeekFrom::Start(at))?;
        let mut from = f.by_ref().take(bytes);
        loop {
            match from.read(&mut chunk)? {
                0 => return Ok(()),
                n => h.update(&chunk[..n]),
            }
        }
    };
    if len <= head + WINDOWS * WINDOW {
        add(0, len)?;
    } else {
        add(0, head)?;
        let last = len - WINDOW - head;
        for i in 0..WINDOWS {
            add(head + u64::try_from(u128::from(last) * u128::from(i) / u128::from(WINDOWS - 1)).unwrap_or(last), WINDOW)?;
        }
    }
    Ok(hex(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_id_is_the_content_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("mummu-source-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let [a, b] = ["a", "b"].map(|n| dir.join(n));
        let of = |f: &PathBuf| SourceId::of(std::slice::from_ref(f));
        std::fs::write(&a, b"one").unwrap();
        std::fs::write(&b, b"one").unwrap();
        let first = of(&a);
        assert_eq!(first, of(&b), "a copy");
        std::fs::write(&a, b"two").unwrap();
        assert_ne!(first, of(&a), "another content of the same size, written at once");
        assert_ne!(SourceId::of(&[a.clone(), b.clone()]), SourceId::of(&[b.clone(), a]));
        // Old enough to be remembered, and replaced after that.
        let old = std::fs::File::options().write(true).open(&b).unwrap();
        old.set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
        assert_eq!((of(&b), of(&b)), (first.clone(), first.clone()));
        std::fs::write(&b, b"six").unwrap();
        assert_ne!(first, of(&b));
        std::fs::remove_file(&b).unwrap();
        assert_eq!(of(&b), of(&dir.join("never")));
        // Only the file itself tells these apart: one size, one time.
        let time = SystemTime::now() - Duration::from_secs(60);
        let put = |text: &str| {
            let part = dir.join("part");
            std::fs::write(&part, text).unwrap();
            std::fs::File::options().write(true).open(&part).unwrap().set_modified(time).unwrap();
            std::fs::rename(&part, &b).unwrap();
            (Stamp::at(&b).unwrap(), of(&b))
        };
        let (one, two) = (put("one"), put("two"));
        assert_eq!((one.0.len, one.0.modified), (two.0.len, two.0.modified));
        assert!(one.0 != two.0 && one.1 != two.1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_large_file_is_told_by_its_head_its_end_and_windows_between() {
        let len = 2 * WINDOWS * WINDOW;
        let of = |change: Option<u64>| {
            let mut bytes = vec![7u8; usize::try_from(len).unwrap()];
            if let Some(at) = change {
                bytes[usize::try_from(at).unwrap()] = 8;
            }
            digest(&mut std::io::Cursor::new(bytes), len, 1024).unwrap()
        };
        let plain = of(None);
        assert_eq!(plain, of(None));
        for at in [0, 1023, 1024, len - WINDOW, len - 1] {
            assert_ne!(plain, of(Some(at)), "{at}");
        }
        // A fine-tune touches some tensor in every layer: any stretch of two
        // steps holds a window.
        let step = (len - 1024) / (WINDOWS - 1);
        assert!((0..2 * step).step_by(1024).any(|d| of(Some(len / 2 + d)) != plain));
    }
}
