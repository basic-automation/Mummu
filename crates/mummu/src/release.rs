//! Files at plain addresses: what a release host serves under a URL, with
//! no index to ask. The manifest says how long each is and what it hashes
//! to, so a file is checked against that and nothing is used unchecked.
//!
//! A host may limit how large one file is: a [`Release`] is then several
//! [`Part`]s, joined in order. They go one after another into one
//! `<name>.part`, which is also what a stopped download resumes from. A tar
//! is unpacked into the model's folder once its checksum matched.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::hub::{CHUNK_BYTES, HubError, MAX_FILE_BYTES, Progress, hex64, part_path, sha256_hex_of_file};

/// One file as it is served.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Part {
    pub url: String,
    pub bytes: u64,
    /// Lowercase hex.
    pub sha256: String,
}

/// One file of a model, in one part or several.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Release {
    /// What it is called in the model's folder.
    pub name: String,
    /// Of the parts joined, lowercase hex.
    pub sha256: String,
    /// Is it a tar, whose files go into the model's folder? A tar that holds
    /// one folder and nothing else gives that folder's files.
    #[serde(default)]
    pub unpack: bool,
    pub parts: Vec<Part>,
}

/// Is `url` one to download from? Tests serve theirs from this machine.
fn allowed(url: &str) -> bool {
    url.starts_with("https://") || cfg!(test) && url.starts_with("http://127.0.0.1:")
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> HubError + '_ {
    |e| HubError::Io { path: path.to_path_buf(), reason: e.to_string() }
}

impl Release {
    /// Its length, joined.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.parts.iter().fold(0, |n, p| n.saturating_add(p.bytes))
    }

    /// # Errors
    /// A message when the name is not one plain file name, a checksum is not
    /// 64 lowercase hex digits, there is no part, a part is empty or not at
    /// an https address, all of it is longer than a model file may be, or
    /// the one part and the whole have different checksums.
    pub fn validate(&self) -> Result<(), String> {
        let name = &self.name;
        if name.starts_with('.') || !crate::manage::is_safe_component(name) {
            return Err(format!("bad file name {name:?}"));
        }
        if self.parts.is_empty() {
            return Err(format!("{name}: no parts"));
        }
        if !is_sha256(&self.sha256) || !self.parts.iter().all(|p| is_sha256(&p.sha256)) {
            return Err(format!("{name}: a checksum is 64 lowercase hex digits"));
        }
        if let Some(p) = self.parts.iter().find(|p| p.bytes == 0 || !allowed(&p.url)) {
            return Err(format!("{name}: a part has a size and an https address, not {} bytes at {:?}", p.bytes, p.url));
        }
        if self.bytes() > MAX_FILE_BYTES {
            return Err(format!("{name}: {} bytes is more than a model file may have", self.bytes()));
        }
        if let [only] = &self.parts[..]
            && only.sha256 != self.sha256
        {
            return Err(format!("{name}: its one part has another checksum than the whole"));
        }
        Ok(())
    }

    /// Put it into `dir`, checked. What is there already and matches stays;
    /// a stopped download goes on where it stopped.
    ///
    /// # Errors
    /// [`HubError::Http`] when the address does not answer or the stream
    /// breaks; [`HubError::Incomplete`] when it is shorter (what came is kept
    /// to go on from) or longer than the manifest says; [`HubError::Corrupt`]
    /// when a checksum does not match (what does not match is dropped);
    /// [`HubError::Io`] when a file cannot be written, or a tar holds
    /// anything but plain files and folders inside itself.
    ///
    /// # Panics
    /// When it does not pass [`Self::validate`].
    pub fn fetch(&self, dir: &Path, on_progress: &mut impl FnMut(Progress<'_>)) -> Result<(), HubError> {
        if let Err(e) = self.validate() {
            panic!("fetch of an invalid release file: {e}");
        }
        std::fs::create_dir_all(dir).map_err(io(dir))?;
        let dest = dir.join(&self.name);
        if self.unpack && unpacked(&self.listed(dir), dir, &self.sha256) {
            return Ok(());
        }
        // A file of the right length was maybe put there by hand.
        let there = std::fs::metadata(&dest).is_ok_and(|m| m.len() == self.bytes());
        if !(there && sha256_hex_of_file(&dest)? == self.sha256) {
            self.download(&dest, on_progress)?;
        }
        if self.unpack {
            unpack(&dest, dir, &self.sha256, &self.listed(dir))?;
            std::fs::remove_file(&dest).map_err(io(&dest))?;
        }
        Ok(())
    }

    /// Where the list of what a tar left in `dir` is.
    fn listed(&self, dir: &Path) -> PathBuf {
        dir.join(format!(".{}.unpacked", self.name))
    }

    /// The parts, one after another, into `<dest>.part`; checked, then `dest`.
    fn download(&self, dest: &Path, on_progress: &mut impl FnMut(Progress<'_>)) -> Result<(), HubError> {
        let path = part_path(dest);
        let file = File::options().read(true).write(true).create(true).truncate(false).open(&path).map_err(io(&path))?;
        let mut to = Joined { len: file.metadata().map_err(io(&path))?.len(), file, path, whole: Sha256::new(), total: self.bytes(), name: &self.name };
        let mut start = 0;
        for p in &self.parts {
            to.part(p, start, on_progress)?;
            start += p.bytes;
        }
        // Longer than all parts: it was never ours.
        to.cut(start)?;
        let computed = hex64(&to.whole.finalize());
        to.file.sync_all().map_err(io(&to.path))?;
        drop(to.file);
        if computed != self.sha256 {
            std::fs::remove_file(&to.path).map_err(io(&to.path))?;
            return Err(HubError::Corrupt { url: self.name.clone(), expected: self.sha256.clone(), computed });
        }
        std::fs::rename(&to.path, dest).map_err(io(dest))
    }
}

/// The file the parts go into.
struct Joined<'a> {
    file: File,
    path: PathBuf,
    len: u64,
    /// Over the parts so far.
    whole: Sha256,
    total: u64,
    name: &'a str,
}

impl Joined<'_> {
    fn cut(&mut self, to: u64) -> Result<(), HubError> {
        if self.len > to {
            self.file.set_len(to).map_err(io(&self.path))?;
            self.len = to;
        }
        Ok(())
    }

    /// Part `p`, which begins at `start`: what is there of it is hashed, the
    /// rest streamed.
    fn part(&mut self, p: &Part, start: u64, on_progress: &mut impl FnMut(Progress<'_>)) -> Result<(), HubError> {
        let before = self.whole.clone();
        let mut hash = Sha256::new();
        let mut have = self.len.saturating_sub(start).min(p.bytes);
        self.file.seek(SeekFrom::Start(start)).map_err(io(&self.path))?;
        let mut buf = vec![0u8; CHUNK_BYTES];
        let mut left = have;
        while left > 0 {
            let want = usize::try_from(left).map_or(CHUNK_BYTES, |l| l.min(CHUNK_BYTES));
            self.file.read_exact(&mut buf[..want]).map_err(io(&self.path))?;
            hash.update(&buf[..want]);
            self.whole.update(&buf[..want]);
            left -= want as u64;
        }
        if have == p.bytes {
            if hex64(&hash.clone().finalize()) == p.sha256 {
                return Ok(());
            }
            // All there and wrong: again from its start.
            (have, hash, self.whole) = (0, Sha256::new(), before.clone());
        }
        self.cut(start + have)?;

        let failed = |reason: String| HubError::Http { url: p.url.clone(), reason };
        let agent: ureq::Agent = ureq::Agent::config_builder().https_only(!cfg!(test)).build().into();
        let mut req = agent.get(&p.url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        let mut resp = req.call().map_err(|e| failed(e.to_string()))?;
        if have > 0 && resp.status() != 206 {
            // The host starts over whatever was asked: so do we.
            (have, hash, self.whole) = (0, Sha256::new(), before.clone());
            self.cut(start)?;
        }
        self.file.seek(SeekFrom::Start(start + have)).map_err(io(&self.path))?;
        // One byte more than there should be is enough to know.
        let mut body = resp.body_mut().as_reader().take(p.bytes - have + 1);
        loop {
            let n = body.read(&mut buf).map_err(|e| failed(e.to_string()))?;
            if n == 0 {
                break;
            }
            self.file.write_all(&buf[..n]).map_err(io(&self.path))?;
            hash.update(&buf[..n]);
            self.whole.update(&buf[..n]);
            have += n as u64;
            self.len = start + have;
            on_progress(Progress { file: self.name, received_bytes: self.len.min(self.total), total_bytes: Some(self.total) });
        }
        if have != p.bytes {
            if have > p.bytes {
                self.cut(start)?;
            }
            return Err(HubError::Incomplete { url: p.url.clone(), expected: p.bytes, received: have });
        }
        let computed = hex64(&hash.finalize());
        if computed != p.sha256 {
            self.cut(start)?;
            return Err(HubError::Corrupt { url: p.url.clone(), expected: p.sha256.clone(), computed });
        }
        Ok(())
    }
}

/// Are the files `list` names (after a first line with the tar's checksum)
/// all in `dir`, as long as they were?
fn unpacked(list: &Path, dir: &Path, sha256: &str) -> bool {
    let Ok(text) = std::fs::read_to_string(list) else { return false };
    let mut lines = text.lines();
    lines.next() == Some(sha256)
        && lines.all(|l| {
            let Some((bytes, name)) = l.split_once(' ') else { return false };
            std::fs::metadata(dir.join(name)).is_ok_and(|m| m.is_file() && m.len().to_string() == bytes)
        })
}

/// The files of `tar` into `dir`. They are written into a hidden folder
/// first, so that a tar refused halfway leaves nothing; the weights are
/// moved out of it last, so that a folder with them has the rest too.
fn unpack(tar: &Path, dir: &Path, sha256: &str, list: &Path) -> Result<(), HubError> {
    let bad = |reason: String| HubError::Io { path: tar.to_path_buf(), reason };
    let stage = dir.join(".unpacking");
    if stage.exists() {
        std::fs::remove_dir_all(&stage).map_err(io(&stage))?;
    }
    std::fs::create_dir_all(&stage).map_err(io(&stage))?;
    let done = write_all(tar, &stage).and_then(|files| {
        // One folder around everything is the tar's, not the model's.
        let mut tops: Vec<&Path> = files.iter().filter_map(|(p, _)| p.components().next().map(|c| Path::new(c.as_os_str()))).collect();
        tops.sort_unstable();
        tops.dedup();
        let around = match tops[..] {
            [] => return Err(bad("the tar has no files".into())),
            [one] if stage.join(one).is_dir() => one.to_path_buf(),
            _ => PathBuf::new(),
        };
        let mut said = format!("{sha256}\n");
        let mut names: Vec<&Path> = Vec::new();
        for (p, bytes) in &files {
            let p = p.strip_prefix(&around).unwrap_or(p);
            let name = p.to_str().filter(|n| !n.contains('\n')).ok_or_else(|| bad(format!("{}: not a name for a file", p.display())))?;
            said.push_str(&format!("{bytes} {name}\n"));
            names.push(p);
        }
        let is_weights = |p: &Path| p.extension().is_some_and(|e| e == "gguf" || e == "safetensors" || e == "bin");
        names.sort_by_key(|p| is_weights(p));
        for p in names {
            let to = dir.join(p);
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(io(parent))?;
            }
            std::fs::rename(stage.join(&around).join(p), &to).map_err(io(&to))?;
        }
        std::fs::write(list, said).map_err(io(list))
    });
    let cleared = std::fs::remove_dir_all(&stage).map_err(io(&stage));
    done.and(cleared)
}

/// Every file of `tar` written under `stage`, with its length. Anything that
/// could end up elsewhere is refused: a path that is not all plain names, a
/// link, a device.
fn write_all(tar: &Path, stage: &Path) -> Result<Vec<(PathBuf, u64)>, HubError> {
    let bad = |reason: String| HubError::Io { path: tar.to_path_buf(), reason };
    let mut ar = tar::Archive::new(File::open(tar).map_err(io(tar))?);
    let mut files = Vec::new();
    for e in ar.entries().map_err(io(tar))? {
        let mut e = e.map_err(io(tar))?;
        let kind = e.header().entry_type();
        // Notes about the archive itself.
        if kind.is_pax_global_extensions() {
            continue;
        }
        let said = e.path().map_err(io(tar))?.into_owned();
        let shown = said.display();
        let mut path = PathBuf::new();
        for c in said.components() {
            match c {
                Component::Normal(n) => path.push(n),
                Component::CurDir => {}
                _ => return Err(bad(format!("refused: {shown} is a path out of the folder"))),
            }
        }
        let to = stage.join(&path);
        if kind.is_dir() {
            std::fs::create_dir_all(&to).map_err(io(&to))?;
        } else if kind.is_file() && !path.as_os_str().is_empty() {
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(io(parent))?;
            }
            let mut out = File::create_new(&to).map_err(io(&to))?;
            let n = std::io::copy(&mut e, &mut out).map_err(io(&to))?;
            if n != e.size() {
                return Err(bad(format!("{shown} is cut off: {n} of {} bytes", e.size())));
            }
            files.push((path, n));
        } else {
            return Err(bad(format!("refused: {shown} is neither a plain file nor a folder ({kind:?})")));
        }
    }
    Ok(files)
}

#[cfg(test)]
#[path = "release_tests.rs"]
mod tests;
