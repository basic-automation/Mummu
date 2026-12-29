use super::*;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// A host of a few files on this machine, and what was asked of it.
struct Host {
    at: String,
    asked: Arc<Mutex<Vec<String>>>,
}

/// How the host answers.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Ranges,
    /// Everything from the start, whatever is asked.
    Whole,
}

fn host(files: Vec<(&'static str, Vec<u8>)>, way: Way) -> Host {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = format!("http://{}", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&asked);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map(Result::unwrap);
            let Some(first) = lines.next() else { continue };
            let path = first.split(' ').nth(1).unwrap().trim_start_matches('/').to_owned();
            let from = lines.take_while(|l| !l.is_empty()).find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
            log.lock().unwrap().push(format!("{path} {}", from.unwrap_or(0)));
            let Some((_, bytes)) = files.iter().find(|(n, _)| *n == path) else {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                continue;
            };
            let from = from.filter(|_| way == Way::Ranges);
            let (status, body) = from.map_or(("200 OK", &bytes[..]), |n| ("206 Partial Content", &bytes[n..]));
            let _ = stream.write_all(format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len()).as_bytes());
            let _ = stream.write_all(body);
        }
    });
    Host { at, asked }
}

impl Host {
    /// The file `name` whose parts are `parts` as served.
    fn file(&self, name: &str, parts: &[(&str, &[u8])]) -> Release {
        let all: Vec<u8> = parts.iter().flat_map(|(_, b)| b.iter().copied()).collect();
        let parts = parts.iter().map(|(n, b)| Part { url: format!("{}/{n}", self.at), bytes: b.len() as u64, sha256: sha(b) }).collect();
        Release { name: name.into(), sha256: sha(&all), unpack: name.ends_with(".tar"), parts }
    }
    fn asked(&self) -> Vec<String> {
        std::mem::take(&mut self.asked.lock().unwrap())
    }
}

fn sha(b: &[u8]) -> String {
    hex64(&Sha256::digest(b))
}

fn bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n).map(|i| u8::try_from((i * 31 + seed) % 251).unwrap()).collect()
}

struct Dir(PathBuf);
impl Dir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("mummu-release-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    fn names(&self) -> Vec<String> {
        let mut n: Vec<String> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        n.sort();
        n
    }
    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn get(f: &Release, d: &Dir) -> Result<Vec<u64>, HubError> {
    let mut seen = Vec::new();
    f.fetch(&d.0, &mut |p| {
        assert_eq!(p.total_bytes, Some(f.bytes()));
        seen.push(p.received_bytes);
    })?;
    Ok(seen)
}

#[test]
fn parts_are_joined_in_order_and_a_file_there_is_not_fetched_again() {
    let (a, b, c) = (bytes(150_000, 1), bytes(90_000, 2), bytes(7, 3));
    let h = host(vec![("a", a.clone()), ("b", b.clone()), ("c", c.clone())], Way::Ranges);
    let f = h.file("m.gguf", &[("a", &a), ("b", &b), ("c", &c)]);
    let d = Dir::new("join");
    let seen = get(&f, &d).unwrap();
    assert!(seen.is_sorted() && seen.last() == Some(&f.bytes()));
    assert_eq!(d.read("m.gguf"), [a, b, c].concat());
    assert_eq!(d.names(), ["m.gguf"]);
    assert_eq!(h.asked(), ["a 0", "b 0", "c 0"]);
    assert_eq!(get(&f, &d).unwrap(), [] as [u64; 0]);
    assert_eq!(h.asked(), [] as [String; 0]);
    // Same length, other bytes: not what the manifest names.
    std::fs::write(d.0.join("m.gguf"), bytes(240_007, 9)).unwrap();
    get(&f, &d).unwrap();
    assert_eq!(sha(&d.read("m.gguf")), f.sha256);
}

#[test]
fn a_stopped_download_goes_on_in_the_part_it_stopped_in() {
    let (a, b) = (bytes(100_000, 1), bytes(100_000, 2));
    let all = [a.clone(), b.clone()].concat();
    for (way, there, want) in [
        (Way::Ranges, 40_000, vec!["a 40000", "b 0"]),
        (Way::Ranges, 100_000, vec!["b 0"]),
        (Way::Ranges, 130_000, vec!["b 30000"]),
        // It sends the part from its start: that is what is kept.
        (Way::Whole, 130_000, vec!["b 30000"]),
        (Way::Ranges, 200_000, vec![]),
    ] {
        let h = host(vec![("a", a.clone()), ("b", b.clone())], way);
        let f = h.file("m.gguf", &[("a", &a), ("b", &b)]);
        let d = Dir::new("resume");
        std::fs::write(d.0.join("m.gguf.part"), &all[..there]).unwrap();
        get(&f, &d).unwrap();
        assert_eq!(d.read("m.gguf"), all, "{there}");
        assert_eq!(h.asked(), want, "{there}");
    }
    // What was there is not of this file, or is more than it.
    for there in [bytes(150_000, 7), [all.clone(), vec![0; 9]].concat()] {
        let h = host(vec![("a", a.clone()), ("b", b.clone())], Way::Ranges);
        let f = h.file("m.gguf", &[("a", &a), ("b", &b)]);
        let d = Dir::new("stale");
        std::fs::write(d.0.join("m.gguf.part"), there).unwrap();
        get(&f, &d).unwrap();
        assert_eq!(d.read("m.gguf"), all);
    }
}

#[test]
fn what_does_not_match_the_manifest_is_never_put_in_place() {
    let (a, b) = (bytes(1000, 1), bytes(1000, 2));
    let h = host(vec![("a", a.clone()), ("b", b.clone()), ("short", b[..400].to_vec()), ("long", bytes(5000, 2)), ("wrong", bytes(1000, 5))], Way::Ranges);
    let good = h.file("m.gguf", &[("a", &a), ("b", &b)]);
    let with = |served: &str| {
        let mut f = good.clone();
        f.parts[1].url = format!("{}/{served}", h.at);
        f
    };
    for served in ["short", "long", "wrong", "absent"] {
        let d = Dir::new("bad");
        let e = get(&with(served), &d).unwrap_err();
        let as_said = match served {
            "short" => matches!(e, HubError::Incomplete { expected: 1000, received: 400, .. }),
            "long" => matches!(e, HubError::Incomplete { .. }),
            "wrong" => matches!(e, HubError::Corrupt { .. }),
            _ => matches!(e, HubError::Http { .. }),
        };
        assert!(as_said, "{served}: {e}");
        assert_eq!(d.names(), ["m.gguf.part"], "{served}");
        h.asked();
        // The part that was right is kept, and so is a beginning.
        get(&good, &d).unwrap();
        assert_eq!(h.asked(), [if served == "short" { "b 400" } else { "b 0" }], "{served}");
        assert_eq!(d.read("m.gguf"), [&a[..], &b[..]].concat());
    }
    let mut whole = good.clone();
    whole.sha256 = sha(b"another");
    let d = Dir::new("bad");
    assert!(matches!(get(&whole, &d), Err(HubError::Corrupt { .. })));
    assert_eq!(d.names(), [] as [String; 0]);
}

/// A tar of `(kind, path, contents or target)`, the path written as it is.
fn tar_of(entries: &[(tar::EntryType, &str, &[u8])]) -> Vec<u8> {
    let mut out = tar::Builder::new(Vec::new());
    for (kind, path, data) in entries {
        let mut h = tar::Header::new_ustar();
        h.set_entry_type(*kind);
        h.set_mode(0o644);
        h.as_mut_bytes()[..path.len()].copy_from_slice(path.as_bytes());
        let body: &[u8] = if kind.is_file() { data } else { &[] };
        if !kind.is_file() && !kind.is_dir() {
            h.as_mut_bytes()[157..157 + data.len()].copy_from_slice(data);
        }
        h.set_size(body.len() as u64);
        h.set_cksum();
        out.append(&h, body).unwrap();
    }
    out.into_inner().unwrap()
}

use tar::EntryType as E;

#[test]
fn a_tar_becomes_the_files_in_it_once() {
    for around in ["", "voice/"] {
        let p = |n: &str| format!("{around}{n}");
        let (dir, model, config, deep) = (p(""), p("model.gguf"), p("config.json"), p("more/x.txt"));
        let mut all: Vec<(E, &str, &[u8])> = vec![(E::Regular, &model, b"weights"), (E::Regular, &config, b"{}"), (E::Regular, &deep, b"deep")];
        if !around.is_empty() {
            all.insert(0, (E::Directory, &dir, b""));
        }
        let tar = tar_of(&all);
        let h = host(vec![("t", tar.clone())], Way::Ranges);
        let f = h.file("voice.tar", &[("t", &tar)]);
        let d = Dir::new("tar");
        get(&f, &d).unwrap();
        assert_eq!(d.names(), [".voice.tar.unpacked", "config.json", "model.gguf", "more"], "{around:?}");
        assert_eq!((d.read("model.gguf"), d.read("more/x.txt")), (b"weights".to_vec(), b"deep".to_vec()));
        h.asked();
        get(&f, &d).unwrap();
        assert_eq!(h.asked(), [] as [String; 0], "it is there");
        std::fs::remove_file(d.0.join("model.gguf")).unwrap();
        get(&f, &d).unwrap();
        assert_eq!(h.asked(), ["t 0"], "a file of it is gone");
        assert_eq!(d.read("model.gguf"), b"weights");
    }
}

#[test]
fn a_tar_that_reaches_out_of_the_folder_leaves_nothing() {
    let outside = std::env::temp_dir().join(format!("mummu-release-outside-{}", std::process::id()));
    let _ = std::fs::remove_file(&outside);
    let abs = outside.to_str().unwrap();
    let name = outside.file_name().unwrap().to_str().unwrap();
    let (up, up_inside) = (format!("../{name}"), format!("m/../../{name}"));
    let cases: [(&str, Vec<(E, &str, &[u8])>); 8] = [
        ("absolute", vec![(E::Regular, abs, b"x")]),
        ("up", vec![(E::Regular, &up, b"x")]),
        ("up from inside", vec![(E::Regular, &up_inside, b"x")]),
        ("a link out", vec![(E::Symlink, "l", b"/tmp"), (E::Regular, "l/x", b"x")]),
        ("a link inside", vec![(E::Regular, "a", b"x"), (E::Symlink, "l", b"a")]),
        ("a hard link", vec![(E::Regular, "a", b"x"), (E::Link, "l", b"/etc/passwd")]),
        ("a pipe", vec![(E::Fifo, "p", b"")]),
        ("nothing", vec![(E::Directory, "d/", b"")]),
    ];
    for (what, entries) in cases {
        let mut all: Vec<(E, &str, &[u8])> = if what == "nothing" { vec![] } else { vec![(E::Regular, "model.gguf", b"weights")] };
        all.extend(entries);
        let tar = tar_of(&all);
        let h = host(vec![("t", tar.clone())], Way::Ranges);
        let d = Dir::new("unsafe");
        let e = get(&h.file("m.tar", &[("t", &tar)]), &d).unwrap_err().to_string();
        assert!(e.contains(if what == "nothing" { "no files" } else { "refused" }), "{what}: {e}");
        assert!(!d.0.join("model.gguf").exists() && !d.0.join(".unpacking").exists(), "{what}: {:?}", d.names());
        assert!(!outside.exists(), "{what}");
    }
}

/// A model of the catalogue's kind, from its manifest to a file to load.
#[test]
fn a_spec_with_files_of_its_own_installs_from_them() {
    use crate::registry::{Architecture, ModelSpec, WeightFormat};
    let tar = tar_of(&[(E::Regular, "m/model.gguf", b"GGUF"), (E::Regular, "m/config.json", b"{}")]);
    let h = host(vec![("m.tar.part0", tar[..700].to_vec()), ("m.tar.part1", tar[700..].to_vec())], Way::Ranges);
    let spec = ModelSpec {
        name: "voice".into(),
        repo: "local/voice".into(),
        revision: "v1".into(),
        architecture: Architecture::Transcriber,
        format: WeightFormat::Gguf { file: "model.gguf".into() },
        files: vec![h.file("m.tar", &[("m.tar.part0", &tar[..700]), ("m.tar.part1", &tar[700..])])],
        disk_bytes_estimate: 0,
        file: None,
    };
    let d = Dir::new("spec");
    let mgr = crate::manage::ModelManager::with_catalog(d.0.clone(), vec![spec]);
    assert_eq!(mgr.is_installed("voice"), Ok(false));
    let dir = mgr.install("voice", |_| {}).unwrap();
    assert_eq!(mgr.is_installed("voice"), Ok(true));
    assert_eq!(std::fs::read(dir.join("model.gguf")).unwrap(), b"GGUF");
}
