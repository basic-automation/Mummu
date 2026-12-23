//! Import a GGUF into a `.mummu` pack — the same one-time conversion
//! `mummu-serve` performs on first load, runnable ahead of time (or on a
//! different machine than the one that serves it).
//!
//! ```text
//! cargo run --release --example pack-import -- <model.gguf> <out dir> [q4,q8,f16,f32]
//! ```
//!
//! The pack is built in `<out dir>.importing` and renamed on success, so an
//! interrupted run never leaves a directory the loaders would accept.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use mummu::gguf::GgufFile;
use mummu::disk;
use mummu::pack::{Pack, Precision};
use mummu_num::f64_from_u64;

/// P9 stage 3(c): partition the dense FFNs in place (exact; enables tiering).
fn partition_in_place(out: &Path) {
    let mut pack = Pack::open(out).unwrap_or_else(|e| {
        eprintln!("reopen pack: {e}");
        std::process::exit(1);
    });
    let header = pack.header().expect("pack header");
    let trunk = disk::trunk_layers(&header).expect("trunk depth");
    drop(header);
    let t = Instant::now();
    mummu::partition::partition_pack(
        &mut pack,
        &mummu::partition::ffn_names(trunk),
        mummu::partition::DEFAULT_CLUSTERS,
        |i, n| {
            if i % 8 == 0 {
                eprintln!(
                    "  partition layer {i}/{n}  ({:.0}s)",
                    t.elapsed().as_secs_f32()
                );
            }
        },
    )
    .unwrap_or_else(|e| {
        eprintln!("partition failed: {e}");
        std::process::exit(1);
    });
    eprintln!("  FFNs partitioned in {:.0}s", t.elapsed().as_secs_f32());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(gguf), Some(out)) = (args.first(), args.get(1)) else {
        eprintln!("usage: pack-import <model.gguf> <out dir> [q4,q8,f16,f32]");
        std::process::exit(2);
    };
    let gguf = PathBuf::from(gguf);
    let out = PathBuf::from(out);
    let precisions = args.get(2).map_or_else(
        || Precision::ALL.to_vec(),
        |list| {
            Precision::parse_list(list).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            })
        },
    );

    let header = GgufFile::open(&gguf).unwrap_or_else(|e| {
        eprintln!("{}: {e}", gguf.display());
        std::process::exit(1);
    });
    let trunk = disk::trunk_layers(&header).unwrap_or_else(|e| {
        eprintln!("{}: {e}", gguf.display());
        std::process::exit(1);
    });
    drop(header);

    let tmp = out.with_extension("importing");
    let _ = std::fs::remove_dir_all(&tmp);
    eprintln!(
        "importing {} → {} at {precisions:?}",
        gguf.display(),
        out.display()
    );
    let started = Instant::now();
    let mut last_pct = usize::MAX;
    let manifest = mummu::pack::import_gguf(&gguf, &tmp, &precisions, &|t| disk::import_action(t, trunk), |i, n, name| {
        let pct = i * 100 / n.max(1);
        if pct != last_pct && pct % 5 == 0 {
            last_pct = pct;
            eprintln!(
                "  {pct:>3}%  {name}  ({:.0}s)",
                started.elapsed().as_secs_f32()
            );
        }
    })
    .unwrap_or_else(|e| {
        eprintln!("import failed: {e}");
        std::process::exit(1);
    });
    if out.exists() {
        eprintln!(
            "{} already exists — leaving the new pack at {}",
            out.display(),
            tmp.display()
        );
    } else {
        std::fs::rename(&tmp, &out).unwrap_or_else(|e| {
            eprintln!("finalize: {e}");
            std::process::exit(1);
        });
    }
    let (folded, routed) = Pack::open(&out)
        .and_then(|p| Ok((mummu::partition::pack_is_hadamard_folded(&p)?, disk::expert_shape(&p).is_some())))
        .unwrap_or_else(|e| {
            eprintln!("reopen pack: {e}");
            std::process::exit(1);
        });
    if folded {
        eprintln!(
            "  Hadamard-folded checkpoint: FFNs stay in their original neuron order (not partitioned)"
        );
    }
    if !routed && !folded {
        partition_in_place(&out);
    }
    let total: u64 = precisions
        .iter()
        .map(|p| std::fs::metadata(out.join(p.blob_name())).map_or(0, |m| m.len()))
        .sum();
    eprintln!(
        "pack ready: {} tensors, {:.1} GiB across {precisions:?}, {:.0}s",
        manifest.tensors.len(),
        f64_from_u64(total) / f64::from(1u32 << 30),
        started.elapsed().as_secs_f32()
    );
}
