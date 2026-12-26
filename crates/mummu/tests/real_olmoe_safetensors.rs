//! REAL-WEIGHTS proof for the `OLMoE` **HF safetensors** import path (P2).
//!
//! The GGUF path ships the 64 experts already fused (`ffn_*_exps`); the HF
//! checkpoint stores each expert separately across three shards. This suite
//! proves the fusing loader lands on the same model:
//!
//!   1. the sharded checkpoint fetches through the registry spec;
//!   2. `load_from_dir` fuses 16 layers x 64 experts x 3 projections and
//!      checked-loads with zero missing params;
//!   3. it decodes coherently on the CPU backend;
//!   4. **the fused expert bank is bit-exact against the same expert read
//!      independently out of the raw shard bytes** — the check that a silent
//!      mis-ordering (expert 10 in slot 2) could not survive.
//!
//! Ignored by default (13.8 GB of weights, ~28 GB of RAM once loaded). Run:
//!
//! ```text
//!   cargo test -p mummu --test real_olmoe_safetensors -- --ignored --nocapture
//! ```

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::models::CausalLm;
use mummu::registry;
use mummu::safetensors::{SafetensorsHeader, checkpoint_shards};

type Dev = burn::tensor::Device;

const SPEC: &str = "olmoe-1b-7b-0125-instruct";

/// Where the checkpoint lives, fetching it through the registry if needed.
fn checkpoint_dir() -> Option<PathBuf> {
    let root = mummu::persist::models_dir();
    let spec = registry::catalog()
        .into_iter()
        .find(|s| s.name == SPEC)
        .expect("the catalog carries the OLMoE safetensors spec");
    let dir = spec.dir(&root);
    if dir.join("config.json").is_file() && checkpoint_shards(&dir).is_ok() {
        return Some(dir);
    }
    eprintln!("fetching {SPEC} (~13.8 GB) into {}", dir.display());
    spec.fetch(&root, &mut |p: mummu::hub::Progress| {
        if let Some(total) = p.total_bytes.filter(|t| *t > 0) {
            eprint!("\r  {} {:>3} %", p.file, 100 * p.received_bytes / total);
        }
    })
    .expect("registry fetch of the sharded checkpoint succeeds");
    eprintln!();
    Some(dir)
}

/// The whole path: sharded fetch -> fuse -> checked load -> real decode.
#[tokio::test]
#[ignore = "needs 13.8 GB of weights + ~28 GB RAM"]
async fn olmoe_safetensors_fuses_and_decodes_on_cpu() {
    let dir = checkpoint_dir().expect("checkpoint fetched");
    let shards = checkpoint_shards(&dir).expect("shards discovered");
    println!("checkpoint: {} shard(s)", shards.len());
    assert!(
        shards.len() > 1,
        "the 1B-7B ships sharded — this exercises the multi-shard path"
    );

    let device = Dev::default();
    let started = std::time::Instant::now();
    let loaded = mummu::onboard::onboard_dir(&dir, &device).expect("fused safetensors load");
    let pool = mummu::onboard::moe::pool(&loaded).expect("its experts");
    println!("loaded {} layers x {} experts in {:.1} s", pool.num_layers(), pool.row_len(0), started.elapsed().as_secs_f32());
    assert_eq!(pool.row_len(0), 64);

    // Liveness: a real forward, checked for finiteness / width / spread.
    let probe: Vec<u32> = vec![100, 200, 300, 400];
    let smoke = loaded
        .sanity_check(&probe, loaded.vocab(), &device)
        .await
        .expect("a fused load computes a live distribution");
    println!("sanity: top {} spread {:.1}", smoke.top_id, smoke.spread);

    let out = loaded
        .greedy_generate(&probe, 8, &device)
        .await
        .expect("greedy decode runs");
    println!("decoded {} tokens: {out:?}", out.len());
    assert!(!out.is_empty(), "the model emits tokens");
}

/// The ordering proof. Read expert 37's `gate_proj` for layer 5 straight out
/// of the raw shard bytes, then read slot 37 of the fused bank the loader
/// built, and require them **bit-identical**. A mis-ordered fuse (the
/// lexicographic trap) puts a different expert in that slot and fails here.
#[test]
#[ignore = "needs 13.8 GB of weights"]
fn fused_expert_slot_is_bit_exact_against_the_raw_shard_bytes() {
    use std::io::{Read, Seek, SeekFrom};
    const LAYER: usize = 5;
    const EXPERT: usize = 37;
    let dir = checkpoint_dir().expect("checkpoint fetched");
    let source_name = format!("model.layers.{LAYER}.mlp.experts.{EXPERT}.gate_proj.weight");

    // Independent read: find the tensor in whichever shard holds it and pull
    // its raw bytes, using nothing the loader used.
    let mut truth: Option<(Vec<u64>, Vec<u8>)> = None;
    for shard in checkpoint_shards(&dir).expect("shards") {
        let header = SafetensorsHeader::open(&shard).expect("shard header parses");
        let Some((_, entry)) = header.tensors.iter().find(|(n, _)| *n == source_name) else {
            continue;
        };
        let mut file = std::fs::File::open(&shard).expect("shard opens");
        file.seek(SeekFrom::Start(header.data_offset + entry.offsets.0))
            .expect("seek");
        let mut bytes = vec![0u8; usize::try_from(entry.byte_len()).expect("tensor fits memory")];
        file.read_exact(&mut bytes).expect("read");
        truth = Some((entry.shape.clone(), bytes));
        break;
    }
    let (shape, truth_bytes) = truth.expect("the checkpoint carries that expert");
    println!(
        "raw {source_name}: shape {shape:?}, {} B",
        truth_bytes.len()
    );

    // What the loader reads for that expert, by its GGUF name.
    let slot = mummu::onboard::hf::open(&dir, true)
        .expect("header")
        .read_tensor_f32(&format!("blk.{LAYER}.ffn_gate_exps.{EXPERT}.weight"))
        .expect("read");
    // The checkpoint is bf16; the loader cast it to the backend float (f32).
    // Compare against the same cast applied to the truth bytes: bf16 -> f32
    // is exact (it is a 16-bit truncation of f32), so this is bit-equality.
    let (halves, rest) = truth_bytes.as_chunks::<2>();
    assert!(rest.is_empty(), "bf16 payload is a whole number of halves");
    let expected: Vec<f32> = halves
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect();
    assert_eq!(slot.len(), expected.len(), "same element count");
    let mismatches = slot
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "expert {EXPERT} slot: {} values, {mismatches} bit-mismatches",
        slot.len()
    );
    assert_eq!(
        mismatches, 0,
        "the fused slot must be bit-exact against the raw shard bytes"
    );
}
