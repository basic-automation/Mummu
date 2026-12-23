//! Moving layers of a resident model is exactly a load of the target
//! placement: `Stored::relocate` re-reads each moved layer from the
//! pack onto its new device at its new precision, and the logits must then
//! match a model loaded that way from scratch — both after moving layers
//! onto the second device at a different precision, and after moving them
//! back. This is the correctness gate for live placement in mummu-serve.
//!
//! Ignored by default (multi-GB weights); run with
//!
//! ```text
//! MUMMU_QWEN35_GGUF=path/to/Qwen3.5-2B-BF16.gguf \
//!   cargo test -p mummu --release --test real_qwen35_relocate -- --ignored --nocapture
//! ```
//!
//! With `--features cuda` and `MUMMU_RELOCATE_DEVICE=cuda` the second device
//! is the card (four 2B layers, a few hundred MB); otherwise both are the
//! host and the test covers the precision change and the replacement.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use burn::tensor::Tensor;
use mummu::disk::{self, Layout, Remote, Stored};
use mummu::models::CausalLm;
use mummu::pack::{Pack, Precision, Role, TensorEntry};

fn gguf_path() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("MUMMU_QWEN35_GGUF")?);
    p.is_file().then_some(p)
}

fn second_device() -> burn::tensor::Device {
    #[cfg(feature = "cuda")]
    if std::env::var("MUMMU_RELOCATE_DEVICE").is_ok_and(|v| v.eq_ignore_ascii_case("cuda")) {
        return mummu::backend::cuda_device();
    }
    mummu::backend::cpu_device()
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn choosable(e: &TensorEntry) -> bool {
    matches!(e.role, Role::Linear | Role::Expert { .. })
        && e.precisions.contains_key(&Precision::Q4)
        && e.precisions.contains_key(&Precision::Q8)
}

#[test]
#[ignore = "needs multi-GB local weights (MUMMU_QWEN35_GGUF)"]
fn relocating_layers_equals_loading_the_target_placement() {
    let Some(path) = gguf_path() else {
        panic!("set MUMMU_QWEN35_GGUF to a qwen35 GGUF file");
    };
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let trunk = disk::trunk_layers(&f).expect("trunk depth");
    drop(f);

    // Shared with `real_qwen35_pack`: import once, reuse after.
    let pack_dir = path.parent().unwrap().join("pack-gate");
    if !Pack::is_pack(&pack_dir) {
        let _ = std::fs::remove_dir_all(&pack_dir);
        mummu::pack::import_gguf(
            &path,
            &pack_dir,
            &Precision::ALL,
            &|info| disk::import_action(info, trunk),
            |_, _, _| {},
        )
        .expect("pack import");
    }

    let host = mummu::backend::cpu_device();
    let second = second_device();
    let moved: Vec<usize> = (0..4).collect();

    // A: every layer on the host, linears at Q8.
    // B: layers 0..4 on the second device at Q4 (the card's level in
    // production), the rest as A.
    let prec_a = |e: &TensorEntry| {
        if choosable(e) {
            Precision::Q8
        } else {
            *e.precisions.keys().max().unwrap()
        }
    };
    let prec_b = |e: &TensorEntry| {
        if choosable(e) && layer_of(&e.name).is_some_and(|l| l < 4) {
            Precision::Q4
        } else {
            prec_a(e)
        }
    };
    let dev_a = |_l: usize| host.clone();
    let dev_b = |l: usize| if l < 4 { second.clone() } else { host.clone() };

    let prompt: Vec<u32> = vec![9707, 11, 1246, 525, 498, 30];
    let logits_of = |m: &Stored| -> Tensor<2> {
        let mut cache = m.graph.new_cache();
        m.graph.forward(&prompt, 0, &mut cache, &host).to_device(&host)
    };
    let diff = |a: &Tensor<2>, b: &Tensor<2>| -> f32 {
        a.clone().sub(b.clone()).abs().max().into_scalar()
    };

    let open = |layer: &dyn Fn(usize) -> burn::tensor::Device, choose: &dyn Fn(&TensorEntry) -> Precision| {
        let layout = Layout { layer: Box::new(layer), embed: host.clone(), head: host.clone(), choose };
        Stored::open_pack(&pack_dir, &layout, Remote::None).expect("pack load")
    };
    let fresh_a = {
        let m = open(&dev_a, &prec_a);
        logits_of(&m)
    };
    let fresh_b = {
        let m = open(&dev_b, &prec_b);
        logits_of(&m)
    };
    // The two placements really differ (Q4 vs Q8 on four layers), so the
    // equality checks below cannot pass by accident.
    assert!(diff(&fresh_a, &fresh_b) > 0.0, "A and B must differ");

    let mut m = open(&dev_a, &prec_a);
    let read: u64 = moved.iter().map(|&l| m.relocate(l, &second, &prec_b).expect("move A -> B")).sum();
    assert!(read > 0);
    for l in 0..trunk {
        let want = if l < 4 { &second } else { &host };
        assert_eq!(&m.layer_device(l).unwrap(), want, "layer {l}");
    }
    let d = diff(&logits_of(&m), &fresh_b);
    eprintln!("[relocate] A->B vs fresh B: max |Δlogit| = {d:.3e}");
    assert!(
        d <= 1e-4,
        "moved model must equal a fresh load of B (Δ={d})"
    );

    for &l in &moved {
        m.relocate(l, &host, &prec_a).expect("move B -> A");
    }
    let d = diff(&logits_of(&m), &fresh_a);
    eprintln!("[relocate] B->A vs fresh A: max |Δlogit| = {d:.3e}");
    assert!(d <= 1e-4, "moved back must equal a fresh load of A (Δ={d})");

    // A layer index past the trunk is refused, not silently ignored.
    assert!(m.relocate(trunk, &host, &prec_a).is_err());
}
