//! Repeat the static-step tune from scratch, to check its verdict is stable.
//!
//! `static-tune <gguf> [repeats=3]`: loads once, then for each repeat drops
//! the cached verdict and runs [`mummu::onboard::static_step::tune`] on the
//! sample text exactly as mummu-serve does, printing the verdict, rates and the tune's wall time.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    #[cfg(feature = "cuda")]
    let dev = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let dev = mummu::backend::gpu_device();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let g = ob.graph;
    let id = mummu::auto::file_id(&path);
    let prompt = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    for r in 0..n {
        mummu::onboard::static_step::forget(&id, &dev);
        let t = std::time::Instant::now();
        let v = mummu::onboard::static_step::tune(&g, &id, &prompt, 16, &dev).expect("tune");
        println!("STATIC_TUNE rep {r}: on {} tok_s {:?} wall {:.2} s", v.on, v.tok_s, t.elapsed().as_secs_f64());
    }
}
