//! Group a dense model's neurons into experts along spline paths:
//! `convert-split <gguf> <tokens.npy> <out.bin> [cpu|cuda]`. Writes the
//! group of every neuron as i32 (`[layers, inter]`, -1 for the part every token runs).
use mummu::convert::{Plan, split, teacher::Gemma, util::read_npy_i32};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = match a.get(4).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => panic!("device must be cpu or cuda"),
    };
    let f = mummu::gguf::GgufFile::open(std::path::Path::new(&a[1])).unwrap();
    let m = Gemma::open(&f, &dev).unwrap();
    let ids = read_npy_i32(std::path::Path::new(&a[2])).unwrap();
    let plan = Plan { passages: a.get(5).map_or(96, |v| v.parse().unwrap()), splines: std::env::var("SPLINES").map_or(true, |v| v != "0"), ..Plan::default() };
    let g = split(&m, &ids, 2, &plan, &dev);
    let bytes: Vec<u8> = g.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[3], bytes).unwrap();
}
