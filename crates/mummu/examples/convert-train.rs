//! Train a split model against the whole one:
//! `convert-train <gguf> <group.bin> <text.npy> <qa.npy> <out dir> <steps> [k] [block]`.
//! Writes every learned tensor as raw f32 (`<out>/<i>.bin`) with `index.txt`
//! (name and shape a line), on CUDA.
use mummu::convert::{teacher::Gemma, train, util};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cuda_device();
    let f = mummu::gguf::GgufFile::open(std::path::Path::new(&a[1])).unwrap();
    let m = Gemma::open(&f, &dev).unwrap();
    let ad = Gemma::open(&f, &dev.clone().autodiff()).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
    let steps: usize = a[6].parse().unwrap();
    let k: usize = a.get(7).map_or(4, |v| v.parse().unwrap());
    let block: usize = a.get(8).map_or(m.layers(), |v| v.parse().unwrap());
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let text = util::passages(&util::read_npy_i32(std::path::Path::new(&a[3])).unwrap(), 512, 770, 2, &mut util::Rng::new(21));
    let qa = util::passages(&util::read_npy_i32(std::path::Path::new(&a[4])).unwrap(), 512, 770, 2, &mut util::Rng::new(22));
    let data: Vec<Vec<i32>> = text.into_iter().zip(qa).flat_map(|(x, y)| [x, y]).collect();
    let mut moe = train::Moe::new(&m, &group, experts, k, block);
    let t0 = std::time::Instant::now();
    train::fit_router(&m, &mut moe, &data[..32]);
    eprintln!("router fitted in {:.0}s", t0.elapsed().as_secs_f32());
    let mut adam = train::Adam::new(&moe);
    let s = train::Schedule { steps, ..train::Schedule::default() };
    for i in 0..steps {
        let at = (2 * i) % data.len();
        let r = train::step(&m, &ad, &mut moe, &mut adam, &data[at..at + 2], &s);
        if (i + 1) % 25 == 0 || i == 0 {
            eprintln!("step {}: KL {:.4}, shape {:.4}, least-used path {:.3}, {:.0}s", i + 1, r.kl, r.shape, r.least_used, t0.elapsed().as_secs_f32());
        }
    }
    let out = std::path::Path::new(&a[5]);
    std::fs::create_dir_all(out).unwrap();
    let mut index = String::new();
    let names = ["cg", "cu", "cd", "eg", "eu", "ed"];
    for (i, p) in moe.params().into_iter().enumerate() {
        let name = if i < 6 * m.layers() { format!("{}.{}", names[i % 6], i / 6) } else { format!("router.{}", i - 6 * m.layers()) };
        let dims = p.dims();
        std::fs::write(out.join(format!("{i}.bin")), util::host(p).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        index.push_str(&format!("{name} {} {} {}\n", dims[0], dims[1], dims[2]));
    }
    std::fs::write(out.join("index.txt"), index).unwrap();
    eprintln!("written {}", out.display());
}
