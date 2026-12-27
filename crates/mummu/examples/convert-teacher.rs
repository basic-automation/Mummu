//! The conversion's teacher (the whole model) against a reference dump:
//! `convert-teacher <gguf> <dir> [cpu|cuda]`, where `<dir>` holds `ids.bin`
//! (i32 token ids, BOS first) and `ref.bin` (for each position: its top token
//! and the log-probability of the next id, f32 pairs; NaN where the
//! reference does not know it). Prints agreement.
use burn::tensor::{Int, Tensor, TensorData};
use mummu::convert::teacher::Teacher;

fn read<T: Copy>(p: &std::path::Path) -> Vec<T> {
    let b = std::fs::read(p).unwrap();
    let n = b.len() / std::mem::size_of::<T>();
    (0..n).map(|i| unsafe { std::ptr::read_unaligned(b.as_ptr().add(i * std::mem::size_of::<T>()).cast::<T>()) }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[2]);
    let dev = match a.get(3).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => panic!("device must be cpu or cuda"),
    };
    let f = mummu::gguf::GgufFile::open(std::path::Path::new(&a[1])).unwrap();
    let t0 = std::time::Instant::now();
    let m = Teacher::open(&f, &dev).unwrap();
    eprintln!("opened in {:.1}s", t0.elapsed().as_secs_f32());
    let ids: Vec<i32> = read(&dir.join("ids.bin"));
    let refs: Vec<f32> = read(&dir.join("ref.bin"));
    let t = ids.len();
    let x = Tensor::<2, Int>::from_data(TensorData::new(ids.iter().map(|&i| i64::from(i)).collect::<Vec<_>>(), [1, t]), &dev);
    let t1 = std::time::Instant::now();
    let lp = m.head(m.body(&x, &mut ()));
    let top: Vec<i64> = lp.clone().argmax(2).into_data().convert::<i64>().into_vec().unwrap();
    let lp: Vec<f32> = lp.into_data().convert::<f32>().into_vec().unwrap();
    eprintln!("forward in {:.1}s", t1.elapsed().as_secs_f32());
    let vocab = lp.len() / t;
    let (mut same, mut diff, mut n) = (0, 0.0f64, 0u32);
    for p in 0..t - 1 {
        if top[p] == refs[2 * p] as i64 {
            same += 1;
        }
        let next = ids[p + 1] as usize;
        if refs[2 * p + 1].is_finite() {
            diff += f64::from((lp[p * vocab + next] - refs[2 * p + 1]).abs());
            n += 1;
        }
    }
    println!("top token same at {same}/{} positions; mean |logprob diff| of the next token {:.5} (over {n})", t - 1, diff / f64::from(n));
}
