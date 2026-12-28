//! convert-whisper-write <checkpoint dir> <group.bin> <out dir> [experts]: Whisper as a mixture of experts, every expert on.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cpu_device();
    let m = mummu::convert::whisper::Whisper::open(std::path::Path::new(&a[1]), &dev).unwrap();
    let b = std::fs::read(&a[2]).unwrap();
    let v: Vec<i32> = b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = v.chunks(m.inter).map(<[i32]>::to_vec).collect();
    assert_eq!(group.len(), m.layers());
    let experts = a.get(4).map_or(16, |e| e.parse().unwrap());
    mummu::convert::whisper::write(std::path::Path::new(&a[1]), &group, experts, std::path::Path::new(&a[3])).unwrap();
    println!("written {}", a[3]);
}
