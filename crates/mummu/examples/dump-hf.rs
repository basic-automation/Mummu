fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = mummu::onboard::hf::open(std::path::Path::new(&a[1]), false).unwrap();
    for t in &f.tensors { if !t.name.contains(".blk.1") && !t.name.contains(".blk.2") && !t.name.contains(".blk.3") { println!("{} {:?}", t.name, t.dims); } }
    for (k, v) in &f.metadata { println!("{k} = {v:?}"); }
}
