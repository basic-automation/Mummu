//! convert-whisper-judge <checkpoint dir> <transcripts.json> <pcm dir> [cpu]: word error rate of the whole Whisper.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(4).is_some_and(|d| d == "cpu") { mummu::backend::cpu_device() } else { mummu::backend::cuda_device() };
    let w = mummu::convert::whisper::Whisper::open(std::path::Path::new(&a[1]), &dev).unwrap();
    let mut clips = mummu::convert::whisper::clips(std::path::Path::new(&a[2]), std::path::Path::new(&a[3])).unwrap();
    if let Ok(n) = std::env::var("LIMIT") { clips.truncate(n.parse().unwrap()); }
    let t = std::time::Instant::now();
    let (wer, said) = mummu::convert::whisper::judge(&clips, |p| w.transcribe(p, &mut ()));
    for (c, s) in clips.iter().zip(&said).take(3) {
        println!("said:  {}\nheard: {s}", c.text);
    }
    println!("whole: word error rate {:.2}% over {} clips, {:.0}s", wer * 100.0, clips.len(), t.elapsed().as_secs_f64());
}
