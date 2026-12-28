//! What the framed products take on the card, launch by launch, against what
//! its memory allows: `cargo test --release -p mummu --features cuda --lib
//! bench_framed -- --ignored --nocapture` (no part of any test run).
//!
//! Each launch reads weights of its own out of so many that none is still in
//! the card's cache ("cold", as in a decode step, which reads the whole model
//! between two reads of a layer), and the same ones again and again ("warm",
//! as a race times it).

use super::*;
use burn::tensor::DType;
use burn_cubecl::ops::numeric::empty_device_dtype;
use cubecl::cuda::{CudaDevice, CudaRuntime as R};
use cubecl::zspace::metadata::Metadata;

/// Every word of `rows` rows a workgroup and nothing else.
#[cube(launch_unchecked)]
fn read_kernel(w: &Tensor<u32>, out: &mut Tensor<u32>, words: u32, from: u32, #[comptime] rows: u32, #[comptime] loads: u32) {
    let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
    let (words, from) = (usize::cast_from(words), usize::cast_from(from));
    let mut acc = 0u32;
    let mut i = usize::cast_from(UNIT_POS_X);
    while i < words {
        let mut got = Array::<u32>::new(comptime!(loads as usize));
        #[unroll]
        for l in 0..comptime!(loads as usize) {
            got[l] = w[from + row * words + usize::min(i + 32 * l, words - 1)];
        }
        #[unroll]
        for l in 0..comptime!(loads as usize) {
            acc ^= got[l];
        }
        i += comptime!(32 * loads as usize);
    }
    // Never true: nothing is stored, and the compiler cannot know.
    if acc == 0x1234_5678 {
        out[0] = acc;
    }
}

#[test]
#[ignore = "times the card; run it by name"]
fn bench_framed() {
    let dev = CudaDevice::default();
    let client = R::client(&dev);
    let floats = |v: &[f32], [m, n]: [usize; 2]| CubeTensor::<R>::new(client.clone(), client.create_from_slice(f32::as_bytes(v)), Metadata::new([m, n], [n, 1]), dev.clone(), DType::F32);
    let some = |v: f32, m: usize, n: usize| floats(&vec![v; m * n], [m, n]);
    let plug = launch::queue::Plug::new(&client);
    // One allocation all weights are views of, 640 MB: 13 times the cache.
    const POOL: usize = 160 << 20;
    let words = empty_device_dtype::<R>(client.clone(), dev.clone(), Shape::new([1, POOL]), DType::U32);
    let turn = std::cell::Cell::new(0usize);
    // `rows` rows of `row` words, the next ones each time.
    let view = |rows: usize, row: usize, cold: bool| {
        let n = rows * row;
        let at = if cold { turn.replace((turn.get() + 1) % (POOL / n)) * n } else { 0 };
        let mut t = words.clone();
        t.handle = t.handle.offset_start(at as u64 * 4);
        t.meta = Box::new(Metadata::new([rows, row], [row, 1]));
        t
    };
    let median = |f: &dyn Fn()| {
        f();
        plug.sync();
        let mut v: Vec<f64> = (0..15).filter_map(|_| plug.once(f, &|| false)).collect();
        v.sort_by(f64::total_cmp);
        v[7]
    };
    // `BENCH_ONLY=down`: only the cases with that in their name.
    let only = std::env::var("BENCH_ONLY").unwrap_or_default();
    println!("ceiling: MB, rows per workgroup, loads in flight, cold us and GB/s, warm us and GB/s");
    for (rows, row) in [(16384usize, 152usize), (16384, 212), (32768, 304), (1536, 35 * 38), (1536, 35 * 53), (17920, 6 * 38)] {
        if !only.is_empty() {
            break;
        }
        let mb = (rows * row * 4) as f64 / 1e6;
        for (per, loads) in [(1u32, 4u32), (4, 4), (8, 2), (8, 4), (8, 8)] {
            let run = |cold: bool| {
                median(&|| {
                    let w = view(rows, row, cold);
                    let out = view(1, 1, false);
                    // SAFETY: `row` words of each of `rows` rows are the view's.
                    unsafe {
                        read_kernel::launch_unchecked::<R>(&client, groups(rows, per), CubeDim::new_2d(32, per), w.into_tensor_arg(), out.into_tensor_arg(), row as u32, 0, per, loads);
                    }
                })
            };
            let (c, w) = (run(true), run(false));
            println!("read {rows}x{row}: {mb:.1} MB, {per}, {loads}: {:.1} us {:.0} GB/s, {:.1} us {:.0} GB/s", c * 1e3, mb / c, w * 1e3, mb / w);
        }
    }
    // What the models at hand hold: OLMoE's expert `down` (both kinds) and
    // gates, qwen2.5's `down` (both kinds) and gates, OLMoE's projections.
    let cases: [(&str, bool, usize, usize, u32, u32); 7] = [
        ("experts down Q4_K", true, 1024, 2048, 0, PLUS),
        ("experts down Q6_K", true, 1024, 2048, 2, PLUS),
        ("experts gate+up Q4_K", true, 2048, 1024, 0, NORM | PAIR),
        ("row down Q4_K", false, 8960, 1536, 0, PLUS),
        ("row down Q6_K", false, 8960, 1536, 2, PLUS),
        ("row gate+up Q4_K", false, 1536, 8960, 0, NORM | PAIR),
        ("row 2048 Q4_K", false, 2048, 2048, 0, PLUS),
    ];
    const K: usize = 8;
    for (name, routed, inp, n, code, has) in cases {
        if !name.contains(&only) {
            continue;
        }
        let row = inp / block_values(code) * block_words(code);
        let two = has & PAIR != 0;
        // Eight experts next to each other: which ones they are does not
        // matter to a cold cache.
        let rows = if routed { K * n } else { n };
        let mb = (rows * row * 4 * (1 + usize::from(two))) as f64 / 1e6;
        let route: Vec<f32> = (0..2 * K).map(|i| if i < K { 0.125 } else { (i - K) as f32 }).collect();
        let route = floats(&route, [1, 2 * K]);
        let down = routed && !two;
        let x = some(0.5, if down { K } else { 1 }, inp);
        let (gamma, plus) = (some(1.0, 1, inp), some(0.0, 1, n));
        let out = some(0.0, if routed && two { K } else { 1 }, n);
        let mut got = Vec::new();
        let hows: &[u32] = if has & NORM != 0 { &[VEC4, APART | VEC4] } else { &[VEC4] };
        for per in [1u32, 2, 4, 8] {
            for un in [1u32, 2, 4] {
                for &how in hows {
                    let run = |cold: bool| {
                        median(&|| {
                            let w = view(rows, row, cold);
                            let w2 = if two { view(rows, row, cold) } else { w.clone() };
                            let l = Launch {
                                kind: if routed { Kind::Experts { k: K as u32 } } else { Kind::Row },
                                x: x.clone(),
                                gamma: if has & NORM != 0 { gamma.clone() } else { plus.clone() },
                                w: vec![w, w2],
                                aux: if routed { vec![route.clone()] } else { vec![plus.clone(); 2] },
                                outs: vec![out.clone()],
                                eps: 1e-5,
                                codes: [code, code, 0, 0],
                                has,
                            };
                            l.run([per, un, how]);
                        })
                    };
                    got.push((run(true), run(false), [per, un, how]));
                }
            }
        }
        let mut by_warm = got.clone();
        by_warm.sort_by(|a, b| a.1.total_cmp(&b.1));
        got.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("{name}: {mb:.1} MB, the race's pick {:?} takes {:.1} us cold ({:.1} warm)", by_warm[0].2, by_warm[0].0 * 1e3, by_warm[0].1 * 1e3);
        for (c, w, how) in got.iter().take(5) {
            println!("  {how:?}: cold {:.1} us {:.0} GB/s, warm {:.1} us {:.0} GB/s", c * 1e3, mb / c, w * 1e3, mb / w);
        }
    }
}
