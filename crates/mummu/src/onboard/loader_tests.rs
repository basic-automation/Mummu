//! The one loader: every combination of features found, built and refused as
//! the header says, whatever the architecture is called.

use std::path::Path;

use burn::tensor::{Device, Tensor};

use super::features::{Features, FeedForward, Mixer, Output, QkNorm, Want};
use super::toys::{Toy, write};
use super::{Graph, Options, onboard_dir, onboard_gguf, onboard_trunk};
use crate::gguf::GgufFile;
use crate::models::CausalLm as _;

const IDS: [u32; 7] = [5, 17, 40, 3, 22, 9, 61];

fn host() -> Device {
    crate::backend::cpu_device()
}

fn values(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

/// A prompt, then two single tokens.
fn logits(g: &Graph) -> Vec<f32> {
    let mut c = g.new_cache();
    let mut out = values(g.forward(&IDS, 0, &mut c, &host()));
    for (i, id) in [33u32, 8].into_iter().enumerate() {
        out.extend(values(g.forward(&[id], IDS.len() + i, &mut c, &host())));
    }
    out
}

fn load(path: &Path) -> Graph {
    onboard_gguf(path, &host(), Options::default()).unwrap().graph
}

/// Hold the switch that would let two forwards take different kernels.
fn steady() -> std::sync::RwLockReadGuard<'static, ()> {
    crate::flex::gdn::TOGGLE_LOCK.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn near(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}");
    let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= 1e-4 * peak, "{what}: apart by {worst} (peak {peak})");
}

/// A toy's tensors as its file would hold them, for a test to change.
fn stored(t: &Toy) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let made = t.weights(&host());
    let one = |w: Want| {
        let (dims, v) = made.stored(&w.name).unwrap();
        (w.name, dims, v)
    };
    t.x.tensors().into_iter().map(one).collect()
}

/// What `Features` says, but for the rotation (which does not compare).
fn told(x: &Features) -> impl PartialEq + std::fmt::Debug + use<> {
    (
        (x.hidden, x.vocab, x.eps, x.rope.clone(), x.scales, x.layers.clone(), x.draft, x.drafts),
        (x.streams, x.altup, x.delta, x.output, x.out_norm, x.eos.clone(), x.max_positions),
        (x.stem.clone(), x.norm, x.post, x.causal, x.positions, x.types, x.emb_normed, x.table, x.passes, x.given),
        (x.local.clone(), x.caps, x.expert_widths.clone()),
    )
}

/// The features of every toy are read back off its file, under any name whose
/// table entry leaves nothing special, and the file loads as the model it was
/// written from.
#[test]
fn every_combination_of_features_is_found_and_built() {
    let _path = steady();
    for t in Toy::all() {
        let path = t.file(false);
        let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", t.name));
        assert_eq!(told(&x), told(&t.x), "{}", t.name);
        let want = logits(&t.graph(&host()));
        near(t.name, &want, &logits(&load(&path)));
        // A name nobody has heard of, made of the same blocks.
        let plain = super::arch::facts(t.arch);
        if (plain.delta_gate, plain.renormalize, plain.windows.is_none(), plain.no_rope) == (super::arch::Facts::default().delta_gate, true, true, super::arch::NoRope::Never) {
            let renamed = Toy { arch: "somebody", ..t.clone() };
            near(t.name, &want, &logits(&load(&renamed.file(false))));
        }
    }
}

/// First logits of the toys that always had experts, as the loaders this one replaced computed them
/// (each family's own config, name table, module tree and wiring).
#[test]
fn the_toys_answer_as_the_family_loaders_did() {
    let _path = steady();
    for (name, want) in GOLDEN {
        let t = Toy::all().into_iter().find(|t| t.name == name).unwrap();
        let got = logits(&load(&t.file(false)));
        let at = got.len() - super::toys::VOCAB;
        near(name, &want, &got[at..at + 4]);
    }
}

const GOLDEN: [(&str, [f32; 4]); 3] = [
    ("routed", [0.64715, -0.8965158, -0.18515041, 0.8640534]),
    ("delta_routed_draft", [0.18610352, -0.06232834, 0.22401455, 1.2696408]),
    ("streams", [0.041870117, -0.41637328, 0.9506291, -0.68346107]),
];

/// The last hidden states of an encoder, the logits of a decoder over some
/// memory; `plain`: by the plain forward.
fn answers(g: &Graph, plain: bool) -> Vec<f32> {
    use super::ir::Modality;
    use super::reference::Reference;
    let made = |seed: u64, shape: [usize; 3]| {
        let mut s = seed;
        let v: Vec<f32> = (0..shape.iter().product())
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        Tensor::<3>::from_data(burn::tensor::TensorData::new(v, shape), &host())
    };
    let flat = |h: Tensor<3>| {
        let [b, t, d] = h.dims();
        values(h.reshape([b * t, d]))
    };
    match g.modality {
        Modality::Encoder if plain => flat(Reference(g).encode(&IDS, None, &host())),
        Modality::Encoder => flat(g.hidden(&IDS, 0, &mut g.fresh_cache(), &host())),
        Modality::FeatureEncoder => {
            let frames = made(5, [1, 8, 32]);
            flat(if plain { Reference(g).encode(&[], Some(frames), &host()) } else { g.encode(frames, &host()) })
        }
        Modality::CausalLm => {
            let mut c = g.fresh_cache();
            g.set_memory(&mut c, &made(9, [1, 6, super::toys::HIDDEN]));
            let mut step = |ids: &[u32], past| values(if plain { Reference(g).forward(ids, past, &mut c, &host()) } else { g.forward(ids, past, &mut c, &host()) });
            let mut out = step(&IDS, 0);
            out.extend(step(&[33], IDS.len()));
            out
        }
    }
}

/// A sentence encoder and both halves of an encoder-decoder are found by
/// what their files hold, and run as the plain forward does.
#[test]
fn encoders_are_found_and_built_like_any_model() {
    let _path = steady();
    let [enc, dec] = Toy::halves();
    for t in [Toy::sentence(), Toy::shared(), Toy::embedding(), Toy::rotary_encoder(), enc, dec] {
        let path = t.file(false);
        let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", t.arch));
        assert_eq!(told(&x), told(&t.x), "{}", t.arch);
        let g = load(&path);
        let want = answers(&g, true);
        assert!(want.iter().any(|v| v.abs() > 1e-2));
        near(t.arch, &want, &answers(&g, false));
        near(t.arch, &want, &answers(&t.graph(&host()), false));
    }
}

/// The rows of [`Toy::rotary_encoder`] over `ids`, in f64: segment kind 0
/// added and normed, queries and keys turned by their positions (halves,
/// base 1000), every token seen by every other, each part normed after it
/// joins the residual. No learned positions anywhere.
#[allow(clippy::cast_precision_loss)]
fn rotary_encoder_by_hand(m: &ByHand, ids: &[u32]) -> Vec<Vec<f64>> {
    const D: usize = 32;
    let hidden = super::toys::HIDDEN;
    let row = |name: &str, i: usize| &m.of[name][i * hidden..][..hidden];
    let plus = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    let normed = |name: &str, x: &[f64]| -> Vec<f64> {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let by = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64 + f64::from(1e-12f32)).sqrt();
        let (w, b) = (&m.of[&format!("{name}.weight")], &m.of[&format!("{name}.bias")]);
        x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) / by * w + b).collect()
    };
    let turned = |x: &[f64], at: usize| -> Vec<f64> {
        let mut y = vec![0.0; D];
        for k in 0..D / 2 {
            let (s, c) = (at as f64 / 1000f64.powf(2.0 * k as f64 / D as f64)).sin_cos();
            y[k] = x[k] * c - x[k + D / 2] * s;
            y[k + D / 2] = x[k + D / 2] * c + x[k] * s;
        }
        y
    };
    let mut xs: Vec<Vec<f64>> = ids.iter().map(|&i| normed("token_embd_norm", &plus(row("token_embd.weight", i as usize), row("token_types.weight", 0)))).collect();
    for l in 0..m.t.x.layers.len() {
        let b = |f: &str| format!("blk.{l}.{f}");
        let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|p| xs.iter().map(|x| m.times(&b(&format!("{p}.weight")), x)).collect::<Vec<_>>());
        for at in 0..xs.len() {
            let mut out = Vec::new();
            for h in 0..2 {
                // One key/value head serves both query heads.
                let mine = turned(&q[at][h * D..][..D], at);
                let share: Vec<f64> = k.iter().enumerate().map(|(j, k)| (mine.iter().zip(&turned(&k[..D], j)).map(|(a, b)| a * b).sum::<f64>() / (D as f64).sqrt()).exp()).collect();
                let sum: f64 = share.iter().sum();
                out.extend((0..D).map(|d| share.iter().zip(&v).map(|(s, v)| s / sum * v[d]).sum::<f64>()));
            }
            let x = normed(&b("attn_output_norm"), &plus(&xs[at], &m.times(&b("attn_output.weight"), &out)));
            xs[at] = normed(&b("layer_output_norm"), &plus(&x, &m.routed(l, &x)));
        }
    }
    xs
}

/// A rotary encoder's file gives the rows its numbers say, alone and
/// batched beside a shorter text (padding masked, positions unmoved).
#[test]
fn a_rotary_encoders_file_is_what_its_numbers_say() {
    let _path = steady();
    let t = Toy::rotary_encoder();
    let g = load(&t.file(false));
    let want: Vec<f32> = rotary_encoder_by_hand(&ByHand::new(&t), &IDS).into_iter().flatten().map(|v| v as f32).collect();
    near("rotary encoder", &want, &answers(&g, false));
    let rows: [&[u32]; 2] = [&IDS, &IDS[..3]];
    let batched = g.hidden_batch(&rows, &host()).expect("an encoder batches");
    let [b, tt, d] = batched.dims();
    assert_eq!((b, tt), (2, IDS.len()));
    let flat = values(batched.reshape([b * tt, d]));
    near("rotary encoder, batched", &want, &flat[..IDS.len() * d]);
    let short: Vec<f32> = rotary_encoder_by_hand(&ByHand::new(&t), &IDS[..3]).into_iter().flatten().map(|v| v as f32).collect();
    near("rotary encoder, batched short", &short, &flat[tt * d..tt * d + 3 * d]);
}

/// `tensors` under a checkpoint's own names, in one file.
fn directory(tensors: Vec<(String, Vec<u64>, Vec<f32>)>, name: impl Fn(&str) -> String, config: &str) -> super::toys::WrittenDir {
    let dir = write(Toy::plain().header(), [], false).into_dir();
    let (mut header, mut payload) = (serde_json::Map::new(), Vec::<u8>::new());
    for (n, d, v) in tensors {
        let shape: Vec<u64> = d.iter().rev().copied().collect();
        let start = payload.len();
        payload.extend(v.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(name(&n), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()] }));
    }
    // A buffer older checkpoints carry.
    let start = payload.len();
    payload.extend([0u8; 16]);
    header.insert("embeddings.position_ids".into(), serde_json::json!({ "dtype": "I64", "shape": [1, 2], "data_offsets": [start, start + 16] }));
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    dir
}

/// `..ffn_up_exps.3..` as checkpoints name it.
fn experts_named(mut n: String) -> String {
    for (p, e) in ["gate", "down", "up"].into_iter().flat_map(|p| (0..4).map(move |e| (p, e))) {
        n = n.replace(&format!("ffn_{p}_exps.{e}."), &format!("mlp.experts.{e}.{p}_proj."));
    }
    n
}

/// `e` says that the model is dense, and what to do about it.
fn not_split(e: &str) {
    assert!(e.contains("is a dense model") && e.contains("must be converted to a mixture of experts first"), "{e}");
}

#[test]
fn an_encoders_checkpoint_directory_is_the_model_its_gguf_is() {
    let _path = steady();
    let t = Toy::sentence();
    let theirs = |n: &str| {
        let mut n = n.replace("blk.", "encoder.layer.");
        for (ours, hf) in [
            ("attn_output_norm", "attention.output.LayerNorm"),
            ("layer_output_norm", "output.LayerNorm"),
            ("attn_output", "attention.output.dense"),
            ("attn_q", "attention.self.query"),
            ("attn_k", "attention.self.key"),
            ("attn_v", "attention.self.value"),
            ("ffn_gate_inp", "mlp.gate"),
            ("token_embd_norm", "embeddings.LayerNorm"),
            ("token_embd", "embeddings.word_embeddings"),
            ("position_embd", "embeddings.position_embeddings"),
            ("token_types", "embeddings.token_type_embeddings"),
        ] {
            n = n.replace(ours, hf);
        }
        experts_named(n)
    };
    // The heads are what this toy differs in from the family: one k/v head.
    let config = r#"{"model_type": "bert", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 32, "type_vocab_size": 2, "layer_norm_eps": 1e-6, "hidden_act": "silu"}"#;
    let g = onboard_trunk(&directory(unstacked(stored(&t)), theirs, config), &host()).unwrap();
    near("sentence", &answers(&t.graph(&host()), false), &answers(&g, false));

}

/// Both halves of an encoder-decoder's directory are held to the check: no
/// checkpoint of one with experts is known here.
#[test]
fn a_dense_encoder_decoders_directory_is_refused() {
    let halves = Toy::halves().map(Toy::plain_dense);
    let theirs = |n: &str| {
        let mut n = format!("model.{}", n.replace("enc.", "encoder.").replace("dec.", "decoder.").replace("blk.", "layers."));
        for (ours, hf) in [
            ("cross_attn_norm", "encoder_attn_layer_norm"),
            ("cross_attn_output", "encoder_attn.out_proj"),
            ("cross_attn_q", "encoder_attn.q_proj"),
            ("cross_attn_k", "encoder_attn.k_proj"),
            ("cross_attn_v", "encoder_attn.v_proj"),
            (".attn_norm", ".self_attn_layer_norm"),
            (".attn_output", ".self_attn.out_proj"),
            (".attn_q", ".self_attn.q_proj"),
            (".attn_k", ".self_attn.k_proj"),
            (".attn_v", ".self_attn.v_proj"),
            ("ffn_norm", "final_layer_norm"),
            ("ffn_up", "fc1"),
            ("ffn_down", "fc2"),
            ("output_norm", "layer_norm"),
            ("token_embd", "embed_tokens"),
            ("position_embd", "embed_positions"),
            ("conv1d.0", "conv1"),
            ("conv1d.1", "conv2"),
        ] {
            n = n.replace(ours, hf);
        }
        n
    };
    let config = r#"{"model_type": "whisper", "is_encoder_decoder": true, "d_model": 64, "encoder_layers": 2, "encoder_attention_heads": 2,
        "decoder_layers": 2, "decoder_attention_heads": 2, "encoder_ffn_dim": 128, "decoder_ffn_dim": 128, "max_source_positions": 16,
        "max_target_positions": 32, "activation_function": "gelu", "layer_norm_eps": 1e-6, "eos_token_id": 0}"#;
    let all: Vec<_> = halves.iter().zip(["enc.", "dec."]).flat_map(|(t, half)| stored(t).into_iter().map(move |(n, d, v)| (format!("{half}{n}"), d, v))).collect();
    not_split(&super::onboard_pair(&directory(all, theirs, config), &host()).err().expect("refused").to_string());
}

fn refused(header: crate::gguf::tests::TestGguf, tensors: Vec<(String, Vec<u64>, Vec<f32>)>) -> String {
    onboard_gguf(&write(header, tensors, false), &host(), Options::default()).err().expect("refused")
}

/// What no block takes is refused by its name: a tensor, a key, a missing
/// part, another shape.
#[test]
fn what_no_block_takes_is_refused_by_name() {
    for t in Toy::all() {
        let mut more = stored(&t);
        more.push(("blk.1.attn_mystery.weight".into(), vec![4, 4], vec![0.0; 16]));
        let e = refused(t.header(), more);
        assert!(e.contains("blk.1.attn_mystery.weight"), "{}: {e}", t.name);

        let e = refused(t.header().kv_f32(&format!("{}.attention.mystery_scale", t.arch), 0.5), stored(&t));
        assert!(e.contains("attention.mystery_scale"), "{}: {e}", t.name);

        let mut fewer = stored(&t);
        let last = t.x.layers.len() - 1;
        let gone = format!("blk.{last}.attn_output.weight");
        fewer.retain(|(n, ..)| *n != gone);
        let e = refused(t.header(), fewer);
        assert!(e.contains(&gone), "{}: {e}", t.name);

        let mut other = stored(&t);
        let odd = |p: &str| other.iter().position(|(n, d, _)| n.ends_with(p) && d[0] != d[1]);
        let at = odd("attn_k.weight").or_else(|| odd("ffn_gate_exps.weight")).or_else(|| odd("ffn_up_exps.weight")).unwrap();
        let table = &mut other[at];
        table.1.swap(0, 1);
        let name = table.0.clone();
        let e = refused(t.header(), other);
        assert!(e.contains(&name), "{}: {e}", t.name);
    }
}

/// Settings that change the arithmetic are honoured or refused, not passed
/// over.
#[test]
fn settings_no_block_honours_are_refused() {
    let t = Toy::plain();
    let k = |s: &str| format!("{}.{s}", t.arch);
    let e = refused(t.header().kv_f32(&k("expert_weights_scale"), 0.5), stored(&t));
    assert!(e.contains("expert_weights_scale"), "{e}");
    // At the value that leaves the plain model it says nothing.
    load(&write(t.header().kv_f32(&k("expert_weights_scale"), 1.0), stored(&t), false));
    let e = refused(t.header().kv_str(&k("rope.scaling.type"), "longrope"), stored(&t));
    assert!(e.contains("longrope"), "{e}");
    let streams = Toy::streams();
    let e = refused(streams.header().kv_f32(&format!("{}.residual_scale", streams.arch), 0.5), stored(&streams));
    assert!(e.contains("residual streams"), "{e}");
    let e = refused(t.header().kv_u32(&k("attention.sliding_window"), 128), stored(&t));
    assert!(e.contains("128"), "{e}");
    load(&write(t.header().kv_u32(&k("attention.sliding_window"), 512), stored(&t), false));
    let e = refused(Toy { arch: "gemma3n", ..t.clone() }.header(), stored(&t));
    assert!(e.contains("gemma3n"), "{e}");
}

/// Attention beside the feed-forward part over one shared norm, the
/// windowed layers turning and the whole-text one not: read off the
/// tensors, run as written, and a header that says otherwise refused.
#[test]
fn attention_beside_the_feed_forward_part_reads_one_norm() {
    let _path = steady();
    let t = Toy::beside();
    let x = Features::of(&GgufFile::open(&t.file(false)).unwrap()).unwrap();
    assert!(x.layers.iter().all(|l| l.beside && l.attn_norm == l.ffn_norm));
    let turns: Vec<bool> = x.layers.iter().map(|l| matches!(l.mixer, Mixer::Attention(a) if a.rope && a.window.is_some())).collect();
    assert_eq!(turns, [true, true, true, false]);
    near("beside", &logits(&t.graph(&host())), &logits(&load(&t.file(false))));
    // The header saying the parts run in turn, against its own tensors.
    let e = refused(t.header().kv_u32("cohere2.use_parallel_residual", 0), stored(&t));
    assert!(e.contains("use_parallel_residual"), "{e}");
    load(&write(t.header().kv_u32("cohere2.use_parallel_residual", 1), stored(&t), false));
}

/// Mistral 3's temperature tuning: the beta a header declares scales the
/// queries past the trained context instead of capping the model there.
/// Without the trained context it steps by, it is refused by name.
#[test]
fn queries_scaled_by_position_are_not_capped_at_the_trained_context() {
    let t = Toy::plain();
    let k = |s: &str| format!("{}.{s}", t.arch);
    let e = refused(t.header().kv_f32(&k("attention.temperature_scale"), 0.1), stored(&t));
    assert!(e.contains("trained context"), "{e}");
    let header = t.header().kv_f32(&k("attention.temperature_scale"), 0.1).kv_str(&k("rope.scaling.type"), "yarn").kv_f32(&k("rope.scaling.factor"), 16.0).kv_u32(&k("rope.scaling.original_context_length"), 16);
    let path = write(header, stored(&t), false);
    let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(x.rope.query_temp, Some(crate::nn::QueryTemp { beta: 0.1, every: 16 }));
    assert_eq!(x.max_positions, t.x.max_positions, "the context stands, not the trained length");
    load(&path);
}

/// The constants a header puts on the table, the parts and the logits,
/// against the same constants multiplied into the weights where that says the
/// same: a table twice as large, and a head half as large.
#[test]
fn scales_are_the_constants_they_say() {
    let _path = steady();
    let t = Toy::plain();
    let k = |s: &str| format!("{}.{s}", t.arch);
    let times = |field: &str, by: f32| {
        let mut all = stored(&t);
        all.iter_mut().filter(|(n, ..)| n.ends_with(field)).for_each(|(_, _, v)| v.iter_mut().for_each(|v| *v *= by));
        logits(&load(&write(t.header(), all, false)))
    };
    let says = |key: &str, v: f32| logits(&load(&write(t.header().kv_f32(&k(key), v), stored(&t), false)));
    near("table", &times("token_embd.weight", 2.0), &says("embedding_scale", 2.0));
    let mut all = stored(&t);
    all.iter_mut().filter(|(n, ..)| n == "output.weight").for_each(|(_, _, v)| v.iter_mut().for_each(|v| *v *= 0.25));
    near("logits", &logits(&load(&write(t.header(), all, false))), &says("logit_scale", 4.0));
    // A part's output is linear in the last matrix of each.
    let mut all = stored(&t);
    let last = |n: &str| n.ends_with("attn_output.weight") || n.ends_with("ffn_down_exps.weight");
    all.iter_mut().filter(|(n, ..)| last(n)).for_each(|(_, _, v)| v.iter_mut().for_each(|v| *v *= 0.5));
    near("parts", &logits(&load(&write(t.header(), all, false))), &says("residual_scale", 0.5));
    // Scores are linear in the queries: 1/sqrt(32) is what they had.
    let mut all = stored(&t);
    all.iter_mut().filter(|(n, ..)| n.contains("attn_q.")).for_each(|(_, _, v)| v.iter_mut().for_each(|v| *v *= 0.5));
    near("scores", &logits(&load(&write(t.header(), all, false))), &says("attention.scale", 0.5 / 32f32.sqrt()));
}

/// Divisors the header asks for are those a file may hold as a tensor.
#[test]
fn scaled_frequencies_are_the_divisors_they_stand_for() {
    let _path = steady();
    let t = Toy::tied();
    let k = |s: &str| format!("{}.{s}", t.arch);
    let mut all = stored(&t);
    all.push(("rope_freqs.weight".into(), vec![16], vec![3.0; 16]));
    let stored_ones = logits(&load(&write(t.header(), all.clone(), false)));
    let header = || t.header().kv_str(&k("rope.scaling.type"), "linear").kv_f32(&k("rope.scaling.factor"), 3.0);
    near("linear", &stored_ones, &logits(&load(&write(header(), stored(&t), false))));
    let plain = logits(&load(&t.file(false)));
    assert!(plain.iter().zip(&stored_ones).any(|(a, b)| (a - b).abs() > 1e-3), "the divisors matter");
    // Both at once is one too many.
    let e = refused(header(), all);
    assert!(e.contains("rope_freqs.weight"), "{e}");
}

/// The three projections of an attention in one matrix load as the parts they
/// are.
#[test]
fn an_attention_in_one_matrix_loads_as_three() {
    let _path = steady();
    let mut t = Toy::plain();
    t.x.layers.iter_mut().for_each(|l| if let Mixer::Attention(a) = &mut l.mixer { (a.bias, a.k_bias) = (false, false) });
    for blocks in [false, true] {
        let mut all = stored(&t);
        for l in 0..t.x.layers.len() {
            let parts = ["attn_q", "attn_k", "attn_v"].map(|f| {
                let i = all.iter().position(|(n, ..)| *n == format!("blk.{l}.{f}.weight")).unwrap();
                all.remove(i)
            });
            let dims = vec![parts[0].1[0], parts.iter().map(|p| p.1[1]).sum()];
            all.push((format!("blk.{l}.attn_qkv.weight"), dims, parts.into_iter().flat_map(|p| p.2).collect()));
        }
        near("one matrix", &logits(&load(&t.file(blocks))), &logits(&load(&write(t.header(), all, blocks))));
    }
}

/// A file with an image tower and a draft layer of its own naming loads as
/// the text model and the draft layer it holds.
#[test]
fn an_image_tower_is_left_and_a_draft_layer_beside_the_trunk_is_found() {
    let _path = steady();
    let t = Toy::delta_draft();
    let trunk = t.x.layers.len();
    let plain = Toy::delta();
    let mut all = stored(&t);
    for (name, ..) in &mut all {
        let draft = format!("blk.{trunk}.");
        if let Some(field) = name.strip_prefix(&draft) {
            *name = match field {
                "nextn.eh_proj.weight" => "mtp.fc.weight".into(),
                "nextn.enorm.weight" => "mtp.pre_fc_norm_embedding.weight".into(),
                "nextn.hnorm.weight" => "mtp.pre_fc_norm_hidden.weight".into(),
                "nextn.shared_head_norm.weight" => "mtp.norm.weight".into(),
                f => format!("mtp.layers.0.{f}"),
            };
        }
        if let Some(l) = name.strip_suffix(".ssm_dt.bias") {
            *name = format!("{l}.ssm_dt");
        }
    }
    all.push(("v.blk.0.attn_q.weight".into(), vec![4, 4], vec![0.0; 16]));
    all.push(("mm.norm.weight".into(), vec![4], vec![0.0; 4]));
    let k = |s: &str| format!("{}.{s}", t.arch);
    let header = || plain.header().kv_u32(&k("image_token_id"), 5).kv_u32(&k("vision.block_count"), 1);
    let path = write(header(), all.clone(), false);
    let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(told(&x), told(&t.x));
    let (want, got) = (t.graph(&host()), load(&path));
    near("trunk", &logits(&want), &logits(&got));
    assert!(got.mtp.is_some());
    all.push(("mtp.layers.0.attn_mystery.weight".into(), vec![4, 4], vec![0.0; 16]));
    let e = refused(header(), all);
    assert!(e.contains("mtp.layers.0.attn_mystery.weight"), "{e}");
}

/// Matrices a converter stacked into one tensor load as the parts they are,
/// blocks or floats.
#[test]
fn stacked_matrices_load_as_their_parts() {
    let _path = steady();
    let t = Toy::streams();
    let stack = |blocks: bool| {
        let mut all = stored(&t);
        for (whole, [a, b]) in [
            ("hc_attn_down_inject", ["hc_attn_down", "hc_attn_inject"]),
            ("hc_ffn_down_inject", ["hc_ffn_down", "hc_ffn_inject"]),
            ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
            ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
        ] {
            for l in 0..t.x.layers.len() + 1 {
                let name = |f: &str| format!("blk.{l}.{f}.weight");
                let mut take = |f: &str| all.iter().position(|(n, ..)| *n == name(f)).map(|i| all.remove(i));
                let (Some((_, da, mut va)), Some((_, db, vb))) = (take(a), take(b)) else { continue };
                va.extend(vb);
                all.push((name(whole), vec![da[0], da[1] + db[1]], va));
            }
        }
        write(t.header(), all, blocks)
    };
    near("floats", &logits(&t.graph(&host())), &logits(&load(&stack(false))));
    // The stacks' heights differ from their parts', so not the same matrices
    // are in blocks: near, by what 8 bits round.
    let (a, b) = (logits(&load(&t.file(true))), logits(&load(&stack(true))));
    let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 0.1 * peak));
}

/// A family whose q and k rows are stored for adjacent rotary pairs computes
/// what the same weights in the kernels' order do.
#[test]
fn adjacent_rotary_pairs_are_put_back() {
    for (t, blocks) in [(Toy::plain(), false), (Toy::tied(), false), (Toy::plain(), true)] {
        let mut all = stored(&t);
        for (name, dims, v) in &mut all {
            let Some(heads) = [("attn_q.", 2), ("attn_k.", 1)].iter().find(|(f, _)| name.contains(f)).map(|(_, h)| *h) else { continue };
            // Row `2i + j` of a head is what the kernels want at `i + 16j`.
            let row = if dims.len() == 2 { usize::try_from(dims[0]).unwrap() } else { 1 };
            let from = v.clone();
            for h in 0..heads {
                for (i, j) in (0..16).flat_map(|i| [(i, 0), (i, 1)]) {
                    let (to, at) = (h * 32 + 2 * i + j, h * 32 + i + 16 * j);
                    v[to * row..(to + 1) * row].copy_from_slice(&from[at * row..(at + 1) * row]);
                }
            }
        }
        let theirs = Toy { arch: "llama", ..t.clone() };
        near(t.name, &logits(&load(&t.file(blocks))), &logits(&load(&write(theirs.header(), all, blocks))));
    }
}

/// A toy, and files of its weights stored in a rotated basis as Prism's
/// converter stores them: one that says so, one that does not. Two
/// projections are left plain: the contract is per weight.
pub(super) fn folded() -> (Toy, super::toys::Written, super::toys::Written) {
    use crate::nn::hadamard::{HadamardSpec, tiled_to_grouped_host};
    let mut t = Toy::delta();
    t.x.output = Output::Head;
    let d = t.x.delta.unwrap();
    let block = 32u32;
    let folded: Vec<String> = stored(&t)
        .into_iter()
        .map(|(n, ..)| n)
        .filter(|n| {
            let field = n.rsplitn(3, '.').nth(1).unwrap_or("");
            ["attn_q", "attn_v", "attn_output", "attn_qkv", "ssm_out", "output"].contains(&field)
        })
        .collect();
    let mut all = stored(&t);
    let signs: Vec<(usize, Vec<f32>)> = [64usize, 128].map(|w| (w, mummu_mix::hadamard::sign_diagonal(w as u64 * 11 + 3, w))).to_vec();
    let spec = HadamardSpec {
        block: block as usize,
        signs: signs.iter().cloned().collect(),
        weights: folded.iter().cloned().collect(),
        inverses: std::iter::once("token_embd.weight".to_string()).collect(),
        gdn_v_grouped: true,
    };
    for (name, dims, v) in &mut all {
        if !(spec.folds(name) || spec.inverts(name)) {
            continue;
        }
        // A file's row is one output's weights over the inputs.
        for row in v.chunks_exact_mut(usize::try_from(dims[0]).unwrap()) {
            if name.ends_with("ssm_out.weight") {
                let g = tiled_to_grouped_host(row, d.n_k_heads, d.n_v_heads, d.d_state);
                row.copy_from_slice(&g);
            }
            spec.forward_host(row).unwrap();
        }
    }
    let names: Vec<&str> = folded.iter().map(String::as_str).collect();
    let ints = |v: &[f32]| -> Vec<i32> { v.iter().map(|&s| if s > 0.0 { 1 } else { -1 }).collect() };
    let header = t
        .header()
        .kv_u32("prism.hadamard.version", 1)
        .kv_u32("prism.hadamard.block_size", block)
        .kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        .kv_str("prism.hadamard.axis", "input-last-dimension")
        .kv_str("prism.hadamard.sign_mode", "explicit")
        .kv_i32_array("prism.hadamard.sign_widths", &[64, 128])
        .kv_i32_array("prism.hadamard.sign_values", &signs.iter().flat_map(|(_, v)| ints(v)).collect::<Vec<_>>())
        .kv_str_array("prism.hadamard.weight_names", &names)
        .kv_str_array("prism.hadamard.inverse_weight_names", &["token_embd.weight"])
        .kv_u32("prism.hadamard.gdn_v_grouped", 1);
    let path = write(header, all.clone(), false);
    let bare = write(t.header(), all, false);
    (t, path, bare)
}

/// Weights stored in a rotated basis answer as the plain ones when the header
/// says they are.
#[test]
fn a_folded_checkpoint_answers_as_the_plain_one() {
    use crate::nn::hadamard::Fold;
    let _serial = crate::flex::gdn::TOGGLE_LOCK.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (t, path, bare) = folded();
    let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap();
    let f = x.folded.expect("the contract is found");
    assert!(f.head && f.table);
    assert!(f.layers[0].has(Fold::Qkv) && !f.layers[0].has(Fold::Z) && f.layers[0].has(Fold::Out));
    assert!(f.layers[1].has(Fold::Q) && !f.layers[1].has(Fold::K) && f.layers[1].has(Fold::V));
    let want = logits(&t.graph(&host()));
    near("folded", &want, &logits(&load(&path)));
    // Without the contract the same weights are another model.
    let bare = logits(&load(&bare));
    assert!(want.iter().zip(&bare).any(|(a, b)| (a - b).abs() > 1e-2));
}

/// Experts one tensor each, as checkpoints keep them, beside stacked ones.
fn unstacked(all: Vec<(String, Vec<u64>, Vec<f32>)>) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    all.into_iter()
        .flat_map(|(n, d, v)| {
            let Some(prefix) = n.strip_suffix("_exps.weight") else { return vec![(n, d, v)] };
            let len = v.len() / usize::try_from(d[2]).unwrap();
            v.chunks(len).enumerate().map(|(e, v)| (format!("{prefix}_exps.{e}.weight"), d[..2].to_vec(), v.to_vec())).collect()
        })
        .collect()
}

#[test]
fn experts_in_tensors_of_their_own_are_the_same_rows() {
    let t = Toy::routed();
    near("unstacked", &logits(&t.graph(&host())), &logits(&load(&write(t.header(), unstacked(stored(&t)), false))));
}

/// `t` as a Hugging Face checkpoint in two shards.
fn checkpoint(t: &Toy, config: &str) -> super::toys::WrittenDir {
    checkpoint_of(t, stored(t), config)
}

/// The same with `tensors` for its own.
fn checkpoint_of(t: &Toy, tensors: Vec<(String, Vec<u64>, Vec<f32>)>, config: &str) -> super::toys::WrittenDir {
    let hf = |n: &str| -> String {
        let n = match n {
            "token_embd.weight" => return "model.embed_tokens.weight".into(),
            "output_norm.weight" => return "model.norm.weight".into(),
            "token_embd_norm.weight" => return "model.embedding_norm.weight".into(),
            "output.weight" => return "lm_head.weight".into(),
            n => n.replace("blk.", "model.layers."),
        };
        let conv = t.arch == "lfm2";
        let mut n = n.replace(".attn_output.", if conv { ".self_attn.out_proj." } else { ".self_attn.o_proj." });
        for p in ["q", "k", "v"] {
            let norm = if conv { "layernorm" } else { "norm" };
            n = n.replace(&format!(".attn_{p}_norm."), &format!(".self_attn.{p}_{norm}.")).replace(&format!(".attn_{p}."), &format!(".self_attn.{p}_proj."));
        }
        n = n.replace(".attn_norm.", if conv { ".operator_norm." } else { ".input_layernorm." });
        n = n.replace(".ffn_norm.", if conv { ".ffn_norm." } else { ".post_attention_layernorm." });
        experts_named(n).replace(".ffn_gate_inp.", ".mlp.gate.").replace(".shortconv.conv.", ".conv.conv.").replace(".shortconv.", ".conv.")
    };
    let dir = write(t.header(), [], false).into_dir();
    let all = unstacked(tensors);
    let half = all.len() / 2;
    let mut index = serde_json::Map::new();
    for (i, part) in [&all[..half], &all[half..]].into_iter().enumerate() {
        let file = format!("model-0000{}-of-00002.safetensors", i + 1);
        let (mut header, mut payload) = (serde_json::Map::new(), Vec::<u8>::new());
        for (n, d, v) in part {
            let mut shape: Vec<u64> = d.iter().rev().copied().collect();
            if n.contains("shortconv.conv.") {
                shape.insert(1, 1);
            }
            let start = payload.len();
            payload.extend(v.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(hf(n), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()] }));
            index.insert(hf(n), file.clone().into());
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        std::fs::write(dir.join(file), bytes).unwrap();
    }
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({ "weight_map": index }).to_string()).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    dir
}

fn config(t: &Toy, more: &str) -> String {
    let theta = if t.arch == "lfm2" { r#""rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "norm_eps": 1e-6"# } else { r#""rope_theta": 10000.0, "rms_norm_eps": 1e-6"# };
    format!(
        r#"{{"model_type": "{}", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 32, "max_position_embeddings": 512, "eos_token_id": [0, 7], "num_experts": 4, "num_experts_per_tok": 2, {theta} {more}}}"#,
        t.arch
    )
}

/// A checkpoint directory is the model its GGUF is: names, shards, stacked
/// and single experts, the depthwise kernel's extra axis.
#[test]
fn a_checkpoint_directory_is_the_model_its_gguf_is() {
    let _path = steady();
    for (t, more) in [
        (Toy::plain(), r#", "tie_word_embeddings": false, "sliding_window": 128, "use_sliding_window": false"#),
        (Toy::tied(), r#", "tie_word_embeddings": true, "rope_scaling": null"#),
        (Toy::conv(), r#", "conv_L_cache": 3"#),
        (Toy::routed(), r#", "norm_topk_prob": false"#),
    ] {
        let dir = checkpoint(&t, &config(&t, more));
        let g = onboard_dir(&dir, &host()).unwrap_or_else(|e| panic!("{}: {e}", t.arch));
        assert_eq!(g.eos, [0, 7], "{}: every stop id", t.arch);
        near(t.arch, &logits(&t.graph(&host())), &logits(&g));
        // Up to the final norm: what the head of the whole model reads.
        let trunk = onboard_trunk(&dir, &host()).unwrap();
        let hidden = |g: &Graph| {
            let h = g.hidden(&IDS, 0, &mut g.fresh_cache(), &host());
            let [_, t, d] = h.dims();
            values(h.reshape([t, d]))
        };
        near(t.arch, &hidden(&g), &hidden(&trunk));
    }
}

#[test]
fn a_checkpoints_settings_are_honoured_or_refused() {
    let t = Toy::tied();
    let why = |more: &str| onboard_dir(&checkpoint(&t, &config(&t, more)), &host()).err().expect("refused").to_string();
    for (more, says) in [
        // Dynamic is a supported stretch now; what it still refuses by name is
        // the factor-less mode. The accepted shapes' arithmetic is pinned in attn_config.
        (r#", "rope_scaling": {"type": "dynamic"}"#, "dynamic"),
        (r#", "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}"#, "yarn"),
        (r#", "rope_parameters": {"rope_type": "default", "rope_theta": 5000.0}"#, "twice"),
        (r#", "sliding_window": 128"#, "128"),
        (r#", "sliding_window": 128, "use_sliding_window": true"#, "128"),
        (r#", "hidden_act": "mystery_act""#, "mystery_act"),
        (r#", "tie_word_embeddings": false"#, "not tied"),
    ] {
        let e = why(more);
        assert!(e.contains(says), "{more}: {e}");
    }
    // The gate of the experts is the one it says, in the form it says.
    for (says, act) in [("gelu", crate::nn::Activation::Gelu), ("gelu_pytorch_tanh", crate::nn::Activation::GeluTanh)] {
        let mut want = t.clone();
        for l in &mut want.x.layers {
            if let FeedForward::Routed { act: a, .. } = &mut l.ffn {
                *a = act;
            }
        }
        let g = onboard_dir(&checkpoint(&t, &config(&t, &format!(r#", "hidden_act": "{says}""#))), &host()).unwrap();
        let y = values(g.forward(&IDS, 0, &mut g.new_cache(), &host()));
        let by = off(&y[y.len() - super::toys::VOCAB..], by_hand(&want, &IDS).last().unwrap());
        assert!(by < 2e-4, "{says}: apart by {by}");
    }
    // Scaled frequencies are the header's.
    let dir = checkpoint(&t, &config(&t, r#", "rope_scaling": {"type": "linear", "factor": 2.0}"#));
    let k = |s: &str| format!("{}.{s}", t.arch);
    let same = t.header().kv_str(&k("rope.scaling.type"), "linear").kv_f32(&k("rope.scaling.factor"), 2.0);
    near("linear", &logits(&load(&write(same, stored(&t), false))), &logits(&onboard_dir(&dir, &host()).unwrap()));
}

/// Tokens past the table: ones no text turns into are left out, and one that
/// is a piece of text is refused.
#[test]
fn tokens_without_a_row_are_left_out_or_refused() {
    let t = Toy::tied();
    let file = |extra: &str, kind: i32| {
        let mut tokens: Vec<String> = (0..super::toys::VOCAB).map(|i| char::from_u32(0x4e00 + u32::try_from(i).unwrap()).unwrap().to_string()).collect();
        (tokens[0], tokens[1], tokens[2]) = ("<unk>".into(), "<s>".into(), "<".into());
        for (i, c) in "image>".chars().enumerate() {
            tokens[3 + i] = c.to_string();
        }
        tokens.push(extra.into());
        let mut types = vec![1; tokens.len()];
        (types[0], types[1], types[super::toys::VOCAB]) = (2, 3, kind);
        let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let header = t.header().kv_str("tokenizer.ggml.model", "llama").kv_str_array("tokenizer.ggml.tokens", &tokens).kv_i32_array("tokenizer.ggml.token_type", &types);
        header.kv_f32_array("tokenizer.ggml.scores", &vec![0.0; tokens.len()]).kv_u32("tokenizer.ggml.bos_token_id", 1).kv_bool("tokenizer.ggml.add_space_prefix", false)
    };
    let e = refused(file("<image>", 1), stored(&t));
    assert!(e.contains("<image>") && e.contains("piece of text"), "{e}");
    for kind in [3, 4, 5] {
        let ob = onboard_gguf(&write(file("<image>", kind), stored(&t), false), &host(), Options::default()).unwrap();
        near("the same model", &logits(&ob.graph), &logits(&t.graph(&host())));
        let ids = ob.tokenizer.expect("a tokenizer").encode("<image>", true).unwrap().get_ids().to_vec();
        assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7, 8], "its letters");
    }
}

#[test]
#[should_panic(expected = "has no row")]
fn an_id_past_the_table_is_named() {
    let g = Toy::tied().graph(&host());
    let past = u32::try_from(super::toys::VOCAB).unwrap();
    g.forward(&[1, past], 0, &mut g.new_cache(), &host());
}

/// Headers from before the converters wrote the rotation and the epsilon: the
/// architecture's own, as a header of today says them.
#[test]
fn an_old_header_without_its_rotation_has_the_architectures() {
    let of = |f: &GgufFile| Features::of(f).unwrap();
    for layers in [6, 34] {
        let mut t = Toy::windowed();
        t.x.layers = (0..layers).map(|l| t.x.layers[l % 3]).collect();
        t.x.eps = 1e-6;
        let k = |s: &str| format!("{}.{s}", t.arch);
        let mut old = GgufFile::open(&write(t.header(), stored(&t), false)).unwrap();
        old.metadata.retain(|(key, _)| ![k("rope.freq_base"), k("attention.layer_norm_rms_epsilon")].contains(key));
        let mut new = t.header();
        if layers == 34 {
            new = new.kv_str(&k("rope.scaling.type"), "linear").kv_f32(&k("rope.scaling.factor"), 8.0);
        }
        let new = of(&GgufFile::open(&write(new, stored(&t), false)).unwrap());
        let old = of(&old);
        assert!((old.eps - new.eps).abs() < 1e-12, "{} {}", old.eps, new.eps);
        assert_eq!((format!("{:?}", old.rope()), format!("{:?}", old.local)), (format!("{:?}", new.rope()), format!("{:?}", new.local)));
        assert_eq!(old.rope().divide.is_some(), layers == 34);
    }
}

/// Feature tests read these off the graph or the header, not off a name.
#[test]
fn a_layers_kind_follows_from_its_tensors() {
    let of = |t: Toy| Features::of(&GgufFile::open(&t.file(false)).unwrap()).unwrap();
    let x = of(Toy::mixture());
    assert!(matches!(x.layers[0], super::features::Layer { mixer: Mixer::ShortConv { kernel: 3 }, ffn: FeedForward::Routed { shared: Some(_), .. }, .. }));
    assert_eq!(x.layers[1].mixer, Mixer::DeltaNet);
    let Mixer::Attention(gated) = x.layers[2].mixer else { panic!("attention") };
    assert!(gated.output_gate && gated.qk_norm == Some(QkNorm::Head) && !gated.bias);
    let Mixer::Attention(plain) = of(Toy::plain()).layers[0].mixer else { panic!("attention") };
    assert!(plain.bias && plain.qk_norm.is_none() && !plain.output_gate);
    let Mixer::Attention(whole) = of(Toy::routed()).layers[0].mixer else { panic!("attention") };
    assert_eq!(whole.qk_norm, Some(QkNorm::Projection));
}

/// Which layers turn: the family's rule where the header is silent, the
/// header's own pattern where it speaks, and a hybrid's global layers
/// only where a window makes them a kind of their own.
#[test]
fn layers_without_rotary_positions_are_the_ones_named() {
    let turns = |x: &Features| x.layers.iter().map(|l| matches!(l.mixer, Mixer::Attention(a) if a.rope)).collect::<Vec<_>>();
    let of = |t: &Toy| Features::of(&GgufFile::open(&t.file(false)).unwrap()).unwrap();
    assert_eq!(turns(&of(&Toy::no_rope())), [true, true, true, false, true, true, true, false]);
    assert_eq!(turns(&of(&Toy::hybrid_no_rope())), [true, true, true, false]);
    // The header's pattern over the family's rule, and a short one refused.
    let t = Toy::no_rope();
    let k = format!("{}.attention.rope_pattern", t.arch);
    let said = t.header().kv_i32_array(&k, &[1, 0, 1, 1, 1, 1, 1, 1]);
    assert_eq!(turns(&Features::of(&GgufFile::open(&write(said, stored(&t), false)).unwrap()).unwrap()), [true, false, true, true, true, true, true, true]);
    let short = t.header().kv_i32_array(&k, &[1, 1]);
    let Err(why) = Features::of(&GgufFile::open(&write(short, stored(&t), false)).unwrap()) else { panic!("expected short rope_pattern error") };
    assert!(why.contains("rope_pattern has 2 flags for 8 layers"), "{why}");
    // No window anywhere: the global size turns throughout.
    let mut t = Toy::hybrid_no_rope();
    for l in &mut t.x.layers {
        if let Mixer::Attention(a) = &mut l.mixer {
            (a.window, a.rope) = (None, true);
        }
    }
    assert_eq!(turns(&of(&t)), [true; 4]);
}

/// Architectures are known by name in [`super::arch`] alone: no other code of
/// the graph path, the tuner or the kernels compares against one.
#[test]
fn family_names_appear_in_the_table_only() {
    // By task or format, not by architecture: the model catalogue, chat
    // formats, tokenizer splits, image projectors; and what is not a language
    // model. The conversion harnesses under convert/ name a family by design —
    // judged chat templates, model_type detection, per-architecture activation
    // tables and the GGUF tokenizer metadata of a written file.
    let apart = ["onboard/arch.rs", "registry.rs", "chat.rs", "tokenizer.rs", "template.rs", "tok_config.rs", "manage.rs", "vision.rs", "convert/judge.rs", "convert/rank.rs", "convert/teacher.rs", "convert/rank/write.rs"];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let (mut dirs, mut seen) = (vec![root.clone()], 0);
    while let Some(dir) = dirs.pop() {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            let name = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
            if !name.ends_with(".rs") || apart.contains(&name.as_str()) || name.contains("tests.rs") || name.ends_with("toys.rs") {
                continue;
            }
            seen += 1;
            let text = std::fs::read_to_string(&p).unwrap();
            // Tests may name a model; they stand last in a file.
            let end = ["mod ", "pub(crate) mod ", "pub mod "].iter().filter_map(|m| text.find(&format!("#[cfg(test)]\n{m}"))).min();
            let code = &text[..end.unwrap_or(text.len())];
            // `llama3` is also what a header calls one way of scaling frequencies.
            let code = code.replace("\"llama3\"", "").replace("\"llama_4_scaling_beta\"", "");
            for (i, line) in code.lines().enumerate().filter(|(_, l)| !l.trim_start().starts_with("//")) {
                let named = ["\"qwen", "\"lfm", "\"olmoe", "\"llama", "\"gemma", "\"mistral", "qwen4exp."].iter().find(|n| line.contains(**n));
                assert!(named.is_none(), "{name}:{}: {line}", i + 1);
            }
        }
    }
    assert!(seen > 50, "the sources are there");
}

/// A layer's rows as loops over the numbers of its file, in f64: what
/// [`Toy::windowed`] says it is, written down apart from every block.
struct ByHand<'a> {
    t: &'a Toy,
    of: std::collections::HashMap<String, Vec<f64>>,
    /// The scores each router gave, a row a token, and how many rows each
    /// layer has read: tokens come in the same order to every layer.
    scores: std::cell::RefCell<std::collections::HashMap<usize, Vec<Vec<f64>>>>,
    read: std::cell::RefCell<std::collections::HashMap<usize, usize>>,
}

/// `act` of `g`, in f64.
fn bend(act: crate::nn::Activation, g: f64) -> f64 {
    match act {
        crate::nn::Activation::Silu => g / (1.0 + (-g).exp()),
        crate::nn::Activation::GeluTanh => 0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044_715 * g.powi(3))).tanh()),
        // erf by its series.
        crate::nn::Activation::Gelu => {
            let z = g / 2f64.sqrt();
            let erf = (0..60).scan(z, |term, n| {
                let now = *term / f64::from(2 * n + 1);
                *term *= -z * z / f64::from(n + 1);
                Some(now)
            });
            0.5 * g * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * erf.sum::<f64>())
        }
        other => panic!("no formula for {other:?}"),
    }
}

impl<'a> ByHand<'a> {
    fn new(t: &'a Toy) -> Self {
        Self { t, of: stored(t).into_iter().map(|(n, _, v)| (n, v.into_iter().map(f64::from).collect())).collect(), scores: std::cell::RefCell::default(), read: std::cell::RefCell::default() }
    }

    /// Over the values of `t`'s file at `path`, which blocks have rounded.
    fn of_file(t: &'a Toy, path: &Path) -> Self {
        let f = GgufFile::open(path).unwrap();
        let of = t.x.tensors().into_iter().map(|w| (w.name.clone(), f.read_tensor_f32(&w.name).unwrap().into_iter().map(f64::from).collect())).collect();
        Self { of, ..Self::new(t) }
    }

    fn times(&self, name: &str, x: &[f64]) -> Vec<f64> {
        self.of[name].chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }

    fn normed(&self, name: &str, x: &[f64]) -> Vec<f64> {
        #[allow(clippy::cast_precision_loss)]
        let n = x.len() as f64;
        if self.t.x.norm == super::features::NormKind::Layer {
            let mean = x.iter().sum::<f64>() / n;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            let bias = name.strip_suffix(".weight").and_then(|s| self.of.get(&format!("{s}.bias")));
            return x
                .iter()
                .zip(&self.of[name])
                .enumerate()
                .map(|(i, (v, g))| (v - mean) * g / (var + self.t.x.eps).sqrt() + bias.map_or(0.0, |b| b[i]))
                .collect();
        }
        let mean = x.iter().map(|v| v * v).sum::<f64>() / n;
        x.iter().zip(&self.of[name]).map(|(v, g)| v * g / (mean + self.t.x.eps).sqrt()).collect()
    }

    /// Layer `l`'s experts without a gate: the units of the `top_k` best
    /// scored experts fire, the others give nothing, and every unit's output
    /// is added plainly, the down bias once. With every expert on, the dense
    /// part they were split from, units nowhere cut.
    fn ungated(&self, l: usize, x: &[f64]) -> Vec<f64> {
        let FeedForward::Routed { act, top_k, ungated: Some(u), shared, .. } = self.t.x.layers[l].ffn else { panic!("experts without a gate") };
        let b = |f: &str| format!("blk.{l}.{f}");
        let mut scores = self.times(&b("ffn_gate_inp.weight"), x);
        if u.router_bias {
            scores.iter_mut().zip(&self.of[&b("ffn_gate_inp.bias")]).for_each(|(s, b)| *s += b);
        }
        let mut best: Vec<usize> = (0..scores.len()).collect();
        best.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        best.truncate(top_k);
        let widths = &self.t.x.expert_widths[l];
        let on: Vec<bool> = widths.iter().enumerate().flat_map(|(e, &w)| std::iter::repeat_n(best.contains(&e), w)).collect();
        let mut mid = self.times(&b("ffn_up_exps.weight"), x);
        assert_eq!(mid.len(), on.len(), "a unit a row");
        for (j, m) in mid.iter_mut().enumerate() {
            let pre = *m + if u.up_bias { self.of[&b("ffn_up_exps.bias")][j] } else { 0.0 };
            *m = if on[j] { bend(act, pre) } else { 0.0 };
        }
        let mut out = self.times(&b("ffn_down_exps.weight"), &mid);
        if u.down_bias {
            out.iter_mut().zip(&self.of[&b("ffn_down.bias")]).for_each(|(o, b)| *o += b);
        }
        // The one every token runs, added plainly.
        if shared.is_some() {
            let mut mid = self.times(&b("ffn_up_shexp.weight"), x);
            for (j, m) in mid.iter_mut().enumerate() {
                *m = bend(act, *m + if u.shared_bias { self.of[&b("ffn_up_shexp.bias")][j] } else { 0.0 });
            }
            out.iter_mut().zip(self.times(&b("ffn_down_shexp.weight"), &mid)).for_each(|(o, v)| *o += v);
        }
        out
    }

    /// Layer `l`'s feed-forward part: the two of four experts with the best
    /// scores, by their shares of the two, and one every token runs. A layer
    /// without a router takes the scores of the last one before it that has.
    fn routed(&self, l: usize, x: &[f64]) -> Vec<f64> {
        if matches!(self.t.x.layers[l].ffn, FeedForward::Routed { ungated: Some(_), .. }) {
            return self.ungated(l, x);
        }
        let own = |l: usize| format!("blk.{l}.ffn_gate_inp.weight");
        if self.of.contains_key(&own(l)) {
            self.scores.borrow_mut().entry(l).or_default().push(self.times(&own(l), x));
        }
        let leader = (0..=l).rev().find(|&l| self.of.contains_key(&own(l))).unwrap();
        let at = *self.read.borrow_mut().entry(l).and_modify(|n| *n += 1).or_insert(0);
        let scores = self.scores.borrow()[&leader][at].clone();
        let FeedForward::Routed { act, shared, .. } = self.t.x.layers[l].ffn else { panic!("a routed layer") };
        let bent = |g: f64| bend(act, g);
        let mut best: Vec<usize> = (0..scores.len()).collect();
        best.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        best.truncate(2);
        let sum: f64 = best.iter().map(|&e| scores[e].exp()).sum();
        let mut out = vec![0.0; x.len()];
        for e in best {
            let of = |p: &str, x: &[f64]| -> Vec<f64> {
                let all = &self.of[&format!("blk.{l}.ffn_{p}_exps.weight")];
                let one = all.len() / scores.len();
                all[e * one..][..one].chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
            };
            let mid: Vec<f64> = of("gate", x).into_iter().zip(of("up", x)).map(|(g, u)| bent(g) * u).collect();
            out.iter_mut().zip(of("down", &mid)).for_each(|(o, v)| *o += scores[e].exp() / sum * v);
        }
        if let Some(s) = shared {
            let by = if s.gated { 1.0 / (1.0 + (-self.times(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), x)[0]).exp()) } else { 1.0 };
            let of = |p: &str, x: &[f64]| self.times(&format!("blk.{l}.ffn_{p}_shexp.weight"), x);
            let mid: Vec<f64> = of("gate", x).into_iter().zip(of("up", x)).map(|(g, u)| bent(g) * u).collect();
            out.iter_mut().zip(of("down", &mid)).for_each(|(o, v)| *o += by * v);
        }
        out
    }

    /// Logits of every position of `ids`.
    #[allow(clippy::cast_precision_loss)]
    fn logits(&self, ids: &[u32]) -> Vec<Vec<f64>> {
        const D: usize = 32;
        let hidden = super::toys::HIDDEN;
        let table = &self.of["token_embd.weight"];
        let mut xs: Vec<Vec<f64>> = ids.iter().map(|&i| table[i as usize * hidden..][..hidden].iter().map(|v| v * (hidden as f64).sqrt()).collect()).collect();
        for l in 0..self.t.x.layers.len() {
            let b = |f: &str| format!("blk.{l}.{f}.weight");
            // Of three the third sees everything, at the slower base; of two
            // the second does, at the same one.
            let (every, slow) = if self.t.arch == "gemma3" { (3, 1e6f64) } else { (2, 1e4) };
            let (base, window) = if l % every == every - 1 { (slow, usize::MAX) } else { (1e4, super::toys::WINDOW) };
            let turned = |x: &[f64], at: usize| -> Vec<f64> {
                let mut y = vec![0.0; D];
                for k in 0..D / 2 {
                    let (s, c) = (at as f64 / base.powf(2.0 * k as f64 / D as f64)).sin_cos();
                    y[k] = x[k] * c - x[k + D / 2] * s;
                    y[k + D / 2] = x[k + D / 2] * c + x[k] * s;
                }
                y
            };
            let maybe = |p: &str, x: &[f64]| if self.of.contains_key(&b(p)) { self.normed(&b(p), x) } else { x.to_vec() };
            let normed: Vec<_> = xs.iter().map(|x| self.normed(&b("attn_norm"), x)).collect();
            let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|p| normed.iter().map(|x| self.times(&b(p), x)).collect::<Vec<_>>());
            for at in 0..xs.len() {
                let mut out = Vec::new();
                for h in 0..2 {
                    let head = |x: &[f64]| x[h * D..][..D].to_vec();
                    let mine = turned(&maybe("attn_q_norm", &head(&q[at])), at);
                    let seen: Vec<usize> = (0..=at).filter(|j| at - j < window).collect();
                    let scores: Vec<f64> = seen
                        .iter()
                        .map(|&j| {
                            let key = turned(&maybe("attn_k_norm", &head(&k[j])), j);
                            let s = mine.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>() / (D as f64).sqrt();
                            self.t.x.caps.scores.map_or(s, |c| f64::from(c) * (s / f64::from(c)).tanh())
                        })
                        .collect();
                    let sum: f64 = scores.iter().map(|s| s.exp()).sum();
                    out.extend((0..D).map(|d| seen.iter().zip(&scores).map(|(&j, s)| s.exp() / sum * v[j][h * D + d]).sum::<f64>()));
                }
                let add = self.normed(&b("post_attention_norm"), &self.times(&b("attn_output"), &out));
                xs[at].iter_mut().zip(&add).for_each(|(x, a)| *x += a);
                let x = self.normed(&b("ffn_norm"), &xs[at]);
                let add = self.normed(&b("post_ffw_norm"), &self.routed(l, &x));
                xs[at].iter_mut().zip(&add).for_each(|(x, a)| *x += a);
            }
        }
        xs.iter().map(|x| self.times("token_embd.weight", &self.normed("output_norm.weight", x)).into_iter().map(|v| 30.0 * (v / 30.0).tanh()).collect()).collect()
    }
}

/// The logits of [`Toy::borrowing`] over `ids`: every layer a whole text at a
/// time, its keys and values kept in a list, in f64.
#[allow(clippy::cast_precision_loss)]
fn borrowing_by_hand(m: &ByHand, ids: &[u32]) -> Vec<Vec<f64>> {
    const ROWS: usize = 8;
    let hidden = super::toys::HIDDEN;
    let gelu = |g: f64| 0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044_715 * g.powi(3))).tanh());
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
    let row = |name: &str, i: u32, w: usize, by: f64| -> Vec<f64> { m.of[name][i as usize * w..][..w].iter().map(|v| v * by).collect() };
    let mut xs: Vec<Vec<f64>> = ids.iter().map(|&i| row("token_embd.weight", i, hidden, (hidden as f64).sqrt())).collect();
    // `own[l][token]`: a table's row and a projection of the token, halves of
    // one variance.
    let layers = 6;
    let own: Vec<Vec<Vec<f64>>> = (0..layers)
        .map(|l| {
            let of = |(x, &i): (&Vec<f64>, &u32)| {
                let table = row("per_layer_token_embd.weight", i, layers * ROWS, (ROWS as f64).sqrt());
                let made: Vec<f64> = m.times("per_layer_model_proj.weight", x).into_iter().map(|v| v / (hidden as f64).sqrt()).collect();
                let made = m.normed("per_layer_proj_norm.weight", &made[l * ROWS..][..ROWS]);
                table[l * ROWS..][..ROWS].iter().zip(&made).map(|(a, b)| (a + b) / 2f64.sqrt()).collect()
            };
            xs.iter().zip(ids).map(of).collect()
        })
        .collect();
    let mut kept: Vec<Vec<(Vec<f64>, Vec<f64>)>> = Vec::new();
    for l in 0..layers {
        let b = |f: &str| format!("blk.{l}.{f}.weight");
        let far = l == 1 || l == 4;
        let (d, base, window) = if far { (32, 1e6f64, usize::MAX) } else { (16, 1e4, super::toys::WINDOW) };
        let turned = |x: &[f64], at: usize| -> Vec<f64> {
            let mut y = vec![0.0; d];
            for k in 0..d / 2 {
                let by = if far { m.of["rope_freqs.weight"][k] } else { 1.0 };
                let (s, c) = (at as f64 / base.powf(2.0 * k as f64 / d as f64) / by).sin_cos();
                (y[k], y[k + d / 2]) = (x[k] * c - x[k + d / 2] * s, x[k + d / 2] * c + x[k] * s);
            }
            y
        };
        let normed: Vec<_> = xs.iter().map(|x| m.normed(&b("attn_norm"), x)).collect();
        // Layers 3 to 5 read what 2 and 1 made.
        let from = [0, 1, 2, 2, 1, 2][l];
        if from == l {
            let made = |(at, x): (usize, &Vec<f64>)| {
                let v = m.times(&b("attn_v"), x);
                let by = rms(&v);
                (turned(&m.normed(&b("attn_k_norm"), &m.times(&b("attn_k"), x)), at), v.into_iter().map(|v| v / by).collect())
            };
            kept.push(normed.iter().enumerate().map(made).collect());
        } else {
            kept.push(Vec::new());
        }
        for at in 0..xs.len() {
            let q = m.times(&b("attn_q"), &normed[at]);
            let mut out = Vec::new();
            for h in 0..2 {
                let mine = turned(&m.normed(&b("attn_q_norm"), &q[h * d..][..d]), at);
                let seen: Vec<usize> = (0..=at).filter(|j| at - j < window).collect();
                let scores: Vec<f64> = seen.iter().map(|&j| mine.iter().zip(&kept[from][j].0).map(|(a, b)| a * b).sum()).collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                out.extend((0..d).map(|i| seen.iter().zip(&scores).map(|(&j, s)| (s - top).exp() / sum * kept[from][j].1[i]).sum::<f64>()));
            }
            let mut add = |x: &mut Vec<f64>, a: Vec<f64>| x.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
            let x = &mut xs[at];
            add(x, m.normed(&b("post_attention_norm"), &m.times(&b("attn_output"), &out)));
            let y = m.normed(&b("ffn_norm"), x);
            add(x, m.normed(&b("post_ffw_norm"), &m.routed(l, &y)));
            let gate: Vec<f64> = m.times(&b("inp_gate"), x).into_iter().zip(&own[l][at]).map(|(g, r)| gelu(g) * r).collect();
            add(x, m.normed(&b("post_norm"), &m.times(&b("proj"), &gate)));
            x.iter_mut().for_each(|v| *v *= m.of[&b("layer_output_scale")][0]);
        }
    }
    xs.iter().map(|x| m.times("token_embd.weight", &m.normed("output_norm.weight", x)).into_iter().map(|v| 30.0 * (v / 30.0).tanh()).collect()).collect()
}

/// The logits of [`Toy::tied`], [`Toy::conv`] and [`Toy::delta`] over `ids`,
/// in f64 from the papers' formulas: a layer at a time over the whole text.
#[allow(clippy::cast_precision_loss)]
fn mixers_by_hand(m: &ByHand, ids: &[u32]) -> Vec<Vec<f64>> {
    const D: usize = 32;
    let silu = |v: f64| v / (1.0 + (-v).exp());
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let hidden = super::toys::HIDDEN;
    let mut xs: Vec<Vec<f64>> = ids.iter().map(|&i| m.of["token_embd.weight"][i as usize * hidden..][..hidden].to_vec()).collect();
    // Channel `c` of `rows` at `at`: this token's value and the ones before
    // it, by the last taps; nothing before the text.
    let mixed = |taps: &[f64], rows: &[Vec<f64>], at: usize, c: usize| -> f64 {
        let k = taps.len() / rows[0].len();
        (0..k.min(at + 1)).map(|back| taps[c * k + k - 1 - back] * rows[at - back][c]).sum()
    };
    for (l, layer) in m.t.x.layers.iter().enumerate() {
        let b = |f: &str| format!("blk.{l}.{f}");
        let all = |p: &str, xs: &[Vec<f64>]| -> Vec<Vec<f64>> { xs.iter().map(|x| m.times(&b(p), x)).collect() };
        let normed: Vec<_> = if layer.after { xs.clone() } else { xs.iter().map(|x| m.normed(&b(layer.attn_norm), x)).collect() };
        let added: Vec<Vec<f64>> = match layer.mixer {
            Mixer::ShortConv { .. } => {
                let gates = all("shortconv.in_proj.weight", &normed);
                let fed: Vec<Vec<f64>> = gates.iter().map(|g| (0..hidden).map(|c| g[c] * g[2 * hidden + c]).collect()).collect();
                let taps = &m.of[&b("shortconv.conv.weight")];
                let out: Vec<Vec<f64>> = (0..xs.len()).map(|at| (0..hidden).map(|c| gates[at][hidden + c] * mixed(taps, &fed, at, c)).collect()).collect();
                all("shortconv.out_proj.weight", &out)
            }
            Mixer::Attention(a) => {
                // One pair of keys and values for both heads; the first
                // `turn` numbers of a head turn with the position.
                let turn = m.t.x.rope.dim;
                let turned = |mut x: Vec<f64>, at: usize| {
                    if !a.rope {
                        return x;
                    }
                    for k in 0..turn / 2 {
                        let (s, c) = (at as f64 / 1e4f64.powf(2.0 * k as f64 / turn as f64)).sin_cos();
                        let (u, v) = (x[k], x[k + turn / 2]);
                        (x[k], x[k + turn / 2]) = (u * c - v * s, v * c + u * s);
                    }
                    x
                };
                let [q, k, v] = ["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(|p| all(p, &normed));
                let keys: Vec<_> = k
                    .iter()
                    .enumerate()
                    .map(|(j, k)| turned(if a.qk_norm.is_some() { m.normed(&b("attn_k_norm.weight"), k) } else { k.clone() }, j))
                    .collect();
                let step = if a.output_gate { 2 * D } else { D };
                let one = |at: usize| -> Vec<f64> {
                    let head = |h: usize| {
                        let qh = &q[at][h * step..][..D];
                        let mine = turned(if a.qk_norm.is_some() { m.normed(&b("attn_q_norm.weight"), qh) } else { qh.to_vec() }, at);
                        let start = a.window.map_or(0, |w| (at + 1).saturating_sub(w));
                        let share: Vec<f64> = keys[start..=at].iter().map(|k| (mine.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (D as f64).sqrt()).exp()).collect();
                        let sum: f64 = share.iter().sum();
                        let read: Vec<f64> = (0..D).map(|d| share.iter().zip(&v[start..=at]).map(|(s, v)| s / sum * v[d]).sum()).collect();
                        let gate: Vec<f64> = if a.output_gate { q[at][h * step + D..][..D].iter().map(|g| sigmoid(*g)).collect() } else { vec![1.0; D] };
                        read.into_iter().zip(gate).map(|(r, g)| r * g).collect::<Vec<_>>()
                    };
                    [head(0), head(1)].concat()
                };
                all("attn_output.weight", &(0..xs.len()).map(one).collect::<Vec<_>>())
            }
            Mixer::DeltaNet => {
                // Two heads of queries and keys, four of values: value head
                // `h` reads key head `h % 2`.
                let c = m.t.x.delta.unwrap();
                let (qkv, z) = (all("attn_qkv.weight", &normed), all("attn_gate.weight", &normed));
                let (beta, alpha) = (all("ssm_beta.weight", &normed), all("ssm_alpha.weight", &normed));
                let taps = &m.of[&b("ssm_conv1d.weight")];
                let (bias, a) = (&m.of[&b("ssm_dt.bias")], &m.of[&b("ssm_a")]);
                let mut memory = vec![vec![0.0; D * D]; c.n_v_heads];
                let one = |at: usize| -> Vec<f64> {
                    let row: Vec<f64> = (0..qkv[at].len()).map(|c| silu(mixed(taps, &qkv, at, c))).collect();
                    let unit = |x: &[f64]| -> Vec<f64> {
                        let len = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                        x.iter().map(|v| v / len).collect()
                    };
                    let mut out = Vec::new();
                    for (h, s) in memory.iter_mut().enumerate() {
                        let q = unit(&row[h % c.n_k_heads * D..][..D]);
                        let k = unit(&row[(c.n_k_heads + h % c.n_k_heads) * D..][..D]);
                        let v = &row[(2 * c.n_k_heads + h) * D..][..D];
                        // It fades, then what it says of `k` moves toward `v`.
                        let fade = ((1.0 + (alpha[at][h] + bias[h]).exp()).ln() * a[h]).exp();
                        s.iter_mut().for_each(|s| *s *= fade);
                        let said: Vec<f64> = (0..D).map(|j| (0..D).map(|i| s[i * D + j] * k[i]).sum()).collect();
                        for i in 0..D {
                            for j in 0..D {
                                s[i * D + j] += k[i] * sigmoid(beta[at][h]) * (v[j] - said[j]);
                            }
                        }
                        let read: Vec<f64> = (0..D).map(|j| (0..D).map(|i| s[i * D + j] * q[i]).sum::<f64>() / (D as f64).sqrt()).collect();
                        out.extend(m.normed(&b("ssm_norm.weight"), &read).iter().zip(&z[at][h * D..]).map(|(o, z)| o * silu(*z)));
                    }
                    out
                };
                all("ssm_out.weight", &(0..xs.len()).map(one).collect::<Vec<_>>())
            }
        };
        for (i, (x, a)) in xs.iter_mut().zip(added).enumerate() {
            if layer.beside {
                let f = m.routed(l, &normed[i]);
                x.iter_mut().zip(a).zip(f).for_each(|((x, a), f)| *x += a + f);
            } else if layer.after {
                let a = m.normed(&b(layer.attn_norm), &a);
                x.iter_mut().zip(a).for_each(|(x, a)| *x += a);
                let f = m.normed(&b(layer.ffn_norm), &m.routed(l, x));
                x.iter_mut().zip(f).for_each(|(x, a)| *x += a);
            } else {
                x.iter_mut().zip(a).for_each(|(x, a)| *x += a);
                let a = m.routed(l, &m.normed(&b(layer.ffn_norm), x));
                x.iter_mut().zip(a).for_each(|(x, a)| *x += a);
            }
        }
    }
    let last = m.t.x.out_norm.unwrap();
    let head = if m.of.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
    let scale = f64::from(m.t.x.scales.logits);
    xs.iter().map(|x| m.times(head, &m.normed(last, x)).into_iter().map(|v| v / scale).collect()).collect()
}

/// `t`'s logits at every position of `ids`, by hand.
fn by_hand(t: &Toy, ids: &[u32]) -> Vec<Vec<f64>> {
    worked_out(&ByHand::new(t), ids)
}

fn worked_out(m: &ByHand, ids: &[u32]) -> Vec<Vec<f64>> {
    match m.t.arch {
        "gemma2" | "gemma3" => m.logits(ids),
        "gemma4" => borrowing_by_hand(m, ids),
        _ => mixers_by_hand(m, ids),
    }
}

/// How far `got` is from `want`, as a share of `want`'s largest.
fn off(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0f64, f64::max) / peak
}

/// A `DeltaNet` prompt on the host, by its fused step and by the tensor form
/// (long enough for its chunks), then tokens from each state: both are what
/// the numbers say.
#[test]
fn a_host_prompt_and_a_tensor_prompt_are_what_the_numbers_say() {
    let _path = crate::flex::gdn::TOGGLE_LOCK.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            crate::flex::gdn::force_disable(false);
        }
    }
    let _back = Back;
    let t = Toy::delta();
    let ids: Vec<u32> = (0..152u32).map(|i| (i * 7 + i / 9 + 3) % 90).collect();
    let want = by_hand(&t, &ids);
    let g = t.graph(&host());
    for tensor in [false, true] {
        crate::flex::gdn::force_disable(tensor);
        let mut c = g.new_cache();
        for (at, piece) in std::iter::once((0, &ids[..149])).chain(ids[149..].chunks(1).enumerate().map(|(i, p)| (149 + i, p))) {
            let y = values(g.forward(piece, at, &mut c, &host()));
            let last = at + piece.len() - 1;
            let by = off(&y[y.len() - super::toys::VOCAB..], &want[last]);
            assert!(by < 2e-4, "tensor {tensor}, position {last}: apart by {by}");
        }
    }
}

/// Set in the process [`gpu_half_precision_is_what_the_numbers_say`] starts.
const HALF: &str = "MUMMU_TEST_HALF";

/// The card in f16. A device keeps its first float width as long as the
/// process lives, so this runs in one of its own. Where the router's scores
/// nearly tie, f16 may pick another expert: nine positions in ten must hold.
#[test]
#[ignore = "needs a GPU with f16"]
fn gpu_half_precision_is_what_the_numbers_say() {
    if std::env::var_os(HALF).is_none() {
        let name = "onboard::loader_tests::gpu_half_precision_is_what_the_numbers_say";
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args([name, "--exact", "--ignored", "--nocapture"]).env(HALF, "1").output().unwrap();
        let said = String::from_utf8_lossy(&ran.stdout);
        assert!(ran.status.success() && said.contains("1 passed"), "{said}{}", String::from_utf8_lossy(&ran.stderr));
        return;
    }
    let d = crate::backend::gpu_device_f16().expect("a card that computes in f16");
    for t in [Toy::tied(), Toy::conv(), Toy::delta(), Toy::windowed(), Toy::pairs(), Toy::converted()] {
        let ids: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 90).collect();
        let want = by_hand(&t, &ids);
        let g = onboard_gguf(&t.file(false), &d, Options::default()).unwrap().graph;
        let mut c = g.new_cache();
        let mut apart: Vec<f64> = Vec::new();
        for (at, n) in [(0, 4)].into_iter().chain((4..23).map(|at| (at, 1))) {
            let y = values(g.forward(&ids[at..at + n], at, &mut c, &d));
            assert!(y.iter().all(|v| v.is_finite()), "{}", t.arch);
            apart.push(off(&y[y.len() - super::toys::VOCAB..], &want[at + n - 1]));
        }
        apart.sort_by(f64::total_cmp);
        eprintln!("{} in f16: middle {:.1e}, 9 of 10 {:.1e}, worst {:.1e}", t.arch, apart[10], apart[18], apart[19]);
        assert!(apart[18] < 3e-2, "{}: {apart:?}", t.arch);
    }
}

/// A tied head, a short convolution, a `DeltaNet`, windows, two rotations,
/// second norms, scaled rows and capped logits: a text read whole, in pieces and token by token, on the growing
/// cache and by the fixed-shape step, against loops over the file's numbers.
#[test]
fn a_model_is_what_its_numbers_say() {
    let _path = steady();
    what_its_numbers_say(&host(), 2e-4);
}

/// The same on the accelerators: CUDA's own kernels, and the portable path.
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_a_model_is_what_its_numbers_say() {
    let _path = steady();
    what_its_numbers_say(&crate::backend::wgpu_device(), 5e-4);
    // CUDA's plain products run in f32 or in TF32, whichever autotune timed
    // faster in this process: TF32 is off by up to 2^-10 of a product, and
    // every layer adds its own (the toys have four to six).
    #[cfg(feature = "cuda")]
    what_its_numbers_say(&crate::backend::cuda_device(), 4.0 * 2f64.powi(-10));
}

fn what_its_numbers_say(d: &burn::tensor::Device, within: f64) {
    for t in [Toy::tied(), Toy::conv(), Toy::delta(), Toy::windowed(), Toy::capped(), Toy::borrowing()].into_iter().chain(Toy::shared_choices()) {
        let ids: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 90).collect();
        let want = by_hand(&t, &ids);
        let same = |what: &str, at: usize, got: &[f32]| {
            let by = off(got, &want[at]);
            assert!(by < within, "{} ({}), {what}, position {at}: apart by {by}", t.arch, t.name);
        };
        let g = onboard_gguf(&t.file(false), d, Options::default()).unwrap().graph;
        for cuts in [vec![23], vec![4, 1, 1, 1, 1, 1, 9, 5], vec![1; 23], vec![17, 2, 2, 2]] {
            let (mut c, mut past) = (g.new_cache(), 0);
            for n in &cuts {
                let y = values(g.forward(&ids[past..past + n], past, &mut c, d));
                past += n;
                same(&format!("cut {cuts:?}"), past - 1, &y[y.len() - super::toys::VOCAB..]);
            }
        }
        // Two sequences at different places in one fixed-shape step.
        let mut st = g.new_static(2, 64, d);
        for (slot, n) in [(0, 3), (1, 12)] {
            let mut c = g.new_cache();
            g.forward(&ids[..n], 0, &mut c, d);
            g.seed_static_states(&mut st, slot, &c.states);
        }
        for i in 0..8 {
            let at = [3 + i, 12 + i];
            let int = |v: [usize; 2]| Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(v.map(|v| i32::try_from(v).unwrap()).to_vec(), [2]), (d, crate::backend::int_dtype(d)));
            let y = values(g.step_static(&int(at.map(|a| ids[a] as usize)).reshape([2, 1]), &int(at), &[], &mut st, 32));
            for (row, at) in y.chunks(super::toys::VOCAB).zip(at) {
                same("static", at, row);
            }
        }
    }
}

/// Prompts whole and in pieces, single tokens and the fixed-shape step of one
/// and of two sequences of `g`, against `want`, on `d`.
fn holds(what: &str, g: &Graph, ids: &[u32], want: &[Vec<f64>], d: &Device, within: f64) {
    let v = super::toys::VOCAB;
    let same = |how: &str, at: usize, got: &[f32]| {
        let by = off(got, &want[at]);
        assert!(by < within, "{what}, {how}, position {at}: apart by {by}");
    };
    for cuts in [vec![ids.len()], vec![4, 1, 1, 9], vec![1; 7]] {
        let (mut c, mut past) = (g.new_cache(), 0);
        for n in &cuts {
            let y = values(g.forward(&ids[past..past + n], past, &mut c, d));
            past += n;
            same(&format!("cut {cuts:?}"), past - 1, &y[y.len() - v..]);
        }
    }
    let int = |v: Vec<usize>| {
        let n = v.len();
        Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(v.into_iter().map(|v| i32::try_from(v).unwrap()).collect::<Vec<_>>(), [n]), (d, crate::backend::int_dtype(d)))
    };
    for slots in [vec![5], vec![3, 9]] {
        let mut st = g.new_static(slots.len(), 32, d);
        for (slot, &n) in slots.iter().enumerate() {
            let mut c = g.new_cache();
            g.forward(&ids[..n], 0, &mut c, d);
            g.seed_static_states(&mut st, slot, &c.states);
        }
        for i in 0..10 {
            let at: Vec<usize> = slots.iter().map(|n| n + i).collect();
            let y = values(g.step_static(&int(at.iter().map(|&a| ids[a] as usize).collect()).reshape([slots.len(), 1]), &int(at.clone()), &[], &mut st, 32));
            for (row, at) in y.chunks(v).zip(at) {
                same(&format!("a step of {}", slots.len()), at, row);
            }
        }
    }
}

/// Sets every native weight it visits to run as floats, and counts them.
struct Exact<'a>(&'a mut usize);

impl burn::module::ModuleVisitor for Exact<'_> {
    fn visit_float<const D: usize>(&mut self, p: &burn::module::Param<Tensor<D>>) {
        if let Some(s) = crate::nn::kquant::site(&p.id) {
            s.set_mode(crate::nn::kquant::F32);
            *self.0 += 1;
        }
    }
}

/// Layers that share a router, experts with another gate than `SiLU`: over
/// native blocks on the host, whose integer kernels round what goes into
/// them, and out of a pack at every level.
#[test]
fn shared_choices_are_what_the_numbers_say_in_blocks_and_packs() {
    let _path = steady();
    let ids: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 90).collect();
    for t in Toy::shared_choices() {
        let path = t.file(true);
        let g = load(&path);
        let want = worked_out(&ByHand::of_file(&t, &path), &ids);
        holds(&format!("{} in blocks", t.name), &g, &ids, &want, &host(), 0.25);
        // Read back to floats nothing is rounded.
        let pool = super::moe::pool(&g).unwrap();
        for (l, e) in (0..pool.num_layers()).flat_map(|l| (0..pool.routed_len(l)).map(move |e| (l, e))) {
            pool.home(l, e).kquant_sites().expect("blocks").iter().for_each(|s| s.set_mode(crate::nn::kquant::F32));
        }
        let mut by_floats = 0;
        for n in &g.nodes {
            super::rehome::visit(&n.block, &mut Exact(&mut by_floats));
        }
        assert!(by_floats > 0);
        holds(&format!("{} in blocks, as floats", t.name), &g, &ids, &want, &host(), 5e-4);
        // A pack takes the table of rows a layer for a matrix: no such model
        // runs from one, whatever its experts are.
        if t.x.layer_rows.is_some() {
            continue;
        }
        let path = t.file(false);
        let trunk = crate::disk::trunk_layers(&GgufFile::open(&path).unwrap()).unwrap();
        let dir = path.parent().unwrap().join("pack");
        crate::pack::import_gguf(&path, &dir, &crate::pack::Precision::ALL, &|t| crate::disk::import_action(t, trunk), |_, _, _| {}).expect("import");
        let want = by_hand(&t, &ids);
        for (level, within) in [(crate::pack::Precision::F32, 2e-4), (crate::pack::Precision::Q8, 0.25)] {
            let g = crate::disk::Stored::read_pack(&dir, &host(), &|_| level).unwrap_or_else(|e| panic!("{}: {e}", t.name));
            holds(&format!("{} packed at {level:?}", t.name), &g.graph, &ids, &want, &host(), within);
        }
    }
}

/// The same with experts on the card: none there, some, all; routed there or
/// by the host; the launches of a step framed or apart; recorded or not.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_shared_choices_are_what_the_numbers_say_on_every_path() {
    let _path = steady();
    let d = crate::backend::cuda_device();
    let ids: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 90).collect();
    for t in [Toy::pairs(), Toy::gelu_routed(), Toy::converted()] {
        let path = t.clone().endless().file(true);
        let want = worked_out(&ByHand::of_file(&t, &path), &ids);
        let mut stored = crate::disk::Stored::open_gguf(&path, &d).unwrap();
        let g = &mut stored.graph;
        g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
        let pool = super::moe::pool(g).unwrap();
        for on in [&[][..], &[1, 2], &[0, 1, 2, 3]] {
            for l in 0..pool.num_layers() {
                pool.set_resident(l, on, &d).unwrap();
            }
            // Where the host has a part there is one way.
            let ways: &[(bool, bool)] = if on.len() == 4 { &[(false, false), (true, false), (true, true)] } else { &[(false, false)] };
            for &(routed, framed) in ways {
                pool.set_device_routed(routed);
                pool.set_framed(framed);
                // The host's share is rounded, the card's is not.
                let within = if on.len() == 4 { 5e-2 } else { 0.25 };
                holds(&format!("{} with {on:?} there, routed there {routed}, framed {framed}", t.name), g, &ids, &want, &d, within);
            }
        }
    }
}

/// A layer without a router is taken only as the header says, and only when
/// the layer it says chooses.
#[test]
fn a_layer_without_a_router_needs_one_to_follow() {
    let block = |t: &Toy, n: u32| t.header().kv_u32(&format!("{}.expert_route_block", t.arch), n);
    let drop_routers = |t: &Toy, of: &dyn Fn(usize) -> bool| {
        let mut all = stored(t);
        all.retain(|(n, ..)| !(0..8).any(|l| of(l) && *n == format!("blk.{l}.ffn_gate_inp.weight")));
        all
    };
    // Without the key, or with nothing in it.
    let mut own = Toy::tied();
    own.x.layers = vec![own.x.layers[0]; 4];
    let followers = |l: usize| l % 2 != 0;
    for header in [own.header(), block(&own, 1), block(&own, 0)] {
        refused(header, drop_routers(&own, &followers));
    }
    // As it should be.
    load(&write(block(&own, 2), drop_routers(&own, &followers), false));
    // The wrong number: a layer it says chooses has no router, or one it says
    // follows has.
    for n in [3, 4] {
        let e = refused(block(&own, n), drop_routers(&own, &followers));
        assert!(e.contains("has a router of its own"), "{n}: {e}");
    }
    refused(block(&own, 2), drop_routers(&own, &|l| l > 0));
    refused(block(&own, 4), drop_routers(&own, &|_| true));
    // The router it follows still has to choose, and among enough.
    let t = Toy::converted();
    let e = refused(t.header(), rewritten(&t, "blk.0.ffn_gate_inp.weight", |v, _| v.fill(0.0)));
    not_split(&e);
    load(&write(picking(t.clone(), 4, 3).header(), stored(&picking(t, 4, 3)), false));
    // A draft layer runs without the trunk.
    let mut t = Toy::delta_routed_draft();
    t.x.layers.push(t.x.layers[0]);
    let e = refused(block(&t, 4), drop_routers(&t, &|l| l > 0));
    assert!(e.contains("draft layer"), "{e}");
    // Another count or another pick than the one it follows, which no header
    // can say of one layer.
    let t = Toy::pairs();
    let path = t.file(false);
    let f = GgufFile::open(&path).unwrap();
    for change in [|e: &mut usize, _: &mut usize| *e = 8, |_: &mut usize, k: &mut usize| *k = 1] {
        let mut x = Features::of(&f).unwrap();
        let FeedForward::Routed { experts, top_k, .. } = &mut x.layers[1].ffn else { panic!("routed") };
        change(experts, top_k);
        let e = super::mixture::check(&x, &f).unwrap_err();
        assert!(e.contains("by the choice of blk.0"), "{e}");
    }
    let mut x = Features::of(&f).unwrap();
    x.layers[0].ffn = x.layers[3].ffn;
    assert!(super::mixture::check(&x, &f).unwrap_err().contains("has none either"));
}

/// The gate of the experts is what the header says, whatever the family has,
/// and the family's when it says nothing. What nobody knows is refused, not
/// taken for something else.
#[test]
fn the_experts_gate_is_the_headers_or_the_familys() {
    use crate::nn::Activation::{Gelu, GeluTanh, Silu};
    let _path = steady();
    let act_of = |header: crate::gguf::tests::TestGguf, t: &Toy| {
        let x = Features::of(&GgufFile::open(&write(header, stored(t), false)).unwrap()).unwrap();
        x.layers.iter().map(|l| if let FeedForward::Routed { act, .. } = l.ffn { act } else { panic!("routed") }).collect::<Vec<_>>()
    };
    // Its header is silent, its family has GELU.
    let quiet = Toy::converted();
    let key = "gemma3.feed_forward.activation";
    assert_eq!(act_of(quiet.header(), &quiet), [GeluTanh; 4]);
    for (says, act) in [("gelu_pytorch_tanh", GeluTanh), ("silu", Silu), ("gelu", Gelu)] {
        assert_eq!(act_of(quiet.header().kv_str(key, says), &quiet), [act; 4], "{says}");
    }
    // The family has SiLU.
    let t = Toy::pairs();
    assert_eq!(act_of(t.header(), &t), [Silu; 4]);
    assert_eq!(act_of(t.header().kv_str("qwen3.feed_forward.activation", "gelu_pytorch_tanh"), &t), [GeluTanh; 4]);
    // Said or silent, the same answers.
    let said = write(quiet.header().kv_str(key, "gelu_pytorch_tanh"), stored(&quiet), false);
    assert_eq!(logits(&load(&said)), logits(&load(&quiet.file(false))));
    for (t, key) in [(quiet, key), (t, "qwen3.feed_forward.activation")] {
        for unknown in ["relu", "", "GELU", "gelu_pytorch"] {
            let e = refused(t.header().kv_str(key, unknown), stored(&t));
            assert!(e.contains(&format!("{unknown:?}")), "{unknown}: {e}");
        }
        assert!(refused(t.header().kv_u32(key, 3), stored(&t)).contains("names no activation"));
    }
}

/// What the kernels may add to a converted model's numbers, in nats: at one
/// position, and on average.
const ADDED: (f64, f64) = (0.1, 5e-3);

/// How far a converted file may be from its converter's numbers, which are
/// the original's in f32: at one position and on average, by the type of its
/// experts' `down`, the one matrix that is rounded again (`gate` and `up` are
/// the original's bits). A type nobody has measured gets the limit of the
/// measured type with its number of bits; coarser than 4 bits there is no
/// measurement to borrow, so the run stops and says so instead of passing
/// under a limit made for finer weights.
fn type_limits(dtype: crate::gguf::GgmlType) -> (f64, f64) {
    use crate::gguf::GgmlType;
    // LFM2.5 350M, 128 tokens, 2026-12-28: f16 0.068 and 0.0035, Q8_0 0.81
    // and 0.053, Q5_0 8.0 and 0.52, Q4_0 18.8 and 1.07.
    match dtype {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => (0.1, 5e-3),
        GgmlType::Q80 | GgmlType::Q81 | GgmlType::Q8K => (1.0, 0.07),
        GgmlType::Q50 | GgmlType::Q51 | GgmlType::Q5K | GgmlType::Q6K => (10.0, 0.65),
        GgmlType::Q40 | GgmlType::Q41 | GgmlType::Q4K | GgmlType::Iq4Xs | GgmlType::Iq4Nl => (25.0, 1.4),
        coarse => panic!("no measured accuracy limit for {coarse:?} down matrices; measure one before publishing a file that mixes it in"),
    }
}

/// The limit for a file whose layers mix types: each `down` matrix (the
/// experts' and the shared expert's, both rounded again) counts for its share
/// of the elements, so a file that is half 4-bit and half 16-bit is held
/// halfway between the two measured limits, and a file of one type is held
/// to that type's limit exactly. Which layer happens to come first decides
/// nothing.
fn mixed_limits(downs: impl Iterator<Item = (crate::gguf::GgmlType, u64)>) -> (f64, f64) {
    let (mut most, mut mean, mut elements) = (0f64, 0f64, 0u64);
    for (dtype, n) in downs {
        let (m, a) = type_limits(dtype);
        most += m * n as f64;
        mean += a * n as f64;
        elements += n;
    }
    assert!(elements > 0, "experts");
    (most / elements as f64, mean / elements as f64)
}

fn stored_limits(path: &std::path::Path) -> (f64, f64) {
    let f = crate::gguf::GgufFile::open(path).unwrap();
    mixed_limits(
        f.tensors
            .iter()
            .filter(|t| t.name.ends_with("ffn_down_exps.weight") || t.name.ends_with("ffn_down_shexp.weight"))
            .map(|t| (t.dtype, t.element_count())),
    )
}

/// A mixed file is held between the measured limits of its types, in
/// proportion to how much of its `down` weight each type carries — not to
/// the limit of whichever layer comes first, which is what the test used to
/// take.
#[test]
fn a_mixed_files_limit_is_between_its_types() {
    use crate::gguf::GgmlType::{F16, Q40, Q50, Q80};
    // One type throughout: that type's limit, however many layers.
    assert_eq!(mixed_limits([(Q80, 10), (Q80, 30)].into_iter()), type_limits(Q80));
    // Half and half by elements: halfway, in either order.
    let half = mixed_limits([(F16, 100), (Q40, 100)].into_iter());
    assert_eq!(half, mixed_limits([(Q40, 100), (F16, 100)].into_iter()));
    assert!((half.0 - 12.55).abs() < 1e-12 && (half.1 - 0.7025).abs() < 1e-12, "{half:?}");
    // A coarse layer among fine ones moves the limit by its share, not all
    // the way: one 4-bit layer in sixteen is far from the 4-bit limit, and
    // far above the 16-bit one it used to pass under when it came second.
    let mostly_fine = mixed_limits(std::iter::once((Q40, 1)).chain(std::iter::repeat_n((F16, 1), 15)));
    assert!(mostly_fine.0 > type_limits(F16).0 && mostly_fine.0 < type_limits(Q50).0, "{mostly_fine:?}");
    assert!(mostly_fine.1 > type_limits(F16).1 && mostly_fine.1 < type_limits(Q50).1, "{mostly_fine:?}");
}

/// A type coarser than any measured one has no limit to borrow: the
/// publishing run stops and names it, rather than passing under the 4-bit
/// limit the old catch-all gave everything.
#[test]
#[should_panic(expected = "no measured accuracy limit for Q3_K")]
fn an_unmeasured_coarse_type_stops_the_run() {
    type_limits(crate::gguf::GgmlType::Q3K);
}

/// A converted model against the converter's own numbers: `MUMMU_SPLIT_GGUF`,
/// and beside it `<name>.reference.json` with `ids` and, a position, the
/// likeliest next tokens with their log-probabilities. On the processor, on
/// the card, and with every other part and half of the experts there; as one
/// prompt and token by token; as the file is run, and with its blocks read as
/// floats, which rounds nothing. Two things are held apart: how far the file's
/// numbers are from the converter's, which its types decide
/// ([`stored_limits`]), and how far any run is from the same numbers in
/// floats, which is what the kernels add.
#[test]
#[ignore = "needs a converted model and its reference"]
fn a_converted_model_is_what_its_converter_says() {
    use super::rehome;
    let Some(path) = std::env::var_os("MUMMU_SPLIT_GGUF").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set MUMMU_SPLIT_GGUF to a converted model file");
        return;
    };
    assert!(path.is_file(), "MUMMU_SPLIT_GGUF is not a file: {}", path.display());
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(path.with_extension("reference.json")).unwrap()).unwrap();
    let ids: Vec<u32> = json["ids"].as_array().unwrap().iter().map(|v| u32::try_from(v.as_u64().unwrap()).unwrap()).collect();
    let top: Vec<Vec<(usize, f64)>> = json["top8_next"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_array().unwrap().iter().map(|e| (usize::try_from(e[0].as_u64().unwrap()).unwrap(), e[1].as_f64().unwrap())).collect())
        .collect();
    assert_eq!(ids.len(), top.len());
    let limits = stored_limits(&path);
    // Of the first run, which rounds nothing, every value the others are
    // compared by.
    let mut plain: Vec<f64> = Vec::new();
    let (mut added, mut added_mean) = (0f64, 0f64);
    let mut told = |what: &str, exact: bool, rows: &[Vec<f32>]| {
        let (mut most, mut at, mut sum, mut n, mut first) = (0f64, 0, 0f64, 0usize, 0usize);
        let mut here = Vec::with_capacity(8 * rows.len());
        for (p, (row, want)) in rows.iter().zip(&top).enumerate() {
            assert!(row.iter().all(|v| v.is_finite()), "{what}: position {p}");
            let peak = row.iter().copied().fold(f32::MIN, f32::max);
            let all = row.iter().map(|v| f64::from(v - peak).exp()).sum::<f64>().ln();
            first += usize::from(row[want[0].0].to_bits() == peak.to_bits());
            for &(id, lp) in want {
                here.push(f64::from(row[id] - peak) - all);
                let by = (here[n] - lp).abs();
                if by > most {
                    (most, at) = (by, p);
                }
                sum += by;
                n += 1;
            }
        }
        let mean = sum / n as f64;
        println!("{what}, {}: most {most:.2e} (position {at}), mean {mean:.2e}, first choices {first} of {}", if exact { "as floats" } else { "as stored" }, rows.len());
        if plain.is_empty() {
            assert!(most < limits.0 && mean < limits.1, "the file is {most} from its converter's numbers, mean {mean}; its types allow {limits:?}");
            plain = here;
            return;
        }
        let by: Vec<f64> = here.iter().zip(&plain).map(|(a, b)| (a - b).abs()).collect();
        let (most, mean) = (by.iter().copied().fold(0.0, f64::max), by.iter().sum::<f64>() / by.len() as f64);
        println!("    from the first run: most {most:.2e}, mean {mean:.2e}");
        (added, added_mean) = (added.max(most), added_mean.max(mean));
    };
    let mut devices = vec!["processor"];
    if crate::backend::inventory().has_gpu() {
        devices.extend(["card", "both"]);
    }
    for on in devices {
        #[cfg(feature = "cuda")]
        let card = crate::backend::cuda_device;
        #[cfg(not(feature = "cuda"))]
        let card = crate::backend::gpu_device;
        let d = if on == "processor" { host() } else { card() };
        for exact in [true, false] {
            let made = || onboard_gguf(&path, &host(), Options::default()).unwrap().graph;
            let mut g = if exact { crate::import::with_float_load(made) } else { made() };
            let pool = super::moe::pool(&g).unwrap();
            let (parts, mut copies) = (rehome::parts(&g), rehome::Copies::default());
            let mut away = Vec::new();
            if on != "processor" {
                for (i, p) in parts.iter().enumerate() {
                    if on == "card" || i % 2 == 0 {
                        away.push(rehome::send(&mut g, p, &d, &mut copies).expect("it fits"));
                    } else {
                        rehome::run_on(&mut g, p, &host());
                    }
                }
                for l in 0..pool.num_layers() {
                    let n = u16::try_from(pool.routed_len(l)).unwrap();
                    let there: Vec<u16> = (0..n).filter(|e| on == "card" || (usize::from(*e) + l) % 2 == 0).collect();
                    pool.set_resident(l, &there, &d).expect("they fit");
                }
            }
            // All rows of one prompt, then a token at a time.
            let _all = crate::models::AllRows::enter();
            let whole = values(g.forward(&ids, 0, &mut g.new_cache(), &d));
            let vocab = whole.len() / ids.len();
            told(&format!("{on}, one prompt"), exact, &whole.chunks(vocab).map(<[f32]>::to_vec).collect::<Vec<_>>());
            let mut c = g.new_cache();
            let one: Vec<Vec<f32>> = ids.iter().enumerate().map(|(p, id)| values(g.forward(&[*id], p, &mut c, &d))).collect();
            told(&format!("{on}, token by token"), exact, &one);
        }
    }
    // The same model as a `.mummu` pack beside it (`MUMMU_SPLIT_PACK`), where
    // each expert keeps its own width.
    if let Some(dir) = std::env::var_os("MUMMU_SPLIT_PACK") {
        let s = crate::disk::Stored::read_pack(std::path::Path::new(&dir), &host(), &|_| crate::pack::Precision::F32).expect("the pack opens");
        let g = &s.graph;
        let _all = crate::models::AllRows::enter();
        let whole = values(g.forward(&ids, 0, &mut g.new_cache(), &host()));
        let vocab = whole.len() / ids.len();
        told("pack, processor, one prompt", true, &whole.chunks(vocab).map(<[f32]>::to_vec).collect::<Vec<_>>());
    }
    println!("the kernels add at most {added:.2e}, mean {added_mean:.2e}");
    // (Token by token LFM2.5 was 0.12 off while a row with one value 13,854
    // times its block's median was rounded as others.)
    assert!(added < ADDED.0 && added_mean < ADDED.1, "the kernels add {added}, mean {added_mean}");
}

/// The header's own stop token, and every control token that says it ends a
/// turn; not the same letters as a plain token.
#[test]
fn control_tokens_that_end_a_turn_stop_an_answer() {
    let t = Toy::plain();
    let header = t
        .header()
        .kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<end_of_turn>", "<start_of_turn>", "<|im_end|>"])
        .kv_i32_array("tokenizer.ggml.token_type", &[3, 3, 3, 1]);
    let g = load(&write(header, stored(&t), false));
    assert_eq!(g.eos, [0, 1]);
    // One a user defined is no text either, nor a plain one that no merge
    // makes, in a file that lists them.
    let header = t
        .header()
        .kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<turn|>", "<|tool_response>", "<eos>", "<|im_end|>"])
        .kv_i32_array("tokenizer.ggml.token_type", &[3, 3, 4, 1, 1])
        .kv_str_array("tokenizer.ggml.merges", &["<|im _end|>"]);
    let g = load(&write(header, stored(&t), false));
    assert_eq!(g.eos, [0, 1, 2, 3]);
}

/// A model whose layers have one feed-forward part for every token is refused
/// at every way into the loader, whatever its layers look like, and the
/// message names it.
#[test]
fn a_dense_model_is_refused_at_every_way_in() {
    let halves = Toy::halves();
    let all = Toy::all().into_iter().chain([Toy::sentence(), Toy::shared()]).chain(halves);
    for t in all.flat_map(|t| [t.clone().dense(), t.plain_dense()]) {
        let e = refused(t.header().kv_str("general.name", "Some Model"), stored(&t));
        not_split(&e);
        assert!(e.contains("'Some Model'") && e.contains("toy.gguf"), "{}: {e}", t.name);
        let path = t.file(false);
        not_split(&super::open(&path, &host()).err().expect("refused"));
        not_split(&crate::disk::Stored::open_gguf(&path, &host()).err().expect("refused"));
        not_split(&Features::of(&GgufFile::open(&path).unwrap()).err().expect("refused"));
        // Only a header that says its rows are given is a tower's.
        assert!(Features::of_tower(&GgufFile::open(&path).unwrap()).is_err(), "{}", t.name);
    }
    let t = Toy::plain().dense();
    let hf = |n: &str| {
        let mut n = n.replace("blk.", "model.layers.").replace("token_embd", "model.embed_tokens").replace("output_norm", "model.norm");
        for (ours, theirs) in [("attn_output", "self_attn.o_proj"), ("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"), ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")] {
            n = n.replace(ours, theirs);
        }
        if n == "output.weight" { "lm_head.weight".into() } else { n }
    };
    let config = r#"{"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
        "max_position_embeddings": 512, "eos_token_id": 0, "rope_theta": 10000.0, "rms_norm_eps": 1e-6}"#;
    let dir = directory(stored(&t), hf, config);
    not_split(&onboard_dir(&dir, &host()).err().expect("refused").to_string());
    not_split(&onboard_trunk(&dir, &host()).err().expect("refused").to_string());
    not_split(&crate::disk::Stored::open_dir(&dir, &host()).err().expect("refused"));
}

/// `t` with `experts` of which a router picks `top_k`, in every layer.
fn picking(mut t: Toy, experts: usize, top_k: usize) -> Toy {
    for l in t.x.layers.iter_mut().chain(&mut t.x.draft) {
        if let FeedForward::Routed { experts: e, top_k: k, .. } = &mut l.ffn {
            (*e, *k) = (experts, top_k);
        }
    }
    t
}

/// One layer without a router is enough, wherever it is: ahead of the routed
/// ones, among them, last, or the draft layer.
#[test]
fn one_layer_without_a_router_refuses_the_model() {
    let whole = FeedForward::Unrouted { width: 128 };
    for l in 0..4 {
        let mut t = Toy::routed();
        t.x.layers = vec![t.x.layers[0]; 4];
        t.x.layers[l].ffn = whole;
        let e = refused(t.header(), stored(&t));
        not_split(&e);
        assert!(e.contains(&format!("blk.{l}'s")), "{e}");
    }
    let mut t = Toy::delta_draft();
    t.x.draft.as_mut().unwrap().ffn = whole;
    not_split(&refused(t.header(), stored(&t)));
}

/// No limit on how many experts a router runs: half, more, all of them, or
/// an always-on expert wider than what it picks all load (tuning turns
/// experts off for the hardware; untuned, every expert runs).
#[test]
fn a_router_may_run_any_number_of_its_experts() {
    for (experts, top_k) in [(4, 4), (4, 3), (5, 3), (5, 2)] {
        load(&picking(Toy::routed(), experts, top_k).file(false));
    }
    let shared = |t: &Toy, wide: usize| {
        let mut t = t.clone();
        for l in t.x.layers.iter_mut().chain(&mut t.x.draft) {
            if let FeedForward::Routed { shared: Some(s), .. } = &mut l.ffn {
                s.width = wide;
            }
        }
        t
    };
    for t in [Toy::delta_routed_draft(), Toy::mixture()] {
        load(&shared(&t, 96).file(false));
    }
}

/// `t`'s tensors, those whose name ends in `name` rewritten by `f` (given
/// how many values a row has).
fn rewritten(t: &Toy, name: &str, f: impl Fn(&mut [f32], usize)) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let mut all = stored(t);
    let mut found = false;
    for (_, d, v) in all.iter_mut().filter(|(n, ..)| n.ends_with(name)) {
        f(v, usize::try_from(d[0]).unwrap());
        found = true;
    }
    assert!(found, "{name}");
    all
}

/// A router that gives every token the same experts is refused when its
/// weights say so: all zero, a row for every expert alike, or a bias no score
/// makes up for. In a file, a pack and a checkpoint directory.
#[test]
fn a_router_that_cannot_choose_is_refused() {
    let alike = |v: &mut [f32], n: usize| {
        let first = v[..n].to_vec();
        v.chunks_mut(n).for_each(|r| r.copy_from_slice(&first));
    };
    for t in Toy::all() {
        for f in [&(|v: &mut [f32], _| v.fill(0.0)) as &dyn Fn(&mut [f32], usize), &alike] {
            let e = refused(t.header().kv_str("general.name", "Some Model"), rewritten(&t, "ffn_gate_inp.weight", f));
            not_split(&e);
            assert!(e.contains("'Some Model'") && e.contains("scores every expert alike"), "{}: {e}", t.name);
        }
    }
    // One layer is enough.
    let t = Toy::routed();
    let one = || rewritten(&t, "blk.1.ffn_gate_inp.weight", alike);
    assert!(refused(t.header(), one()).contains("blk.1"));
    let path = write(t.header(), one(), false);
    not_split(&crate::disk::Stored::open_gguf(&path, &host()).err().expect("refused"));
    let hf = checkpoint_of(&t, one(), &config(&t, ""));
    not_split(&onboard_dir(&hf, &host()).err().expect("refused").to_string());
    let trunk = crate::disk::trunk_layers(&GgufFile::open(&path).unwrap()).unwrap();
    let dir = path.parent().unwrap().join("pack");
    crate::pack::import_gguf(&path, &dir, &crate::pack::Precision::ALL, &|t| crate::disk::import_action(t, trunk), |_, _, _| {}).expect("import");
    not_split(&crate::disk::Stored::open_pack(&dir, "a pack", &host()).err().expect("refused"));
    not_split(&crate::disk::Stored::read_pack(&dir, &host(), &|_| crate::pack::Precision::F32).err().expect("refused"));
    // A bias: the second best a whole score ahead of the third, or not.
    let t = Toy::biased();
    let with = |b: [f32; 4]| rewritten(&t, "exp_probs_b.bias", |v, _| v.copy_from_slice(&b));
    let e = refused(t.header(), with([0.5, 3.0, -0.5, 1.5]));
    not_split(&e);
    assert!(e.contains("picks the same 2 experts"), "{e}");
    load(&write(t.header(), with([0.5, 3.0, -0.5, 1.4]), false));
}

/// A router whose rows differ and still always picks the same few passes
/// the weights check (its bias is under a whole score, its rows are not
/// alike) and is caught by what runs: the tuning sample's hit counts.
#[test]
fn a_router_that_always_picks_the_same_few_is_caught_by_its_hits() {
    let t = Toy::biased();
    // Rows a whisper apart, bias just under what the weights check refuses:
    // the first two experts win every token.
    let rows = rewritten(&t, "ffn_gate_inp.weight", |v, n| v.iter_mut().enumerate().for_each(|(i, x)| *x = 1e-4 * ((i % n) as f32 + 1.0) * (i / n + 1) as f32));
    let bias = |all: Vec<(String, Vec<u64>, Vec<f32>)>| {
        let mut all = all;
        for (_, _, v) in all.iter_mut().filter(|(n, ..)| n.ends_with("exp_probs_b.bias")) {
            v.copy_from_slice(&[0.99, 0.98, 0.0, 0.0]);
        }
        all
    };
    let g = load(&write(t.header(), bias(rows), false));
    let ids: Vec<u32> = (0..64).map(|i| i % 97).collect();
    let _ = g.forward(&ids, 0, &mut g.new_cache(), &host());
    let mut pools: Vec<(std::sync::Arc<crate::nn::ExpertPool>, Vec<(usize, usize)>)> = Vec::new();
    for n in &g.nodes {
        let Some(r) = n.block.routed() else { continue };
        match pools.iter_mut().find(|(pool, _)| std::sync::Arc::ptr_eq(pool, &r.pool)) {
            Some((_, rows)) => rows.push((r.layer, r.way().top_k)),
            None => pools.push((std::sync::Arc::clone(&r.pool), vec![(r.layer, r.way().top_k)])),
        }
    }
    let layers: Vec<_> = pools
        .iter()
        .flat_map(|(pool, rows)| {
            let (hits, counted) = pool.take_uses();
            rows.iter().map(move |&(l, top_k)| (l, hits[l].clone(), counted[l], top_k))
        })
        .collect();
    assert!(!layers.is_empty());
    let e = super::mixture::check_hits("'toy'", &layers).unwrap_err();
    assert!(e.contains("picked the same 2 of 4 experts"), "{e}");
}

/// What a header says about experts makes none: the tensors decide, and a
/// header that disagrees with them is refused.
#[test]
fn a_header_cannot_make_a_dense_model_a_mixture() {
    for t in Toy::all() {
        for t in [t.clone().dense(), t.clone().plain_dense()] {
            let k = |s: &str| format!("{}.{s}", t.arch);
            let header = t.header().kv_u32(&k("expert_count"), 4).kv_u32(&k("expert_used_count"), 2).kv_u32(&k("expert_feed_forward_length"), 32);
            not_split(&refused(header, stored(&t)));
            // Nor does a name an image tower's layers would have.
            let tower = t.header().kv_str("general.type", "mmproj");
            not_split(&refused(tower, stored(&t)));
        }
    }
    let t = Toy::plain().dense();
    let dir = checkpoint(&t, &config(&t, ""));
    assert!(onboard_dir(&dir, &host()).is_err() && onboard_trunk(&dir, &host()).is_err());
    // Opening a directory only names its tensors: a model is built from
    // features, and there are none.
    if let Ok(f) = super::hf::open(&dir, true) {
        assert!(Features::of(&f).is_err());
    }
    // Four experts in the file, and other numbers in its header.
    let t = Toy::routed();
    for (experts, top_k) in [(8, 2), (8, 4), (4, 0), (4, 5), (1, 1), (0, 0)] {
        let told = picking(t.clone(), experts, top_k);
        refused(told.header(), stored(&t));
    }
}

/// The keys of `t`'s header, as its file holds them.
fn keys_of(t: &Toy) -> Vec<(String, crate::gguf::GgufValue)> {
    let f = GgufFile::open(&t.file(false)).unwrap();
    f.metadata.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// `n` values in `-0.5..0.5`, the same for a seed.
fn spread(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            #[allow(clippy::cast_precision_loss)]
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            u - 0.5
        })
        .collect()
}

/// One layer of experts without a gate, of five widths, through the pool
/// on `d`: with every expert on (whatever the router says) it is the part it
/// was split from, `gelu(up·x + b)` then `down` and its bias, worked out here
/// in f64 over the whole matrices; with the router's best two, only their
/// units fire. Each row's choice is worked out here too.
fn ungated_layer(d: &Device, within: f64) {
    use super::ir::{By, ExpertLayer, Routed, Router};
    use crate::nn::{Activation, ExpertPool, Gate, Score};
    let widths = [3usize, 8, 1, 4, 16];
    let (hidden, rows, e) = (16usize, 11usize, widths.len());
    let units: usize = widths.iter().sum();
    // As a file has them: a row of `hidden` a unit, a row of units an output.
    let (up, up_bias, down, down_bias) = (spread(units * hidden, 1), spread(units, 2), spread(hidden * units, 3), spread(hidden, 4));
    // The router `[hidden, e]`, as a linear holds it, with a bias.
    let (router, router_bias, x) = (spread(hidden * e, 5), spread(e, 6), spread(rows * hidden, 7));
    let f = |v: &[f32]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let (up64, down64, x64) = (f(&up), f(&down), f(&x));
    // On a card: built there, and (as a file's are) built at home and
    // copied there as the row's residents.
    let copies = if crate::backend::is_flex(d) { vec![false] } else { vec![false, true] };
    for (top_k, copied) in copies.into_iter().flat_map(|c| [(e, c), (2, c)]) {
        let home = if copied { host() } else { d.clone() };
        let pool = std::sync::Arc::new(ExpertPool::new(vec![{
            use crate::nn::packed::{FloatRows, Mat, PackedRow};
            let mat = |v: &[f32], out, inp| Mat::Floats(FloatRows::of(v, out, inp));
            PackedRow::new(None, mat(&up, units, hidden), Some(up_bias.clone()), mat(&down, hidden, units), &widths, 1, Activation::Gelu).unwrap().experts()
        }]));
        pool.set_bias(0, Some(crate::import::device_tensor(down_bias.clone(), [hidden], &home)));
        if copied {
            let all: Vec<u16> = (0..u16::try_from(e).unwrap()).collect();
            pool.set_resident(0, &all, d).expect("experts without a gate copied to the card");
            assert!(pool.bank(0).is_some());
        }
        let tensor = |v: &[f32], shape: [usize; 2]| crate::import::device_tensor(v.to_vec(), shape, d);
        let layer = ExpertLayer {
            pool: std::sync::Arc::clone(&pool),
            layer: 0,
            routed: Routed {
                n_experts: e,
                top_k,
                by: By::Router(Router {
                    linear: crate::nn::linear_from(tensor(&router, [hidden, e]), Some(crate::import::device_tensor(router_bias.clone(), [e], d))),
                    gate: Gate { score: Score::Softmax, renormalize: true, bias: None, weighted: false, off: Vec::new() }, scale: None, per_expert: None, eps: 0.0,
                }),
            },
        };
        let got = values(super::run::routed(&layer, tensor(&x, [rows, hidden]).reshape([1, rows, hidden]), None, false).reshape([rows, hidden]));
        let mut worst = 0f64;
        for (r, xr) in x64.chunks(hidden).enumerate() {
            let scores: Vec<f64> = (0..e).map(|j| f64::from(router_bias[j]) + xr.iter().enumerate().map(|(i, v)| v * f64::from(router[i * e + j])).sum::<f64>()).collect();
            let mut best: Vec<usize> = (0..e).collect();
            best.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            best.truncate(top_k);
            let on: Vec<bool> = widths.iter().enumerate().flat_map(|(j, &w)| std::iter::repeat_n(best.contains(&j), w)).collect();
            let fire: Vec<f64> = (0..units)
                .map(|u| if on[u] { bend(Activation::Gelu, f64::from(up_bias[u]) + up64[u * hidden..][..hidden].iter().zip(xr).map(|(a, b)| a * b).sum::<f64>()) } else { 0.0 })
                .collect();
            let want: Vec<f64> = (0..hidden).map(|o| f64::from(down_bias[o]) + down64[o * units..][..units].iter().zip(&fire).map(|(a, b)| a * b).sum::<f64>()).collect();
            let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            worst = worst.max(got[r * hidden..][..hidden].iter().zip(&want).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0f64, f64::max) / peak);
        }
        println!("experts without a gate{}, {top_k} of {e} on: apart by {worst:.2e} at most (of the row's largest)", if copied { ", copied to the card" } else { "" });
        assert!(worst < within, "{top_k} of {e} experts: apart by {worst}");
    }
}

#[test]
fn experts_without_a_gate_add_up_to_the_part_they_were_split_from() {
    ungated_layer(&host(), 1e-5);
}

/// A model whose experts have no gate is found by what its file holds, read
/// back as written, and runs as the numbers say: every expert on, and two of
/// four, in prompts whole and in pieces and in the fixed-shape step.
fn ungated_models(d: &Device, within: f64) {
    let ids: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 90).collect();
    for top_k in [4, 2] {
        let t = Toy::ungated(top_k);
        let path = t.file(false);
        let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap_or_else(|e| panic!("{top_k} of 4: {e}"));
        assert_eq!(told(&x), told(&t.x), "{top_k} of 4");
        let want = by_hand(&t, &ids);
        holds(&format!("{top_k} of 4, from the file"), &onboard_gguf(&path, d, Options::default()).unwrap().graph, &ids, &want, d, within);
        holds(&format!("{top_k} of 4, built"), &t.graph(d), &ids, &want, d, within);
    }
}

#[test]
fn a_model_whose_experts_have_no_gate_is_what_its_numbers_say() {
    let _path = steady();
    ungated_models(&host(), 2e-4);
}

/// The same on the card: the experts at home on the host (a file's), and on
/// the card itself (built there).
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_experts_without_a_gate_are_what_their_numbers_say() {
    let _path = steady();
    #[cfg(feature = "cuda")]
    {
        let d = crate::backend::cuda_device();
        // TF32 products, as `gpu_a_model_is_what_its_numbers_say`.
        ungated_layer(&d, 4.0 * 2f64.powi(-10));
        ungated_models(&d, 4.0 * 2f64.powi(-10));
    }
}

/// PL-BERT's one layer of experts without a gate, run at every pass: with
/// every expert on, how the units are cut into experts changes nothing; a
/// router that picks some chooses at each pass, from that pass's input.
#[test]
fn a_shared_layer_of_experts_without_a_gate_chooses_at_every_pass() {
    let _path = steady();
    let d = host();
    let run = |t: &Toy| {
        let path = t.file(false);
        let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(told(&x), told(&t.x));
        let g = load(&path);
        let built = answers(&t.graph(&d), false);
        let got = answers(&g, false);
        near("from the file and built", &built, &got);
        (g, got)
    };
    let (g, four) = run(&Toy::shared_ungated(4, &[8, 16, 24, 16]));
    assert!(four.iter().any(|v| v.abs() > 1e-2));
    let pool = super::moe::pool(&g).expect("experts");
    assert_eq!(pool.num_layers(), 1, "one row for every pass");
    let experts = g.nodes.iter().filter(|n| matches!(n.block, super::ir::Block::Experts(_))).count();
    assert_eq!(experts, 3, "the experts at each of three passes");
    // The same units and weights cut in two, both on: the router (of other
    // rows) chooses nothing, so the numbers are the same.
    let (_, halves) = run(&Toy::shared_ungated(2, &[40, 24]));
    near("cut in two", &four, &halves);
    // Some experts off: other numbers, all finite.
    let (_, some) = run(&Toy::shared_ungated(2, &[8, 16, 24, 16]));
    assert!(some.iter().all(|v| v.is_finite()));
    assert!(some.iter().zip(&four).any(|(a, b)| (a - b).abs() > 1e-4), "two of four on is not all four");
}

/// What the header must say of experts without a gate, and what may not
/// stand beside them, is refused by name; no gate is made up for them.
#[test]
fn experts_without_a_gate_are_held_to_their_widths() {
    let t = Toy::ungated(2);
    let k = |s: &str| format!("{}.{s}", t.arch);
    // Widths that do not make up the units.
    let mut wrong = t.clone();
    wrong.x.expert_widths[1] = vec![24, 8, 4, 8];
    let e = refused(wrong.header(), stored(&t));
    assert!(e.contains("expert_feed_forward_lengths") && e.contains("blk.1"), "{e}");
    // No widths at all.
    let header = keys_of(&t).iter().filter(|(key, _)| *key != k("expert_feed_forward_lengths")).fold(crate::gguf::tests::TestGguf::new(), |h, (key, v)| h.kv_value(key, v));
    let e = refused(header, stored(&t));
    assert!(e.contains("expert_feed_forward_lengths"), "{e}");
    // A gate bank beside them makes them experts with a gate, whose other
    // tensors are not there.
    let mut more = stored(&t);
    more.push(("blk.0.ffn_gate_exps.weight".into(), vec![64, 16, 4], vec![0.1; 64 * 16 * 4]));
    assert!(onboard_gguf(&write(t.header(), more, false), &host(), Options::default()).is_err());
    // The graph has no gate anywhere: its experts are plain ones.
    let g = load(&t.file(false));
    let pool = super::moe::pool(&g).expect("a pool");
    for l in 0..2 {
        for e in 0..4 {
            assert!(pool.home(l, e).act().is_none() && pool.home(l, e).kquant_sites().is_none(), "blk.{l} expert {e}");
        }
        assert!(pool.bias(l).is_some(), "blk.{l}'s down bias");
        assert_eq!(pool.plain_always(l).len(), 1, "blk.{l}'s expert every token runs");
        assert!(!pool.has_always(l), "no gated one beside it");
    }
}

/// More than one shared expert a layer: the header's count divides the
/// part, the pool holds them all, and a count the units do not make up is
/// refused by name.
#[test]
fn several_shared_experts_are_read_by_the_headers_count() {
    let _path = steady();
    let t = Toy::shared_many(2);
    let path = t.file(false);
    let x = Features::of(&GgufFile::open(&path).unwrap()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(told(&x), told(&t.x), "the count is read back");
    let g = load(&path);
    let pool = super::moe::pool(&g).expect("a pool");
    for l in 0..2 {
        assert_eq!(pool.plain_always(l).len(), 3, "blk.{l}'s three shared experts");
    }
    near("from the file and built", &answers(&t.graph(&host()), false), &answers(&g, false));
    // A count of five over 24 units: refused, naming it.
    let header = keys_of(&t).iter().fold(crate::gguf::tests::TestGguf::new(), |h, (key, v)| {
        if key.ends_with("expert_shared_count") { h.kv_u32(key, 5) } else { h.kv_value(key, v) }
    });
    let e = refused(header, stored(&t));
    assert!(e.contains("expert_shared_count 5"), "{e}");
}

/// A Whisper GGUF holds both halves under the names a checkpoint's are read
/// as (`enc.blk.0.…`, `dec.token_embd.weight`, keys `whisper.encoder.…`);
/// with experts without a gate it loads as two graphs, each the half it was
/// written from. The dense one is refused.
#[test]
fn an_encoder_decoders_gguf_with_experts_loads_as_its_halves() {
    let _path = steady();
    let with_experts = |mut t: Toy| {
        for l in t.x.layers.iter_mut() {
            l.ffn = FeedForward::Routed {
                width: 32,
                experts: 4,
                top_k: 4,
                by: super::features::Chosen::Router(super::features::Route { score: crate::nn::Score::Softmax, renormalize: true, weighted: false, biased: false, scaled: false }),
                act: crate::nn::Activation::Gelu,
                shared: Some(super::features::SharedExpert { width: 8, count: 1, gated: false }),
                ungated: Some(super::features::Ungated { up_bias: true, down_bias: true, router_bias: false, shared_bias: true }), beside: None,
            };
        }
        t.x.expert_widths = vec![vec![4, 12, 8, 8], vec![16, 4, 8, 4]];
        t
    };
    let halves = Toy::halves().map(with_experts);
    let pair = |halves: &[Toy; 2]| {
        // One header: each half's keys under its own name, the rest shared.
        let mut header = crate::gguf::tests::TestGguf::new();
        for (t, half) in halves.iter().zip(["encoder", "decoder"]) {
            for (key, v) in keys_of(t) {
                match key.strip_prefix("whisper.") {
                    Some(own) => header = header.kv_value(&format!("whisper.{half}.{own}"), &v),
                    None if half == "encoder" => header = header.kv_value(&key, &v),
                    None => {}
                }
            }
        }
        let tensors = halves.iter().zip(["enc.", "dec."]).flat_map(|(t, p)| stored(t).into_iter().map(move |(n, d, v)| (format!("{p}{n}"), d, v))).collect::<Vec<_>>();
        write(header, tensors, false)
    };
    let path = pair(&halves);
    let (enc, dec) = super::onboard_pair_gguf(&path, &host()).unwrap();
    for (what, t, g) in [("encoder", &halves[0], &enc), ("decoder", &halves[1], &dec)] {
        let alone = t.file(false);
        near(what, &answers(&load(&alone), false), &answers(g, false));
    }
    // Whisper's own loader takes the GGUF out of its directory.
    let dir = path.into_dir();
    std::fs::write(dir.join("config.json"), r#"{"num_mel_bins": 8, "max_target_positions": 32, "decoder_start_token_id": 1, "eos_token_id": 0}"#).unwrap();
    let e = crate::models::whisper::Whisper::load(&dir, &host()).err().expect("no tokenizer").to_string();
    assert!(e.contains("tokenizer.json"), "{e}");
    let dense = pair(&Toy::halves().map(Toy::plain_dense));
    not_split(&super::onboard_pair_gguf(&dense, &host()).err().expect("refused"));
}

/// A tokenizer of the header's own, for what reads one out of a GGUF.
fn spoken(header: crate::gguf::tests::TestGguf) -> crate::gguf::tests::TestGguf {
    let tokens: Vec<String> = (0..super::toys::VOCAB).map(|i| if i < 26 { char::from(b'a' + u8::try_from(i).unwrap()).into() } else { format!("w{i}") }).collect();
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    header
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "qwen2")
        .kv_str_array("tokenizer.ggml.tokens", &tokens)
        .kv_i32_array("tokenizer.ggml.token_type", &[1; super::toys::VOCAB])
        .kv_str_array("tokenizer.ggml.merges", &[])
}

/// Search models as they are published, all dense: a BERT sentence encoder
/// (`MiniLM`), the same with a classifier's head, a Qwen3 decoder that is
/// pooled (harrier) or asked for yes or no (`Qwen3-Reranker`). As a directory
/// and as a GGUF, every way in says that it is dense and what to do.
#[test]
fn a_dense_search_model_is_refused_at_every_way_in() {
    use crate::embed::Embedder;
    use crate::rerank::Reranker;
    let bert_name = |n: &str| {
        let mut n = format!("bert.{}", n.replace("blk.", "encoder.layer."));
        for (ours, hf) in [
            ("attn_output_norm", "attention.output.LayerNorm"),
            ("layer_output_norm", "output.LayerNorm"),
            ("attn_output", "attention.output.dense"),
            ("attn_q", "attention.self.query"),
            ("attn_k", "attention.self.key"),
            ("attn_v", "attention.self.value"),
            ("ffn_up", "intermediate.dense"),
            ("ffn_down", "output.dense"),
            ("token_embd_norm", "embeddings.LayerNorm"),
            ("token_embd", "embeddings.word_embeddings"),
            ("position_embd", "embeddings.position_embeddings"),
            ("token_types", "embeddings.token_type_embeddings"),
        ] {
            n = n.replace(ours, hf);
        }
        // Only the classifier's own head stands outside the trunk.
        n.strip_prefix("bert.classifier").map_or(n.clone(), |rest| format!("classifier{rest}"))
    };
    let qwen_name = |n: &str| {
        let mut n = n.replace("blk.", "model.layers.").replace("token_embd", "model.embed_tokens").replace("output_norm", "model.norm");
        for (ours, hf) in [("attn_output", "self_attn.o_proj"), ("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"), ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")] {
            n = n.replace(ours, hf);
        }
        if n == "output.weight" { "lm_head.weight".into() } else { n }
    };
    let bert = Toy::sentence().plain_dense();
    let mut qwen = Toy::plain().dense();
    qwen.arch = "qwen3";
    let bert_config = |class: &str| format!(r#"{{"architectures": ["{class}"], "model_type": "bert", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "intermediate_size": 128, "max_position_embeddings": 32, "type_vocab_size": 2, "layer_norm_eps": 1e-6, "hidden_act": "gelu"}}"#);
    let qwen_config = |class: &str| format!(r#"{{"architectures": ["{class}"], "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 32, "max_position_embeddings": 512, "eos_token_id": 0, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}}"#);
    let mut scored = stored(&bert);
    scored.push(("classifier.weight".into(), vec![64, 1], vec![0.5; 64]));
    let headless: Vec<_> = stored(&qwen).into_iter().filter(|(n, ..)| n != "output.weight").collect();
    let dirs = [
        ("MiniLM", directory(stored(&bert), bert_name, &bert_config("BertModel"))),
        ("a cross-encoder", directory(scored, bert_name, &bert_config("BertForSequenceClassification"))),
        ("harrier", directory(headless, qwen_name, &qwen_config("Qwen3Model"))),
        ("Qwen3-Reranker", directory(stored(&qwen), qwen_name, &qwen_config("Qwen3ForCausalLM"))),
    ];
    let d = host();
    for (what, dir) in &dirs {
        // As the models folder looks at it.
        let root = std::env::temp_dir().join(format!("mummu-search-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("m")).unwrap();
        for f in ["config.json", "model.safetensors"] {
            std::fs::copy(dir.join(f), root.join("m").join(f)).unwrap();
        }
        std::fs::write(root.join("m/tokenizer.json"), b"{}").unwrap();
        let folder = crate::manage::ModelManager::new(root.clone());
        let folder = folder.refusal("m").unwrap_or_else(|| panic!("{what} is not refused")).to_owned();
        let _ = std::fs::remove_dir_all(&root);
        assert!(folder.contains("converted to a mixture of experts"), "{what}: {folder}");
        for e in [
            onboard_trunk(dir, &d).err().expect("refused").to_string(),
            onboard_dir(dir, &d).err().expect("refused").to_string(),
            Embedder::load_from_dir(dir, &d).err().expect("refused").to_string(),
            Reranker::load_from_dir(dir, &d).err().expect("refused").to_string(),
            crate::disk::Stored::open_dir(dir, &d).err().expect("refused"),
        ] {
            not_split(&e);
        }
    }
    // Pooled one way or another, ranked, or not said.
    for (t, pooling) in [(&bert, Some(1)), (&bert, None), (&qwen, Some(3)), (&qwen, Some(4)), (&qwen, None)] {
        let header = |h| pooling.map_or(h, |p| t.header().kv_u32(&format!("{}.pooling_type", t.arch), p));
        let path = write(header(t.header()), stored(t), false);
        not_split(&Embedder::load_from_gguf(&path, &d).err().expect("refused").to_string());
        not_split(&Reranker::load_from_gguf(&path, &d).err().expect("refused").to_string());
        not_split(&onboard_gguf(&path, &d, Options::default()).err().expect("refused"));
    }
}

/// What a search model's file of experts needs from the loader is there: a
/// decoder and an encoder with experts, gated or not, give a vector from one
/// GGUF.
#[test]
fn a_search_models_file_of_experts_embeds() {
    use crate::embed::Embedder;
    let _path = steady();
    let mut encoder = Toy::shared_ungated(2, &[8, 24, 16, 16]);
    encoder.arch = "bert";
    encoder.x.passes = 1;
    encoder.x.table = 64;
    let mut decoder = Toy::routed();
    decoder.arch = "qwen3";
    for (what, t, pooling) in [("gated decoder", decoder, 3), ("decoder", Toy::ungated(4), 3), ("gated encoder", Toy::sentence(), 1), ("encoder", encoder, 1)] {
        let header = spoken(t.header()).kv_u32(&format!("{}.pooling_type", t.arch), pooling);
        let path = write(header, stored(&t), false);
        let e = Embedder::load_from_gguf(&path, &host()).unwrap_or_else(|e| panic!("{what}: {e}"));
        let v = pollster::block_on(e.embed("abc", crate::embed::TextKind::Document, None, &host())).unwrap().vector;
        assert!(v.len() == 64 && v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0), "{what}: {v:?}");
    }
}

/// The rows of [`Toy::sentence`] and its like over `ids`, in f64: positions
/// and the first segment kind added and normed, every token seen by every
/// other, each part normed after it joins the residual.
#[allow(clippy::cast_precision_loss)]
fn encoder_by_hand(m: &ByHand, ids: &[u32]) -> Vec<Vec<f64>> {
    const D: usize = 32;
    let hidden = super::toys::HIDDEN;
    let row = |name: &str, i: usize| &m.of[name][i * hidden..][..hidden];
    let plus = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    let normed = |name: &str, x: &[f64]| -> Vec<f64> {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let by = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64 + f64::from(1e-6f32)).sqrt();
        let (w, b) = (&m.of[&format!("{name}.weight")], &m.of[&format!("{name}.bias")]);
        x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) / by * w + b).collect()
    };
    let mut xs: Vec<Vec<f64>> = ids.iter().enumerate().map(|(at, &i)| normed("token_embd_norm", &plus(&plus(row("token_embd.weight", i as usize), row("position_embd.weight", at)), row("token_types.weight", 0)))).collect();
    for l in 0..m.t.x.layers.len() {
        let b = |f: &str| format!("blk.{l}.{f}");
        let of = |p: &str, x: &[f64]| plus(&m.times(&b(&format!("{p}.weight")), x), &m.of[&b(&format!("{p}.bias"))]);
        let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|p| xs.iter().map(|x| of(p, x)).collect::<Vec<_>>());
        for at in 0..xs.len() {
            let head = |h: usize| -> Vec<f64> {
                let share: Vec<f64> = k.iter().map(|k| (q[at][h * D..][..D].iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (D as f64).sqrt()).exp()).collect();
                let sum: f64 = share.iter().sum();
                (0..D).map(|d| share.iter().zip(&v).map(|(s, v)| s / sum * v[d]).sum()).collect()
            };
            let x = normed(&b("attn_output_norm"), &plus(&xs[at], &of("attn_output", &[head(0), head(1)].concat())));
            xs[at] = normed(&b("layer_output_norm"), &plus(&x, &m.routed(l, &x)));
        }
    }
    xs
}

/// A sentence encoder whose experts have no gate and widths of their own.
fn uneven_encoder(top_k: usize) -> Toy {
    let mut t = Toy::sentence();
    let widths = vec![vec![8, 24, 16, 16], vec![4, 12, 40, 8]];
    for (layer, w) in t.x.layers.iter_mut().zip(&widths) {
        layer.ffn = FeedForward::Routed {
            width: w.iter().sum(),
            experts: 4,
            top_k,
            by: super::features::Chosen::Router(super::features::Route { score: crate::nn::Score::Softmax, renormalize: true, weighted: false, biased: false, scaled: false }),
            act: crate::nn::Activation::Gelu,
            shared: Some(super::features::SharedExpert { width: 12, count: 1, gated: false }),
            ungated: Some(super::features::Ungated { up_bias: true, down_bias: true, router_bias: true, shared_bias: true }), beside: None,
        };
    }
    t.x.expert_widths = widths;
    t
}

/// The final rows of a decoder: its logits under a head that changes nothing.
fn decoder_by_hand(t: &Toy, ids: &[u32]) -> Vec<Vec<f64>> {
    let mut m = ByHand::new(t);
    let h = super::toys::HIDDEN;
    m.of.insert("output.weight".into(), (0..h * h).map(|i| if i % (h + 1) == 0 { 1.0 } else { 0.0 }).collect());
    worked_out(&m, ids)
}

/// Ids of a text of small letters, as [`spoken`] numbers them.
fn letters(text: &str) -> Vec<u32> {
    text.bytes().map(|b| u32::from(b - b'a')).collect()
}

/// An embedder's GGUF gives the vector its numbers say, both kinds, every
/// expert on or two of four, gated or not, at widths of their own; what the
/// header says of prompts, norm, pooling and length is done, and what it does
/// not say is as it always was. Texts of other lengths beside it change
/// nothing: batched together, padding masked, each vector is the one it
/// gets alone.
#[test]
fn an_embedders_file_is_what_its_numbers_and_its_header_say() {
    use crate::embed::{Embedder, TextKind};
    let _path = steady();
    let unit = |v: &[f64]| -> Vec<f64> {
        let by = v.iter().map(|v| v * v).sum::<f64>().sqrt();
        v.iter().map(|v| v / by).collect()
    };
    let mean = |rows: &[Vec<f64>]| -> Vec<f64> {
        #[allow(clippy::cast_precision_loss)]
        (0..rows[0].len()).map(|c| rows.iter().map(|r| r[c]).sum::<f64>() / rows.len() as f64).collect()
    };
    let texts = ["hgfedc", "b", "zyxwvutsrqponmlkj", "ca"];
    let near = |what: &str, e: &Embedder, text: &str, kind, want: &[f64]| {
        let got = pollster::block_on(e.embed(text, kind, None, &host())).unwrap();
        let by = off(&got.vector, want);
        assert!(by < 2e-4, "{what}, {text}: apart by {by}");
        got
    };
    let encoder: fn(&Toy, &[u32]) -> Vec<Vec<f64>> = |t, ids| encoder_by_hand(&ByHand::new(t), ids);
    for (what, t, rows) in [
        ("decoder, all on", Toy::ungated(4), decoder_by_hand as fn(&Toy, &[u32]) -> _),
        ("decoder, two on", Toy::ungated(2), decoder_by_hand),
        ("gated decoder", Toy::tied(), decoder_by_hand),
        ("encoder, all on", uneven_encoder(4), encoder),
        ("encoder, two on", uneven_encoder(2), encoder),
        ("gated encoder", Toy::sentence(), encoder),
    ] {
        let k = |s: &str| format!("{}.{s}", t.arch);
        // Nothing said: the last token of a decoder, the mean of an encoder,
        // at length one, without a prompt.
        let e = Embedder::load_from_gguf(&write(spoken(t.header()), stored(&t), false), &host()).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(e.max_tokens(), t.x.max_positions.unwrap(), "{what}");
        for text in texts {
            let rows = rows(&t, &letters(text));
            let want = if t.x.causal { rows.last().unwrap().clone() } else { mean(&rows) };
            for kind in [TextKind::Query, TextKind::Document] {
                near(what, &e, text, kind, &unit(&want));
            }
        }
        // The batch is the singles: every text at once, lengths apart.
        let batched = pollster::block_on(e.embed_many(&texts, &host())).unwrap();
        for (text, got) in texts.iter().zip(&batched) {
            let rows = rows(&t, &letters(text));
            let want = if t.x.causal { rows.last().unwrap().clone() } else { mean(&rows) };
            let by = off(&got.vector, &unit(&want));
            assert!(by < 2e-4, "{what}, batched {text}: apart by {by}");
            assert_eq!(got.tokens, text.len(), "{what}, batched {text}");
        }
        // All of it said, each the other way.
        let header = spoken(t.header())
            .kv_u32(&k("pooling_type"), if t.x.causal { 1 } else { 2 })
            .kv_bool("search.normalize", false)
            .kv_u32("search.max_tokens", 9)
            .kv_str("search.prompt.query", "qu")
            .kv_str("search.prompt.document", "d");
        let e = Embedder::load_from_gguf(&write(header, stored(&t), false), &host()).unwrap_or_else(|e| panic!("{what}: {e}"));
        for text in texts {
            for (kind, prompt) in [(TextKind::Query, "qu"), (TextKind::Document, "d")] {
                let mut ids = letters(&format!("{prompt}{text}"));
                let cut = ids.len() > 9;
                ids.truncate(9);
                let rows = rows(&t, &ids);
                let got = near(what, &e, text, kind, &if t.x.causal { mean(&rows) } else { rows[0].clone() });
                assert_eq!((got.tokens, got.truncated), (ids.len(), cut), "{what}, {text}");
            }
        }
        for (header, key) in [
            (spoken(t.header()).kv_str("search.normalize", "false"), "search.normalize"),
            (spoken(t.header()).kv_u32("search.max_tokens", 0), "search.max_tokens"),
            (spoken(t.header()).kv_u32("search.prompt.query", 1), "search.prompt.query"),
            (spoken(t.header()).kv_u32(&k("pooling_type"), 4), "pooling type 4"),
        ] {
            let e = Embedder::load_from_gguf(&write(header, stored(&t), false), &host()).err().expect("refused").to_string();
            assert!(e.contains(key), "{what}: {e}");
        }
    }
}

/// A reranker's GGUF gives the score its numbers say: the prompt of its
/// template, the last token's row, the rows of its head and their bias, the
/// share of `yes` wherever that row stands. Documents of other lengths beside
/// it change nothing, and one too long loses its own tail only.
#[test]
fn a_rerankers_file_is_what_its_numbers_and_its_header_say() {
    use crate::rerank::Reranker;
    let _path = steady();
    let h = super::toys::HIDDEN;
    let rows = spread(3 * h, 9);
    let bias = [0.25f32, -0.5, 0.125];
    let with_head = |t: &Toy, labels: usize, bias: Option<&[f32]>| {
        let mut all = stored(t);
        // As a file that kept the language model's own head, too.
        all.push(("cls.output.weight".into(), vec![h as u64, labels as u64], rows[..labels * h].to_vec()));
        if let Some(b) = bias {
            all.push(("cls.output.bias".into(), vec![labels as u64], b[..labels].to_vec()));
        }
        all
    };
    let header = |t: &Toy, labels: &[&str]| {
        let k = |s: &str| format!("{}.{s}", t.arch);
        spoken(t.header()).kv_u32(&k("pooling_type"), 4).kv_str_array(&k("classifier.output_labels"), labels)
    };
    let asked = |g: crate::gguf::tests::TestGguf| g.kv_str("tokenizer.chat_template.rerank", "ab{query}c{document}de").kv_str("search.instruction", "ab");
    let docs = ["hgfedc", "b", "zyxwvutsrqponmlkj", "ca"];
    let score = |t: &Toy, prompt: &str, labels: usize, yes: usize, bias: Option<&[f32]>| -> f64 {
        let last = decoder_by_hand(t, &letters(prompt)).pop().unwrap();
        let of = |l: usize| rows[l * h..][..h].iter().zip(&last).map(|(w, x)| f64::from(*w) * x).sum::<f64>() + bias.map_or(0.0, |b| f64::from(b[l]));
        if labels == 1 {
            return 1.0 / (1.0 + (-of(0)).exp());
        }
        of(yes).exp() / (0..labels).map(|l| of(l).exp()).sum::<f64>()
    };
    let mut untied = Toy::tied();
    untied.x.output = Output::Head;
    for (what, t) in [("all on", Toy::ungated(4)), ("two on", Toy::ungated(2)), ("gated", Toy::tied()), ("with an unread head", untied)] {
        for (names, yes, bias) in [(&["yes", "no"][..], 0, None), (&["no", "yes"], 1, Some(&bias[..])), (&["maybe", "no", "yes"], 2, Some(&bias[..])), (&["relevant"], 0, None)] {
            let n = names.len();
            let path = write(asked(header(&t, names)), with_head(&t, n, bias), false);
            let r = Reranker::load_from_gguf(&path, &host()).unwrap_or_else(|e| panic!("{what}, {names:?}: {e}"));
            assert_eq!(r.default_instruction(), Some("ab"));
            let ranked = pollster::block_on(r.rank("qr", &docs, None, &host(), |_| std::ops::ControlFlow::Continue(()))).unwrap();
            assert!(ranked.windows(2).all(|w| w[0].relevance >= w[1].relevance) && ranked.len() == docs.len());
            for s in ranked {
                let prompt = format!("abqrc{}de", docs[s.index]);
                let want = score(&t, &prompt, n, yes, bias);
                assert!((f64::from(s.relevance) - want).abs() < 1e-4, "{what}, {names:?}, {}: {} for {want}", docs[s.index], s.relevance);
                assert_eq!(s.tokens, prompt.len());
            }
            // A caller's own instruction takes the place of the file's.
            let (got, _) = pollster::block_on(r.score("qr", "b", Some("xyz"), &host())).unwrap();
            assert!((f64::from(got) - score(&t, "xyzqrcbde", n, yes, bias)).abs() < 1e-4, "{what}");
        }
    }
    let t = Toy::ungated(2);
    let short = write(asked(header(&t, &["yes", "no"])).kv_u32("search.max_tokens", 22), with_head(&t, 2, None), false);
    let r = Reranker::load_from_gguf(&short, &host()).unwrap();
    let (ids, cut) = r.prompt_ids("qr", "zyxwvutsrqponmlkjihg", None).unwrap();
    assert!(cut && r.max_tokens() == 22);
    assert_eq!(ids, letters("abqrczyxwvutsrqponmlde"));
    assert!(r.prompt_ids(&"q".repeat(40), "b", None).is_ok_and(|(ids, cut)| cut && ids.len() == 22 && ids.ends_with(&letters("de"))));
    // What is missing or wrong is named; a dense file is dense first.
    let why = |g, tensors| Reranker::load_from_gguf(&write(g, tensors, false), &host()).err().expect("refused").to_string();
    let k = |s: &str| format!("{}.{s}", t.arch);
    let whole = || with_head(&t, 2, None);
    for (e, says) in [
        (why(asked(spoken(t.header())), stored(&t)), "pooling_type"),
        (why(asked(header(&t, &["yes", "no"])), stored(&t)), "cls.output.weight"),
        (why(asked(header(&t, &["yes"])), whole()), "output_labels"),
        (why(asked(header(&t, &["good", "bad"])), whole()), "output_labels"),
        (why(asked(spoken(t.header()).kv_u32(&k("pooling_type"), 4)), whole()), "output_labels"),
        (why(header(&t, &["yes", "no"]), whole()), "tokenizer.chat_template.rerank"),
        (why(header(&t, &["yes", "no"]).kv_str("tokenizer.chat_template.rerank", "{query}"), whole()), "{document}"),
        (why(asked(header(&uneven_encoder(4), &["yes", "no"])), with_head(&uneven_encoder(4), 2, None)), "causal"),
    ] {
        assert!(e.contains(says), "{says}: {e}");
    }
    let mut dense = Toy::plain().dense();
    dense.arch = "qwen3";
    not_split(&why(asked(header(&dense, &["yes", "no"])), with_head(&dense, 2, None)));
    not_split(&why(spoken(dense.header()), stored(&dense)));
    // Nobody talks to one: it has no head to answer with. Rows that rank in
    // a file that does not say so are nobody's.
    let g = load(&short);
    assert!(g.nodes.iter().all(|n| !matches!(n.block, super::ir::Block::Head(_))));
    assert!(refused(spoken(t.header()), whole()).contains("cls.output.weight"));
}

/// A checkpoint pooled without a head of its own says that none is tied, and
/// that is no fault; asked for answers it is one.
#[test]
fn an_embedder_without_its_untied_head_loads() {
    let _path = steady();
    let mut t = Toy::plain();
    t.arch = "qwen3";
    for l in &mut t.x.layers {
        l.mixer = Toy::tied().x.layers[0].mixer;
    }
    let headless: Vec<_> = stored(&t).into_iter().filter(|(n, ..)| n != "output.weight").collect();
    let dir = checkpoint_of(&t, headless.clone(), &config(&t, r#", "architectures": ["Qwen3Model"], "tie_word_embeddings": false"#));
    let of = |g: &Graph| values(super::pool::pooled(g, &IDS, crate::embed::Pooling::LastToken, &host()));
    let want = of(&t.graph(&host()));
    near("a directory", &want, &of(&onboard_trunk(&dir, &host()).unwrap()));
    assert!(onboard_dir(&dir, &host()).err().expect("no head").to_string().contains("not tied"));
    near("a GGUF", &want, &of(&super::trunk_of(&GgufFile::open(&write(t.header(), headless, false)).unwrap(), "toy", &host()).unwrap()));
}

/// A trunk loaded for the host is not placed — nothing to move, and the
/// follow a retrieval model gets between requests moves nothing. (On an
/// accelerator the same load is placed and split; that wants a card.)
#[test]
fn a_host_trunk_is_unplaced_and_follows_nowhere() {
    let _path = steady();
    let mut t = Toy::plain();
    t.arch = "qwen3";
    let headless: Vec<_> = stored(&t).into_iter().filter(|(n, ..)| n != "output.weight").collect();
    let dir = checkpoint_of(&t, headless, &config(&t, r#", "architectures": ["Qwen3Model"], "tie_word_embeddings": false"#));
    let mut g = onboard_trunk(&dir, &host()).unwrap();
    assert_eq!(super::place::held(&g), None);
    super::place::limit(&mut g, 0);
    assert!(!super::place::after_request(&mut g), "nothing placed, nothing moved");
}

/// The tokenizers of the published search models, written with the keys a
/// converter writes, give the ids of their own `tokenizer.json`; and a
/// reranker's prompt, whole or cut, is the ids of its pieces.
#[test]
#[ignore = "needs MUMMU_SEARCH_MODELS, a folder of the search models' directories"]
fn real_search_tokenizers_are_the_same_from_a_gguf() {
    let Some(root) = std::env::var_os("MUMMU_SEARCH_MODELS").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set MUMMU_SEARCH_MODELS to a folder of the search models' directories");
        return;
    };
    assert!(root.is_dir(), "MUMMU_SEARCH_MODELS is not a directory: {}", root.display());
    let texts = ["Hello, world!", "  two  spaces\n\nand lines\t1234", "naïve café 東京 😀 don't", "<think>\n\n</think>\n\n", "a<|im_end|> b", "Instruct: Find it\nQuery: What is X?", &crate::rerank::prompt("Find it", "What is X?", "X is Y. ")];
    for name in ["all-MiniLM-L6-v2", "harrier-oss-v1-0.6b", "Qwen3-Reranker-0.6B", "Qwen3-Reranker-4B"] {
        let path = root.join(name).join("tokenizer.json");
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let bert = json["model"]["type"] == "WordPiece";
        let mut tokens: std::collections::BTreeMap<u64, (String, i32)> = json["model"]["vocab"].as_object().unwrap().iter().map(|(t, id)| (id.as_u64().unwrap(), (t.clone(), 1))).collect();
        for (t, _) in tokens.values_mut().filter(|_| bert) {
            *t = t.strip_prefix("##").map_or_else(|| format!("\u{2581}{t}"), str::to_owned);
        }
        for a in json["added_tokens"].as_array().unwrap() {
            tokens.insert(a["id"].as_u64().unwrap(), (a["content"].as_str().unwrap().into(), if a["special"] == true { 3 } else { 4 }));
        }
        assert_eq!(*tokens.keys().last().unwrap() as usize + 1, tokens.len(), "{name}: no gaps");
        let (words, types): (Vec<&str>, Vec<i32>) = tokens.values().map(|(t, k)| (t.as_str(), *k)).unzip();
        let mut g = crate::gguf::tests::TestGguf::new().kv_str("general.architecture", "x").kv_str_array("tokenizer.ggml.tokens", &words).kv_i32_array("tokenizer.ggml.token_type", &types);
        g = if bert {
            g.kv_str("tokenizer.ggml.model", "bert").kv_u32("tokenizer.ggml.unknown_token_id", 100).kv_u32("tokenizer.ggml.bos_token_id", 101).kv_u32("tokenizer.ggml.seperator_token_id", 102)
        } else {
            let merges: Vec<String> = json["model"]["merges"].as_array().unwrap().iter().map(|m| m.as_array().map_or_else(|| m.as_str().unwrap().to_owned(), |m| format!("{} {}", m[0].as_str().unwrap(), m[1].as_str().unwrap()))).collect();
            // What the file's own template puts at the end, if anything.
            let end = json["post_processor"]["processors"].as_array().and_then(|p| p.iter().find_map(|p| p["special_tokens"].as_object()?.values().next()?["ids"][0].as_u64()));
            g.kv_str("tokenizer.ggml.model", "gpt2")
                .kv_str("tokenizer.ggml.pre", "qwen2")
                .kv_str_array("tokenizer.ggml.merges", &merges.iter().map(String::as_str).collect::<Vec<_>>())
                .kv_bool("tokenizer.ggml.add_eos_token", end.is_some())
                .kv_u32("tokenizer.ggml.eos_token_id", u32::try_from(end.unwrap_or(151_645)).unwrap())
        };
        let file = write(g, [], false);
        let ours = crate::tokenizer::tokenizer_from_gguf(&GgufFile::open(&file).unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut own = tokenizers::Tokenizer::from_file(&path).unwrap();
        own.with_padding(None).with_truncation(None).unwrap();
        for text in texts {
            for around in [true, false] {
                let ids = |t: &tokenizers::Tokenizer| t.encode(text, around).unwrap().get_ids().to_vec();
                assert_eq!(ids(&ours), ids(&own), "{name}: {text:?} {around}");
            }
        }
        // Cut apart where a long document is, the prompt's ids are the same.
        if !bert {
            let whole = own.encode(texts[6], false).unwrap().get_ids().to_vec();
            let at = texts[6].rfind("<|im_end|>").unwrap();
            let parts = [&texts[6][..at], &texts[6][at..]].map(|t| own.encode(t, false).unwrap().get_ids().to_vec()).concat();
            assert_eq!(whole, parts, "{name}");
        }
    }
}
