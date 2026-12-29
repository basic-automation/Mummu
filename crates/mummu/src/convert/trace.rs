//! What every neuron of every feed-forward layer fires on a sample of text:
//! the patterns the splines are fitted to.

use burn::tensor::{Device, Int, Tensor};

use super::teacher::{Ffn, Teacher, Watch};
use super::util::{Rng, host, ints};

/// Patterns of every neuron (`layer * inter + i`), on tokens the splines are
/// fitted on and on tokens they are judged on.
pub struct Traced {
    pub layers: usize,
    /// The widest layer's neurons.
    pub inter: usize,
    /// Neurons of each layer (layers may differ: Kokoro's sites); a neuron's
    /// index is its layer's offset plus its place in the layer.
    pub units: Vec<usize>,
    /// `[neurons, fit tokens]`, row-major.
    pub fit: Vec<f32>,
    pub fit_tokens: usize,
    /// `[neurons, held tokens]`.
    pub held: Vec<f32>,
    pub held_tokens: usize,
    /// Mean |firing| on a passage's first token (BOS), per neuron.
    pub first: Vec<f32>,
    /// Length of each neuron's output weights (its column of `down`).
    pub down: Vec<f32>,
    /// How much the answers move with each neuron's firing on the same tokens
    /// (back-propagated through every later layer and the head): `[neurons,
    /// fit tokens]` and `[neurons, held tokens]`; empty unless asked for.
    pub gfit: Vec<f32>,
    pub gheld: Vec<f32>,
    /// The two ways in, on the same tokens: each neuron's gate and up
    /// pre-activations (`[neurons, tokens]`, fit and held), the length of the
    /// normed state that came in (`[layers, tokens]`), and the length of each
    /// neuron's gate and up weights (`[neurons]`). A spline's angle of attack
    /// at a neuron is the angle between the state and those weights.
    pub gate_fit: Vec<f32>,
    pub gate_held: Vec<f32>,
    pub up_fit: Vec<f32>,
    pub up_held: Vec<f32>,
    pub xlen_fit: Vec<f32>,
    pub xlen_held: Vec<f32>,
    pub gate_len: Vec<f32>,
    pub up_len: Vec<f32>,
}

/// A zero added to every layer's firing, whose gradient is the firing's.
struct Probe(Vec<Tensor<3>>);

impl Watch for Probe {
    fn nudge(&mut self, _l: usize, fire: Tensor<3>) -> Tensor<3> {
        let z = Tensor::<3>::zeros(fire.dims(), &fire.device()).require_grad();
        self.0.push(z.clone());
        fire + z
    }
}

/// A model the tracing reads: feed-forward layers inside a body that turns
/// token ids into a final state.
pub trait Body {
    fn layers(&self) -> usize;
    /// The widest layer's neurons.
    fn inter(&self) -> usize;
    /// Layer `l`'s feed-forward weights (an ungated part repeats `up` as `gate`).
    fn ffn(&self, l: usize) -> Ffn;
    fn device(&self) -> &Device;
    /// The state after the last layer, `[1, t, width]`, telling `watch` what each layer fired.
    fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3>;
    /// Log-probabilities of the next token from a final state (a causal language model's head).
    fn head(&self, _x: Tensor<3>) -> Tensor<3> {
        panic!("this model has no next-token head: trace it with a readout")
    }
    /// The state before the first layer, when the body can run one layer at a
    /// time ([`Self::one_layer`]): then a readout's backward pass goes one layer
    /// at a time, holding one layer's graph on the card, not all of them.
    fn embed_ids(&self, _ids: &Tensor<2, Int>) -> Option<Tensor<3>> {
        None
    }
    /// Layer `l` of [`Self::body`] alone (only called when [`Self::embed_ids`] gives a state).
    fn one_layer<W: Watch>(&self, _l: usize, _x: Tensor<3>, _watch: &mut W) -> Tensor<3> {
        unreachable!("one_layer without embed_ids")
    }
}

impl Body for Teacher {
    fn layers(&self) -> usize {
        Teacher::layers(self)
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn ffn(&self, l: usize) -> Ffn {
        Teacher::ffn(self, l)
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3> {
        Teacher::body(self, ids, watch)
    }
    fn head(&self, x: Tensor<3>) -> Tensor<3> {
        Teacher::head(self, x)
    }
    fn embed_ids(&self, ids: &Tensor<2, Int>) -> Option<Tensor<3>> {
        Some(Teacher::embed(self, ids))
    }
    fn one_layer<W: Watch>(&self, l: usize, x: Tensor<3>, watch: &mut W) -> Tensor<3> {
        Teacher::one_layer(self, l, x, watch)
    }
}

/// What the gradients of a tracing measure.
pub enum Objective<'a> {
    /// The passage's answers: the log-likelihood of each next token.
    NextToken,
    /// One number per passage from its final state `[1, t, width]` (on the
    /// autodiff device): passage `i`'s share of a ranking objective, say.
    Readout(&'a dyn Fn(usize, Tensor<3>) -> Tensor<1>),
}

/// Per layer, the gradient of passage `i`'s objective by every neuron's
/// firing at tokens `at`: `[at, inter]`.
fn sensitivity<M: Body>(ad: &M, plain: &Device, p: &[i32], at: &[i64], obj: &Objective, i: usize) -> Vec<Vec<f32>> {
    let t = p.len();
    let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], ad.device());
    if let (Objective::Readout(f), Some(x0)) = (obj, ad.embed_ids(&ids)) {
        // One layer at a time: the states between layers without a graph,
        // then back from the readout, each layer run again with its graph.
        // The same gradients as through the whole body at once.
        let idx = ints(at.to_vec(), [at.len()], plain);
        let mut xs = vec![x0];
        for l in 0..ad.layers() {
            let x = ad.one_layer(l, xs[l].clone(), &mut ());
            xs.push(x);
        }
        let xf = xs.pop().expect("a state").require_grad();
        let g = f(i, xf.clone()).backward();
        let mut gx = xf.grad(&g).expect("readout gradient");
        let mut out = vec![Vec::new(); ad.layers()];
        for l in (0..ad.layers()).rev() {
            let xin = xs.pop().expect("a state").require_grad();
            let mut probe = Probe(Vec::new());
            let y = ad.one_layer(l, xin.clone(), &mut probe);
            let g = (y * Tensor::from_inner(gx)).sum().backward();
            out[l] = host(probe.0[0].grad(&g).expect("probe gradient").squeeze_dim::<2>(0).select(0, idx.clone()));
            gx = xin.grad(&g).expect("state gradient");
        }
        return out;
    }
    let mut probe = Probe(Vec::new());
    let x = ad.body(&ids, &mut probe);
    let g = match obj {
        Objective::NextToken => {
            // The answers' gradient at the last state, 64 positions at a time, then back through every layer at once.
            let xd = Tensor::from_inner(x.clone().no_grad()).require_grad();
            let width = x.dims()[2];
            let mut gx = Tensor::<3>::zeros([1, t, width], plain);
            let mut i = 0;
            while i < t - 1 {
                let j = (i + 64).min(t - 1);
                let got = ad.head(xd.clone().slice([0..1, i..j, 0..width]));
                let next = ints(p[i + 1..j + 1].iter().map(|&v| i64::from(v)).collect(), [1, j - i, 1], ad.device());
                let ll = got.gather(2, next).sum();
                let g = ll.backward();
                if let Some(d) = xd.grad(&g) {
                    gx = gx + Tensor::<3>::zeros([1, t, width], plain).slice_assign([0..1, i..j, 0..width], d.slice([0..1, i..j, 0..width]));
                }
                i = j;
            }
            (x * Tensor::from_inner(gx)).sum().backward()
        }
        Objective::Readout(f) => f(i, x).backward(),
    };
    let idx = ints(at.to_vec(), [at.len()], plain);
    probe.0.iter().map(|z| host(z.grad(&g).expect("probe gradient").squeeze_dim::<2>(0).select(0, idx.clone()))).collect()
}

struct Keep {
    at: Vec<i64>,
    /// Per layer, the sampled tokens' normed states `[at, width]` (row-major,
    /// on the host: on the card they filled it), one entry a passage.
    xs: Vec<Vec<Vec<f32>>>,
    /// Per layer, the sampled tokens' firings `[at, inter]`, one entry a passage.
    kept: Vec<Vec<Vec<f32>>>,
    first: Vec<Vec<f32>>,
}

impl Watch for Keep {
    fn fired(&mut self, l: usize, _x: &Tensor<3>, fire: &Tensor<3>) {
        let [_, _, inter] = fire.dims();
        let f: Tensor<2> = fire.clone().squeeze_dim(0);
        let idx = ints(self.at.clone(), [self.at.len()], &f.device());
        self.xs[l].push(host(_x.clone().squeeze_dim::<2>(0).select(0, idx.clone()).no_grad()));
        self.kept[l].push(host(f.clone().select(0, idx)));
        let b = host(f.slice([0..1, 0..inter]).abs());
        for (s, v) in self.first[l].iter_mut().zip(b) {
            *s += v;
        }
    }
}

/// Trace `passages` (each BOS first) through `m`, `at` random tokens of each
/// (never the first); every fourth passage is only judged on.
#[must_use]
pub fn trace(m: &Teacher, ad: Option<&Teacher>, passages: &[Vec<i32>], at: usize, seed: u64) -> Traced {
    trace_with(m, ad, passages, at, seed, &Objective::NextToken, None)
}

/// [`trace`] of any [`Body`], with gradients (when `ad` is given) of
/// `objective`, and the passages judged on (not fitted) marked in `held`
/// (default: every fourth). A passage shorter than `at + 1` tokens gives
/// all its tokens but the first.
#[must_use]
pub fn trace_with<M: Body>(m: &M, ad: Option<&M>, passages: &[Vec<i32>], at: usize, seed: u64, objective: &Objective, held: Option<&[bool]>) -> Traced {
    let (layers, inter) = (m.layers(), m.inter());
    let mut rng = Rng::new(seed);
    let mut keep = Keep { at: Vec::new(), xs: vec![Vec::new(); layers], kept: vec![Vec::new(); layers], first: vec![vec![0.0; inter]; layers] };
    let mut sens: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut counts = Vec::with_capacity(passages.len());
    for (pi, p) in passages.iter().enumerate() {
        let t = p.len();
        assert!(t >= 2, "passage {pi} has {t} tokens: a passage needs its first token and one more");
        keep.at = rng.order(t - 1).into_iter().take(at).map(|i| (i + 1) as i64).collect();
        counts.push(keep.at.len());
        let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], m.device());
        let _ = m.body(&ids, &mut keep);
        if let Some(ad) = ad {
            let s = sensitivity(ad, m.device(), p, &keep.at, objective, pi);
            for (l, v) in s.into_iter().enumerate() {
                sens[l].push(v);
            }
        }
        // Passages differ in length, so each leaves pool pages of new sizes:
        // hand them back (the 4B's trace filled the card in 8 passages).
        crate::backend::return_memory(m.device());
    }
    let held_of = |i: usize| held.map_or(i % 4 == 3, |h| h[i]);
    let fit_tokens: usize = counts.iter().enumerate().filter(|&(i, _)| !held_of(i)).map(|(_, c)| c).sum();
    let held_tokens: usize = counts.iter().enumerate().filter(|&(i, _)| held_of(i)).map(|(_, c)| c).sum();
    let neurons = layers * inter;
    let lay = |src: &Vec<Vec<Vec<f32>>>, width: usize| {
        let mut fit = vec![0.0f32; layers * width * fit_tokens];
        let mut held = vec![0.0f32; layers * width * held_tokens];
        for l in 0..layers {
            let (mut cf, mut ch) = (0, 0);
            for (i, k) in src[l].iter().enumerate() {
                let c = counts[i];
                let (dst, tokens, col) = if held_of(i) { (&mut held, held_tokens, &mut ch) } else { (&mut fit, fit_tokens, &mut cf) };
                for a in 0..c {
                    for n in 0..width {
                        dst[(l * width + n) * tokens + *col + a] = k[a * width + n];
                    }
                }
                *col += c;
            }
        }
        (fit, held)
    };
    let (fit, held) = lay(&keep.kept, inter);
    let (gfit, gheld) = if ad.is_some() { lay(&sens, inter) } else { (Vec::new(), Vec::new()) };
    // The two ways in: gate and up pre-activations, and the state's length.
    let (mut gsrc, mut usrc, mut lsrc): (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>) = (vec![Vec::new(); layers], vec![Vec::new(); layers], vec![Vec::new(); layers]);
    for l in 0..layers {
        let ffn = m.ffn(l);
        let width = ffn.gate.dims()[1];
        for xs in &keep.xs[l] {
            let xs = super::util::tensor(xs.clone(), [xs.len() / width, width], m.device());
            gsrc[l].push(host(xs.clone().matmul(ffn.gate.clone().transpose())));
            usrc[l].push(host(xs.clone().matmul(ffn.up.clone().transpose())));
            lsrc[l].push(host(xs.clone().powi_scalar(2).sum_dim(1).sqrt()));
        }
    }
    let (gate_fit, gate_held) = lay(&gsrc, inter);
    let (up_fit, up_held) = lay(&usrc, inter);
    let (xl_fit, xl_held) = lay(&lsrc, 1);
    let mut gate_len = Vec::with_capacity(neurons);
    let mut up_len = Vec::with_capacity(neurons);
    for l in 0..layers {
        // gate and up are [inter, width]: a neuron's input weights are its row.
        gate_len.extend(host(m.ffn(l).gate.clone().powi_scalar(2).sum_dim(1).sqrt()));
        up_len.extend(host(m.ffn(l).up.clone().powi_scalar(2).sum_dim(1).sqrt()));
    }
    let first = keep.first.into_iter().flatten().map(|v| v / passages.len() as f32).collect();
    let mut down = Vec::with_capacity(neurons);
    for l in 0..layers {
        // down is [width, inter]: a neuron's output weights are its column.
        let d = host(m.ffn(l).down.clone().powi_scalar(2).sum_dim(0).sqrt());
        down.extend(d);
    }
    Traced { layers, inter, units: vec![inter; layers], fit, fit_tokens, held, held_tokens, first, down, gfit, gheld, gate_fit, gate_held, up_fit, up_held, xlen_fit: xl_fit, xlen_held: xl_held, gate_len, up_len }
}

impl Traced {
    /// Save to `path` (raw little-endian), so the grouping can run in a
    /// process of its own: on the card, the trace's memory pool otherwise
    /// keeps the room the grouping needs.
    ///
    /// # Errors
    /// `path` cannot be written.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        let us = |w: &mut std::io::BufWriter<std::fs::File>, v: usize| w.write_all(&(v as u64).to_le_bytes());
        us(&mut w, self.layers)?;
        us(&mut w, self.inter)?;
        us(&mut w, self.fit_tokens)?;
        us(&mut w, self.held_tokens)?;
        us(&mut w, self.units.len())?;
        for &u in &self.units {
            us(&mut w, u)?;
        }
        for v in self.vectors() {
            us(&mut w, v.len())?;
            for c in v.chunks(1 << 16) {
                let b: Vec<u8> = c.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&b)?;
            }
        }
        w.flush()
    }

    /// What [`Traced::save`] wrote.
    ///
    /// # Errors
    /// `path` cannot be read or is cut short.
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Read;
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut us = || -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let (layers, inter, fit_tokens, held_tokens, n) = (us()?, us()?, us()?, us()?, us()?);
        let units = (0..n).map(|_| us()).collect::<std::io::Result<Vec<_>>>()?;
        drop(us);
        let mut vec = || -> std::io::Result<Vec<f32>> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let len = u64::from_le_bytes(b) as usize;
            let mut bytes = vec![0u8; len * 4];
            r.read_exact(&mut bytes)?;
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let mut t = Self { layers, inter, units, fit: vec()?, fit_tokens, held: vec()?, held_tokens, first: vec()?, down: vec()?, gfit: vec()?, gheld: vec()?, gate_fit: vec()?, gate_held: vec()?, up_fit: vec()?, up_held: vec()?, xlen_fit: vec()?, xlen_held: vec()?, gate_len: vec()?, up_len: vec()? };
        t.units.shrink_to_fit();
        Ok(t)
    }

    /// Every vector, in the order [`Traced::save`] writes them.
    fn vectors(&self) -> [&Vec<f32>; 14] {
        [&self.fit, &self.held, &self.first, &self.down, &self.gfit, &self.gheld, &self.gate_fit, &self.gate_held, &self.up_fit, &self.up_held, &self.xlen_fit, &self.xlen_held, &self.gate_len, &self.up_len]
    }

    /// Where layer `l`'s neurons start.
    #[must_use]
    pub fn off(&self, l: usize) -> usize {
        self.units[..l].iter().sum()
    }

    /// Neurons in all.
    #[must_use]
    pub fn total(&self) -> usize {
        self.units.iter().sum()
    }

    /// The layer of each neuron.
    #[must_use]
    pub fn layer_of(&self) -> Vec<usize> {
        self.units.iter().enumerate().flat_map(|(l, &n)| std::iter::repeat_n(l, n)).collect()
    }
}
