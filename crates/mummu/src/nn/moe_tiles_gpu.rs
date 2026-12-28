//! A prompt through a layer of routed experts that lie on a card as one
//! stack ([`GpuBank`]), without a pass over memory that is not a product.
//!
//! As tensor ops the products stand between three such passes: the routed
//! rows gathered by expert, the experts' answers gathered back by token, and
//! their weighted sum. With eight experts a token each moves the prompt's
//! rows eight times over. Here a [`Plan`] says which rows go where, and
//!
//! - gate and up read their rows of `x` where they lie, through the plan;
//! - down writes f16, and one launch reads the answers through the plan and
//!   sums them.
//!
//! The plan is made on the host from a routing that is there, or on the card
//! from the route itself ([`route_plan`]): then a prompt's layer never waits
//! for the host. The tiles are those of [`super::tile_gpu`] and
//! [`super::tile_int_gpu`], under the same judged switch.

use burn::backend::Backend;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, FloatDType, Int, Tensor, TensorData};

use super::kquant_gpu::GpuBank;
use super::tile_gpu::Cores;

/// Which row of a layer's input meets which slot of a stack.
#[derive(Clone, Debug)]
pub struct Plan {
    /// u32: the token of every routed row, rows of one slot together
    /// (`tokens · k`, unused ones at the end); where the answer for (token,
    /// choice) lies among those rows (`tokens · k`); then per run `[slot,
    /// first row, rows]`.
    pub table: Tensor<1, Int>,
    /// The choices' weights in the first `k` columns, `[tokens, ≥ k]` f32.
    pub weights: Tensor<2>,
    pub k: usize,
    pub runs: usize,
    /// Routed rows, or a bound of them.
    pub rows: usize,
}

impl Plan {
    /// From a routing on the host: `active` = the slot, rows and weights of
    /// each expert that has any. A token with fewer choices here than another
    /// fills up with weight 0.
    ///
    /// # Panics
    /// More rows than an i32 counts.
    #[must_use]
    pub fn of(active: &[(u32, &(Vec<i32>, Vec<f32>))], tokens: usize, device: &burn::tensor::Device) -> Self {
        let mut filled = vec![0usize; tokens];
        for (_, (rows, _)) in active {
            rows.iter().for_each(|&r| filled[r as usize] += 1);
        }
        let k = filled.iter().copied().max().unwrap_or(0).max(1);
        let cap = tokens * k;
        let mut table = vec![0u32; 2 * cap];
        let mut weights = vec![0f32; cap];
        filled.fill(0);
        let (mut at, mut runs) = (0usize, Vec::new());
        let small = |n: usize| u32::try_from(n).expect("routed rows fit u32");
        for (slot, (rows, ws)) in active {
            runs.extend([*slot, small(at), small(rows.len())]);
            for (&r, &w) in rows.iter().zip(ws) {
                let t = r as usize;
                table[at] = small(t);
                table[cap + t * k + filled[t]] = small(at);
                weights[t * k + filled[t]] = w;
                filled[t] += 1;
                at += 1;
            }
        }
        table.extend(runs);
        let n = table.len();
        Self {
            table: Tensor::from_data(TensorData::new(table, [n]), (device, DType::U32)),
            weights: Tensor::from_data(TensorData::new(weights, [tokens, k]), (device, DType::F32)),
            k,
            runs: active.len(),
            rows: at,
        }
    }

    /// Rows each slot got, `[runs]`: of a [`route_plan`], per expert.
    #[must_use]
    pub fn counts(&self) -> Tensor<1, Int> {
        let [n] = self.table.dims();
        self.table.clone().slice([n - 3 * self.runs..n]).reshape([self.runs, 3]).slice([0..self.runs, 2..3]).reshape([self.runs])
    }
}

/// The plan of `route [tokens, 2k]` ([`super::kquant_gpu::moe_route`]) over
/// `n` experts whose slots are their ids, made on the card.
#[must_use]
pub fn route_plan(route: Tensor<2>, n: usize) -> Plan {
    let [tokens, wide] = route.dims();
    let k = wide / 2;
    let table = Tensor::from_dispatch(<burn::backend::Dispatch as MoeTilesOps>::moe_plan(route.clone().into_dispatch(), n));
    Plan { table, weights: route, k, runs: n, rows: tokens * k }
}

/// `Σ_choices w · expert(x)` for the rows of `x [tokens, in]` → `[tokens,
/// out]` f32. `act` is on their gates. `None` when the shapes
/// do not chain or no tile has the activation.
#[must_use]
pub fn experts(x: Tensor<2>, [gate, up, down]: [&GpuBank; 3], act: super::Activation, plan: &Plan, cores: Cores) -> Option<Tensor<2>> {
    let ((g, cg, wide, inp), (u, cu, uo, ui), (d, cd, out, di)) = (gate.parts(), up.parts(), down.parts());
    if (wide, inp) != (uo, ui) || di != wide || x.dims()[1] != inp || plan.rows == 0 || !out.is_multiple_of(4) {
        return None;
    }
    let cu = cu
        | match act {
            super::Activation::Silu => 0,
            super::Activation::GeluTanh => super::tile_gpu::GELU,
            _ => return None,
        };
    let x = x.cast(FloatDType::F32);
    Some(Tensor::from_dispatch(<burn::backend::Dispatch as MoeTilesOps>::moe_tiles(
        x.into_dispatch(),
        g.into_dispatch(),
        u.into_dispatch(),
        d.into_dispatch(),
        plan.table.clone().into_dispatch(),
        plan.weights.clone().into_dispatch(),
        [cg, cu, cd],
        [wide, out],
        [plan.k, plan.runs, plan.rows],
        cores,
    )))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
/// The kernels of a prompt's routed layer.
pub trait MoeTilesOps: Backend {
    /// See [`route_plan`]: the table.
    fn moe_plan(route: FloatTensor<Self>, n: usize) -> IntTensor<Self>;
    /// See [`experts`]; `outs` = the experts' width, the output's; `sizes` =
    /// the plan's `k`, `runs`, `rows`.
    fn moe_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, table: IntTensor<Self>, weights: FloatTensor<Self>, codes: [u32; 3], outs: [usize; 2], sizes: [usize; 3], cores: Cores) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::MoeTilesOps;
    use crate::nn::tile_gpu::Cores;
    use crate::nn::tile_gpu::cube_impl::{Group, product};
    use crate::nn::tile_int_gpu as int_tiles;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_cubecl::{
        CubeBackend, CubeRuntime,
        kernel::{cast, into_contiguous},
        ops::numeric::empty_device_dtype,
        tensor::CubeTensor,
    };
    use cubecl::prelude::*;
    use half::f16;

    /// The expert of (token, choice) `id`; past the experts for a row whose
    /// logits are not numbers.
    #[cube]
    fn chosen(route: &Tensor<f32>, id: usize, k: usize) -> u32 {
        u32::cast_from(route[id / k * route.stride(0) + k + id % k])
    }

    #[cube(launch)]
    fn count_kernel(route: &Tensor<f32>, counts: &Tensor<Atomic<u32>>, k: u32, n: u32) {
        let k = usize::cast_from(k);
        if ABSOLUTE_POS < route.shape(0) * k {
            let e = chosen(route, ABSOLUTE_POS, k);
            if e < n {
                counts[usize::cast_from(e)].fetch_add(1u32);
            }
        }
    }

    /// Runs of experts `0..n` one after another, and where each fills from.
    #[cube(launch)]
    fn runs_kernel(counts: &Tensor<u32>, table: &mut Tensor<u32>, next: &mut Tensor<u32>, runs_at: u32, n: u32) {
        let e = ABSOLUTE_POS;
        if e < usize::cast_from(n) {
            let mut from = 0u32;
            for i in 0..e {
                from += counts[i];
            }
            let at = usize::cast_from(runs_at) + 3 * e;
            table[at] = u32::cast_from(e);
            table[at + 1] = from;
            table[at + 2] = counts[e];
            next[e] = from;
        }
    }

    /// Rows of a run lie in whatever order they come: a row's answer does not
    /// depend on its place.
    #[cube(launch)]
    fn place_kernel(route: &Tensor<f32>, next: &Tensor<Atomic<u32>>, table: &mut Tensor<u32>, k: u32, n: u32) {
        let k = usize::cast_from(k);
        let cap = route.shape(0) * k;
        let id = ABSOLUTE_POS;
        if id < cap {
            let e = chosen(route, id, k);
            let mut at = 0u32;
            if e < n {
                at = next[usize::cast_from(e)].fetch_add(1u32);
                table[usize::cast_from(at)] = u32::cast_from(id / k);
            }
            table[cap + id] = at;
        }
    }

    /// Units of a token's sum, four values at a time each.
    const UNITS: usize = 128;

    /// `out[t] = Σ_s weights[t, s] · ys[place(t, s)]`.
    #[cube(launch)]
    fn sum_kernel(ys: &Tensor<Vector<f16, Const<4>>>, weights: &Tensor<f32>, table: &Tensor<u32>, out: &mut Tensor<Vector<f32, Const<4>>>, #[comptime] k: usize) {
        let t = usize::cast_from(CUBE_POS_X);
        let words = out.shape(1) / 4;
        let pitch = ys.stride(0) / 4;
        let places = (out.shape(0) + t) * k;
        let row = t * (out.stride(0) / 4);
        let mut from = Array::<usize>::new(k);
        let mut w = Array::<f32>::new(k);
        #[unroll]
        for s in 0..k {
            from[s] = usize::cast_from(table[places + s]) * pitch;
            w[s] = weights[t * weights.stride(0) + s];
        }
        let mut i = usize::cast_from(UNIT_POS);
        while i < words {
            let mut y = Vector::<f32, Const<4>>::new(0.0f32);
            #[unroll]
            for s in 0..k {
                y = y + Vector::<f32, Const<4>>::cast_from(ys[from[s] + i]) * Vector::new(w[s]);
            }
            out[row + i] = y;
            i += UNITS;
        }
    }

    impl<R: CubeRuntime> MoeTilesOps for CubeBackend<R> {
        fn moe_plan(route: FloatTensor<Self>, n: usize) -> IntTensor<Self> {
            let route = into_contiguous(route);
            let [tokens, wide] = route.meta.shape().dims::<2>();
            let k = wide / 2;
            let cap = tokens * k;
            let client = route.client.clone();
            let ints = |len: usize| empty_device_dtype(client.clone(), route.device.clone(), Shape::new([len]), DType::U32);
            let zeros = client.create_from_slice(u32::as_bytes(&vec![0u32; n]));
            let counts = CubeTensor::new_contiguous(client.clone(), route.device.clone(), Shape::new([n]), zeros, DType::U32);
            let (table, next) = (ints(2 * cap + 3 * n), ints(n));
            let small = |n: usize| u32::try_from(n).expect("routed rows fit u32");
            let each = CubeCount::Static(small(cap.div_ceil(256)), 1, 1);
            let dim = CubeDim::new_1d(256);
            count_kernel::launch::<R>(&client, each.clone(), dim, route.clone().into_tensor_arg(), counts.clone().into_tensor_arg(), small(k), small(n));
            let runs = CubeCount::Static(small(n.div_ceil(64)), 1, 1);
            runs_kernel::launch::<R>(&client, runs, CubeDim::new_1d(64), counts.into_tensor_arg(), table.clone().into_tensor_arg(), next.clone().into_tensor_arg(), small(2 * cap), small(n));
            place_kernel::launch::<R>(&client, each, dim, route.into_tensor_arg(), next.into_tensor_arg(), table.clone().into_tensor_arg(), small(k), small(n));
            table
        }

        fn moe_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, table: IntTensor<Self>, weights: FloatTensor<Self>, codes: [u32; 3], outs: [usize; 2], [k, runs, rows]: [usize; 3], cores: Cores) -> FloatTensor<Self> {
            let (x, table, weights) = (into_contiguous(x), into_contiguous(table), into_contiguous(weights));
            let [tokens, inp] = x.meta.shape().dims::<2>();
            let routed = Group { table: table.clone(), runs, rows, runs_at: 2 * tokens * k, through: true };
            let placed = Group { through: false, ..routed.clone() };
            let (first, last) = ((codes[0], codes[1]), (codes[2], codes[2]));
            let sums = cores == Cores::F16Sums;
            let ys = if cores == Cores::Int {
                let act = int_tiles::product(&int_tiles::quantize(&x), inp, &gate, Some(&up), Some(&routed), first, outs[0], DType::F16);
                int_tiles::product(&int_tiles::quantize(&act), outs[0], &down, None, Some(&placed), last, outs[1], DType::F16)
            } else {
                let act = product(&cast(x, DType::F16), &gate, Some(&up), Some(&routed), first, sums, outs[0], DType::F16);
                product(&act, &down, None, Some(&placed), last, sums, outs[1], DType::F16)
            };
            let out = empty_device_dtype(ys.client.clone(), ys.device.clone(), Shape::new([tokens, outs[1]]), DType::F32);
            let count = CubeCount::Static(u32::try_from(tokens).expect("rows fit u32"), 1, 1);
            sum_kernel::launch::<R>(&ys.client.clone(), count, CubeDim::new_1d(UNITS as u32), ys.into_tensor_arg(), weights.into_tensor_arg(), table.into_tensor_arg(), out.clone().into_tensor_arg(), k);
            out
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::MoeTilesOps;
    use crate::nn::tile_gpu::Cores;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct MakePlan<B> {
        desc: CustomOpIr,
        n: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + MoeTilesOps> Operation<B1::FusionRuntime> for MakePlan<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([route], [out]) = self.desc.as_fixed();
            let table = B1::moe_plan(handles.get_float_tensor::<B1>(route), self.n);
            handles.register_int_tensor::<B1>(&out.id, table);
        }
    }

    #[derive(Clone, Debug)]
    struct Tiles<B> {
        desc: CustomOpIr,
        codes: [u32; 3],
        outs: [usize; 2],
        sizes: [usize; 3],
        cores: Cores,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + MoeTilesOps> Operation<B1::FusionRuntime> for Tiles<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x, gate, up, down, table, weights], [out]) = self.desc.as_fixed();
            let (x, weights) = (handles.get_float_tensor::<B1>(x), handles.get_float_tensor::<B1>(weights));
            let [gate, up, down, table] = [gate, up, down, table].map(|t| handles.get_int_tensor::<B1>(t));
            let y = B1::moe_tiles(x, gate, up, down, table, weights, self.codes, self.outs, self.sizes, self.cores);
            handles.register_float_tensor::<B1>(&out.id, y);
        }
    }

    impl<B: FusionBackend + MoeTilesOps> MoeTilesOps for Fusion<B> {
        fn moe_plan(route: FloatTensor<Self>, n: usize) -> IntTensor<Self> {
            let client = route.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([route.shape[0] * route.shape[1] + 3 * n]), DType::U32);
            let desc = CustomOpIr::new("mummu_moe_plan", &[route.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), MakePlan::<B> { desc, n, _b: core::marker::PhantomData }).output()
        }

        fn moe_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, table: IntTensor<Self>, weights: FloatTensor<Self>, codes: [u32; 3], outs: [usize; 2], sizes: [usize; 3], cores: Cores) -> FloatTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([x.shape[0], outs[1]]), DType::F32);
            let desc = CustomOpIr::new("mummu_moe_tiles", &[x.into_ir(), gate.into_ir(), up.into_ir(), down.into_ir(), table.into_ir(), weights.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Tiles::<B> { desc, codes, outs, sizes, cores, _b: core::marker::PhantomData }).output()
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::super::kquant::Kind;
    use super::super::kquant_gpu::{moe_route, tests::random_weight};
    use super::super::tile_gpu::{Cores, FORCE, swiglu};
    use super::*;

    fn host(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    /// A stack's experts in one launch per product answer as each does alone,
    /// weighted and summed on the host, on either cores and by either plan:
    /// runs of every size, an expert nobody chose, slots out of order.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_moe_tiles_are_the_experts_one_by_one() {
        let device = crate::backend::cuda_device();
        let (inp, wide, n, k, tokens) = (512usize, 256usize, 5usize, 2usize, 211usize);
        // Expert 4 is never chosen, expert 3 once.
        let logits: Vec<f32> = (0..tokens * n)
            .map(|i| match (i / n, i % n) {
                (_, 4) => -50.0,
                (t, 3) => if t == 77 { 9.0 } else { -40.0 },
                (t, e) => ((t * 31 + e * 17) % 23) as f32 / 7.0 + if e == 0 { 1.0 } else { 0.0 },
            })
            .collect();
        let route = moe_route(Tensor::from_data(TensorData::new(logits, [tokens, n]), &device), k, crate::nn::Shares::Renormalized);
        let r = host(route.clone());
        let mut by_expert = vec![(Vec::new(), Vec::new()); n];
        for t in 0..tokens {
            for s in 0..k {
                let e = r[t * 2 * k + k + s] as usize;
                by_expert[e].0.push(t as i32);
                by_expert[e].1.push(r[t * 2 * k + s]);
            }
        }
        assert!(by_expert[4].0.is_empty() && by_expert[3].0 == [77]);
        let made = route_plan(route, n);
        let counts = made.counts().into_data().convert::<i64>().try_into_vec::<i64>().unwrap();
        assert_eq!(counts, by_expert.iter().map(|e| e.0.len() as i64).collect::<Vec<_>>());
        let active = |order: &[usize]| order.iter().map(|&e| (e as u32, &by_expert[e])).collect::<Vec<_>>();
        let plans = [made, Plan::of(&active(&[2, 0, 3, 1]), tokens, &device)];

        let xs: Vec<f32> = (0..tokens * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs, [tokens, inp]), &device);
        for kinds in [[Kind::Q4K, Kind::Q4K, Kind::Q6K], [Kind::Q5K, Kind::Q6K, Kind::Q80], [Kind::Q50, Kind::Q4K, Kind::Q40]] {
            let stack = |p: usize, out, inp| (0..n).map(|e| random_weight(kinds[p], out, inp, (10 * p + e) as u64 + 1)).collect::<Vec<_>>();
            let hosts = [stack(0, wide, inp), stack(1, wide, inp), stack(2, inp, wide)];
            let banks = hosts.each_ref().map(|ws| GpuBank::upload(&ws.iter().collect::<Vec<_>>(), &device).unwrap());
            for (act, cores) in [crate::nn::Activation::Silu, crate::nn::Activation::GeluTanh].into_iter().flat_map(|a| Cores::ALL.into_iter().map(move |c| (a, c))) {
                // Every shape of both kernels once; the second set of kinds is
                // about their mix.
                for launch in 0..if kinds[0] != kinds[1] { 2 } else if cores == Cores::Int { 8 } else { 4 } {
                    *FORCE.lock().unwrap() = Some(launch);
                    let mut want = vec![0f32; tokens * inp];
                    for (e, (rows, ws)) in by_expert.iter().enumerate() {
                        let [g, u, d] = banks.each_ref().map(|b| b.member(e));
                        let y = host(swiglu(x.clone(), &g, &u, &d, act, cores).expect("the shapes chain"));
                        for (&t, &w) in rows.iter().zip(ws) {
                            let t = t as usize * inp;
                            (0..inp).for_each(|i| want[t + i] += w * y[t + i]);
                        }
                    }
                    let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                    assert!(peak > 0.0);
                    for (p, plan) in plans.iter().enumerate() {
                        let got = host(experts(x.clone(), banks.each_ref().map(|b| &**b), act, plan, cores).expect("the shapes chain"));
                        let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        // The answers are summed from f16.
                        assert!(worst <= 1e-3 * peak, "{kinds:?} {act:?} {cores:?} launch {launch} plan {p}: {worst} of {peak}");
                    }
                    *FORCE.lock().unwrap() = None;
                }
            }
        }
    }
}
