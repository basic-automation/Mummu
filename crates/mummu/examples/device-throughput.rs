//! What each device of this machine adds to a model's weight products, alone
//! and beside the others.
//!
//! `device-throughput <gguf> [--rows N] [--secs S] [--rounds R] [--patience S]
//! [--card 0]
//! [--only read|token|share|attention|prompt|shared]`, `--patience` being how long it may wait for quiet moments.
//!
//! Decode is bound by memory, and an integrated GPU reads the same memory as
//! the CPU, so its speed alone says nothing: the question is whether it adds
//! to a busy CPU or takes from it. Every arm runs over the same weights: all
//! rows of a dense model's layers, or 8 experts a layer that change every
//! step, so nothing is answered from a cache.
//!
//! - The host runs [`KQuantWeight::matmul`] on a decode team, as a graph does.
//! - The card runs [`GpuWeight::gemv`].
//! - The integrated GPU runs a kernel of this file: the file's own blocks,
//!   the host's own 8-bit activations, integer dot products. It is a stand-in
//!   for the best a tuned kernel could do, not a path of the library.
//!
//! Its weights and the host's are the same bytes: a cached buffer of its
//! driver, mapped into this process (`VK_EXT_external_memory_dma_buf`), so
//! nothing is copied. The other way round, host memory imported into Vulkan,
//! is timed too: the kernel walks its pages at every submission.
//! `other cores` is how many cores other programs kept busy meanwhile: a row
//! where it is not near 0 is no measurement.

#![recursion_limit = "256"]

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("Linux only: it imports host memory into Vulkan");
}

#[cfg(target_os = "linux")]
fn main() {
    linux::main();
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use mummu::gguf::GgufFile;
    use mummu::nn::kquant::{Blocks, KQuantWeight, Kind};

    // ---------------------------------------------------------------- shader

    /// `y[m, out] = x[m, in] · wᵀ`, one invocation per output row, `t` tokens
    /// at a time. Rows of one workgroup read the same activations, so those
    /// are scalar loads.
    fn shader(kind: Kind, t: usize) -> String {
        let mut s = String::from(
            "struct P { w0: u32, row: u32, nb: u32, out: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> xq: array<u32>;
@group(0) @binding(2) var<storage, read> xs: array<i32>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.x * 64u + l.x;
  if (row >= p.out) { return; }
",
        );
        let words = kind.block() / 4;
        for k in 0..t {
            let _ = writeln!(s, "  var a{k} = 0.0;");
        }
        let _ = writeln!(s, "  for (var b = 0u; b < p.nb; b++) {{\n    let xb = (g.y * p.nb + b) * {}u;", words * t);
        let _ = writeln!(s, "    let sb = (g.y * p.nb + b) * {}u;\n    let db = (g.y * p.nb + b) * {t}u;", 16 * t);
        // The sum of `dot(q, x)` over `(weight word, activation word)` pairs.
        let dots = |s: &mut String, name: &str, pairs: &[(String, usize)]| {
            for k in 0..t {
                let e: Vec<String> = pairs.iter().map(|(q, x)| format!("dot4I8Packed({q}, xq[xb + {}u])", x * t + k)).collect();
                let _ = writeln!(s, "    let {name}_{k} = {};", e.join(" + "));
            }
        };
        match kind {
            Kind::Q4K | Kind::Q5K => {
                let five = kind == Kind::Q5K;
                let _ = writeln!(s, "    let o = (p.w0 + row * p.row + b * {}u) / 4u;", kind.block_bytes());
                s += "    let dd = unpack2x16float(w[o]);
    let s0 = w[o + 1u]; let s1 = w[o + 2u]; let s2 = w[o + 3u];
    let sc = array<u32, 2>(s0 & 0x3f3f3f3fu, (s2 & 0x0f0f0f0fu) | ((s0 >> 2u) & 0x30303030u));
    let mn = array<u32, 2>(s1 & 0x3f3f3f3fu, ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 >> 2u) & 0x30303030u));\n";
                let qs = if five { 12 } else { 4 };
                for i in 0..32 {
                    let _ = writeln!(s, "    let q{i} = w[o + {}u];", qs + i);
                }
                if five {
                    for i in 0..8 {
                        let _ = writeln!(s, "    let h{i} = w[o + {}u];", 4 + i);
                    }
                }
                for j in 0..8 {
                    let pairs: Vec<(String, usize)> = (0..8)
                        .map(|i| {
                            let q = format!("q{}", j / 2 * 8 + i);
                            let lo = if j % 2 == 0 { format!("({q} & 0x0f0f0f0fu)") } else { format!("(({q} >> 4u) & 0x0f0f0f0fu)") };
                            (if five { format!("({lo} | (((h{i} >> {j}u) & 0x01010101u) << 4u))") } else { lo }, j * 8 + i)
                        })
                        .collect();
                    dots(&mut s, &format!("s{j}"), &pairs);
                }
                for k in 0..t {
                    let at = |v: &str, j: usize| format!("i32(extractBits({v}[{}], {}u, 8u))", j / 4, j % 4 * 8);
                    let sum: Vec<String> = (0..8).map(|j| format!("{} * s{j}_{k}", at("sc", j))).collect();
                    let min: Vec<String> = (0..8).map(|j| format!("{} * xs[sb + {}u]", at("mn", j), j * t + k)).collect();
                    let _ = writeln!(s, "    a{k} += xd[db + {k}u] * (dd.x * f32({}) - dd.y * f32({}));", sum.join(" + "), min.join(" + "));
                }
            }
            Kind::Q6K => {
                s += "    let bo = p.w0 + row * p.row + b * 210u; let sh = (bo & 2u) * 8u; let o = bo >> 2u;\n";
                for i in 0..54 {
                    let _ = writeln!(s, "    let r{i} = w[o + {i}u];");
                }
                for i in 0..53 {
                    let _ = writeln!(s, "    let v{i} = (r{i} >> sh) | ((r{} << (16u - sh)) << 16u);", i + 1);
                }
                s += "    let d = unpack2x16float(v52).x;\n";
                for k in 0..t {
                    let _ = writeln!(s, "    var i{k} = 0;");
                }
                for n in 0..2 {
                    for half in 0..2 {
                        for q in 0..4 {
                            let pairs: Vec<(String, usize)> = (0..4)
                                .map(|u| {
                                    let ql = format!("v{}", n * 16 + half * 4 + u + (q % 2) * 8);
                                    let qh = format!("v{}", 32 + n * 8 + half * 4 + u);
                                    let lo = if q < 2 { format!("({ql} & 0x0f0f0f0fu)") } else { format!("(({ql} >> 4u) & 0x0f0f0f0fu)") };
                                    (format!("({lo} | ((({qh} >> {}u) & 0x03030303u) << 4u))", 2 * q), 32 * n + 8 * q + half * 4 + u)
                                })
                                .collect();
                            let g = 8 * n + 2 * q + half;
                            dots(&mut s, &format!("s{g}"), &pairs);
                            let _ = writeln!(s, "    let c{g} = extractBits(bitcast<i32>(v{}), {}u, 8u);", 48 + g / 4, g % 4 * 8);
                            for k in 0..t {
                                let _ = writeln!(s, "    i{k} += c{g} * (s{g}_{k} - 32 * xs[sb + {}u]);", g * t + k);
                            }
                        }
                    }
                }
                for k in 0..t {
                    let _ = writeln!(s, "    a{k} += xd[db + {k}u] * d * f32(i{k});");
                }
            }
            Kind::Q80 => {
                s += "    let bo = p.w0 + row * p.row + b * 34u; let o = bo >> 2u; let odd = (bo & 2u) != 0u;\n";
                for i in 0..9 {
                    let _ = writeln!(s, "    let r{i} = w[o + {i}u];");
                }
                s += "    let d = unpack2x16float(select(r0, r0 >> 16u, odd)).x;\n";
                for i in 0..8 {
                    let _ = writeln!(s, "    let q{i} = select((r{i} >> 16u) | (r{0} << 16u), r{0}, odd);", i + 1);
                }
                let pairs: Vec<(String, usize)> = (0..8).map(|i| (format!("q{i}"), i)).collect();
                dots(&mut s, "s", &pairs);
                for k in 0..t {
                    let _ = writeln!(s, "    a{k} += xd[db + {k}u] * d * f32(s_{k});");
                }
            }
        }
        s += "  }\n";
        for k in 0..t {
            let _ = writeln!(s, "  y[(g.y * {t}u + {k}u) * p.out + row] = a{k};");
        }
        s + "}\n"
    }

    /// Nothing but reading: the most any kernel could stream.
    const READ: &str = "struct P { w0: u32, row: u32, nb: u32, out: u32 }
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  var a = vec4<u32>(0u);
  let o = p.w0 + g.x * 4096u + l.x * 4u;
  for (var i = 0u; i < 16u; i++) {
    let q = o + i * 256u;
    a ^= w[q]; a += w[q + 1u]; a ^= w[q + 2u]; a += w[q + 3u];
  }
  if (a.x + a.y + a.z + a.w == 12345u) { y[0] = 1.0; }
}
";

    /// Activations as the host's kernels quantize them, `t` tokens
    /// interleaved word by word.
    struct Acts {
        q: Vec<u32>,
        s: Vec<i32>,
        d: Vec<f32>,
    }

    fn acts(kind: Kind, x: &[f32], m: usize, inp: usize, t: usize) -> Acts {
        let bl = kind.block();
        let (nb, words, groups) = (inp / bl, bl / 4, m / t);
        let mut a = Acts { q: vec![0; groups * nb * words * t], s: vec![0; groups * nb * 16 * t], d: vec![0.0; groups * nb * t] };
        for i in 0..m {
            let (g, k) = (i / t, i % t);
            for b in 0..nb {
                let xb = &x[i * inp + b * bl..][..bl];
                let max = xb.iter().copied().fold(0f32, |a, v| if v.abs() > a.abs() { v } else { a });
                let at = g * nb + b;
                let q: Vec<i8> = if kind == Kind::Q80 {
                    let dd = max.abs() / 127.0;
                    a.d[at * t + k] = f32::from(half::f16::from_f32(dd));
                    xb.iter().map(|v| (v / dd).round() as i8).collect()
                } else {
                    let is = -127.0 / max;
                    a.d[at * t + k] = 1.0 / is;
                    xb.iter().map(|v| (is * v).round_ties_even().min(127.0) as i8).collect()
                };
                for (j, c) in q.chunks_exact(4).enumerate() {
                    a.q[(at * words + j) * t + k] = u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]);
                }
                // Q6_K scales 16 values, the others subtract a minimum of 32.
                for (j, c) in q.chunks_exact(if kind == Kind::Q6K { 16 } else { 32 }).enumerate() {
                    a.s[(at * 16 + j) * t + k] = c.iter().map(|&v| i32::from(v)).sum();
                }
            }
        }
        a
    }

    // ------------------------------------------------------- integrated GPU

    struct Igpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        kinds: std::collections::HashMap<(Kind, usize), wgpu::ComputePipeline>,
        read: wgpu::ComputePipeline,
        name: String,
    }

    /// One product, ready to be encoded.
    struct Dispatch {
        pipe: wgpu::ComputePipeline,
        group: wgpu::BindGroup,
        size: [u32; 2],
    }

    /// Host pointers into Vulkan, and its memory out to the host.
    const EXTENSIONS: [&std::ffi::CStr; 3] = [ash::ext::external_memory_host::NAME, ash::khr::external_memory_fd::NAME, ash::ext::external_memory_dma_buf::NAME];

    impl Igpu {
        fn new() -> Option<Self> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN)).into_iter().find(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)?;
            let desc = wgpu::DeviceDescriptor {
                required_features: wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            };
            // SAFETY: the device is made from this very adapter; the callback
            // only adds an extension the driver lists.
            let (device, queue) = unsafe {
                let hal = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
                let open = hal
                    .open_with_callback(desc.required_features, &desc.required_limits, &desc.memory_hints, Some(Box::new(|a| a.extensions.extend(EXTENSIONS.iter().filter(|e| !a.extensions.contains(e)).copied().collect::<Vec<_>>()))))
                    .ok()?;
                adapter.create_device_from_hal(open, &desc).ok()?
            };
            let pipe = |code: String| {
                let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.into()) };
                // SAFETY: every index above is inside the buffers this file binds.
                let module = unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: None, compilation_options: wgpu::PipelineCompilationOptions::default(), cache: None })
            };
            let mut kinds = std::collections::HashMap::new();
            for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80] {
                for t in [1, 4, 8] {
                    kinds.insert((kind, t), pipe(shader(kind, t)));
                }
            }
            let read = pipe(READ.into());
            Some(Self { name: adapter.get_info().name, device, queue, kinds, read })
        }

        /// A storage buffer over `map` itself.
        fn import(&self, map: &memmap2::Mmap) -> Result<wgpu::Buffer, String> {
            use ash::vk;
            let size = map.len() as u64;
            // SAFETY: page-aligned memory of whole pages that outlives the
            // buffer (the caller drops it first), bound to a buffer of its size.
            unsafe {
                let hal = self.device.as_hal::<wgpu::hal::api::Vulkan>().ok_or("no Vulkan device")?;
                let (inst, dev) = (hal.shared_instance().raw_instance(), hal.raw_device());
                let host = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
                let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(host);
                let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER).push_next(&mut ext);
                let raw = dev.create_buffer(&info, None).map_err(|e| format!("buffer: {e}"))?;
                let need = dev.get_buffer_memory_requirements(raw);
                let fns = ash::ext::external_memory_host::Device::new(inst, dev);
                let ptr = map.as_ptr().cast_mut().cast();
                let mut props = vk::MemoryHostPointerPropertiesEXT::default();
                (fns.fp().get_memory_host_pointer_properties_ext)(dev.handle(), host, ptr, &mut props).result().map_err(|e| format!("pointer: {e}"))?;
                let bits = need.memory_type_bits & props.memory_type_bits;
                if bits == 0 {
                    return Err("no memory type takes it".into());
                }
                let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(host).host_pointer(ptr);
                let alloc = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(bits.trailing_zeros()).push_next(&mut import);
                let mem = dev.allocate_memory(&alloc, None).map_err(|e| format!("import: {e}"))?;
                dev.bind_buffer_memory(raw, mem, 0).map_err(|e| format!("bind: {e}"))?;
                let buf = wgpu::hal::vulkan::Buffer::from_raw_managed(raw, mem, 0, size);
                drop(hal);
                Ok(self.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(buf, &wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false }))
            }
        }

        /// Cached memory of the driver's as a storage buffer and as a map of
        /// this process, `size` bytes.
        fn shared(&self, size: usize) -> Result<(wgpu::Buffer, memmap2::MmapMut), String> {
            use ash::vk;
            use std::os::fd::FromRawFd as _;
            // SAFETY: a new buffer bound to new memory of the size it needs;
            // the exported descriptor is ours to close.
            unsafe {
                let hal = self.device.as_hal::<wgpu::hal::api::Vulkan>().ok_or("no Vulkan device")?;
                let (inst, dev) = (hal.shared_instance().raw_instance(), hal.raw_device());
                let kind = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
                let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
                let info = vk::BufferCreateInfo::default().size(size as u64).usage(vk::BufferUsageFlags::STORAGE_BUFFER).push_next(&mut ext);
                let raw = dev.create_buffer(&info, None).map_err(|e| format!("buffer: {e}"))?;
                let need = dev.get_buffer_memory_requirements(raw);
                let types = inst.get_physical_device_memory_properties(hal.raw_physical_device());
                let cached = vk::MemoryPropertyFlags::HOST_CACHED | vk::MemoryPropertyFlags::HOST_COHERENT;
                let at = (0..types.memory_type_count).find(|&i| need.memory_type_bits & (1 << i) != 0 && types.memory_types[i as usize].property_flags.contains(cached)).ok_or("no cached memory type")?;
                let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(kind);
                let alloc = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(at).push_next(&mut export);
                let mem = dev.allocate_memory(&alloc, None).map_err(|e| format!("allocate: {e}"))?;
                dev.bind_buffer_memory(raw, mem, 0).map_err(|e| format!("bind: {e}"))?;
                let fd = ash::khr::external_memory_fd::Device::new(inst, dev)
                    .get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(kind))
                    .map_err(|e| format!("export: {e}"))?;
                let map = memmap2::MmapOptions::new().len(size).map_mut(&std::fs::File::from_raw_fd(fd)).map_err(|e| format!("map: {e}"))?;
                let buf = wgpu::hal::vulkan::Buffer::from_raw_managed(raw, mem, 0, need.size);
                drop(hal);
                let desc = wgpu::BufferDescriptor { label: None, size: size as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false };
                Ok((self.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(buf, &desc), map))
            }
        }

        fn buffer(&self, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes.len().next_multiple_of(16) as u64, usage, mapped_at_creation: true });
            b.slice(..).get_mapped_range_mut().expect("mapped at creation").slice(..bytes.len()).copy_from_slice(bytes);
            b.unmap();
            b
        }

        fn submit(&self, ds: &[Dispatch]) {
            let mut e = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                for d in ds {
                    pass.set_pipeline(&d.pipe);
                    pass.set_bind_group(0, &d.group, &[]);
                    pass.dispatch_workgroups(d.size[0], d.size[1], 1);
                }
            }
            self.queue.submit([e.finish()]);
        }

        fn wait(&self, spin: bool) {
            if spin {
                while !self.device.poll(wgpu::PollType::Poll).expect("poll").is_queue_empty() {
                    std::hint::spin_loop();
                }
            } else {
                self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            }
        }

        fn run(&self, ds: &[Dispatch]) {
            self.submit(ds);
            self.wait(false);
        }

        fn bind(&self, pipe: &wgpu::ComputePipeline, bufs: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
            let entries: Vec<_> = bufs.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }).collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
        }
    }

    // --------------------------------------------------------------- weights

    /// Weights copied into one anonymous map, and where each begins.
    struct Arena {
        map: Arc<memmap2::Mmap>,
        weights: Vec<KQuantWeight>,
        at: Vec<usize>,
        /// Weights per step; a step's choice moves on through the rest.
        steps: Vec<Vec<usize>>,
    }

    const EXPERTS: usize = 8;

    fn arena(f: &GgufFile, memory: impl FnOnce(usize) -> memmap2::MmapMut) -> Arena {
        const MOST: usize = 2 << 30;
        let mut groups: std::collections::BTreeMap<usize, Vec<(Kind, usize, usize, Blocks)>> = std::collections::BTreeMap::new();
        let experts = f.tensors.iter().any(|t| t.name.contains("_exps."));
        let layers = f.tensors.iter().filter(|t| t.name.contains(if experts { "gate_exps." } else { "ffn_gate." })).count().max(1);
        let mut per = usize::MAX;
        for t in f.tensors.iter().filter(|t| t.name.starts_with("blk.") && t.dims.len() == if experts { 3 } else { 2 } && (!experts || t.name.contains("_exps."))) {
            let Some(kind) = Kind::of(t.dtype) else { continue };
            let blk: usize = t.name.split('.').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            let (inp, out) = (t.dims[0] as usize, t.dims[1] as usize);
            let n = if experts { t.dims[2] as usize } else { 1 };
            let bytes = inp * out / kind.block() * kind.block_bytes();
            let all = f.tensor_mapped(&t.name).expect("mapped");
            per = per.min(n);
            for e in 0..n {
                // Weights that do not fit: the first experts of every layer.
                if experts && (e + 1) * bytes * 3 * layers > MOST {
                    per = per.min(e);
                    break;
                }
                groups.entry(blk * 4096 + e).or_default().push((kind, inp, out, all.slice(e * bytes..(e + 1) * bytes)));
            }
        }
        let size: usize = groups.values().flatten().map(|g| g.3.len().next_multiple_of(4096)).sum();
        let mut map = memory(size);
        let (mut off, mut meta) = (0, Vec::new());
        let mut of: std::collections::BTreeMap<usize, Vec<Vec<usize>>> = std::collections::BTreeMap::new();
        for (key, g) in groups {
            let mut ids = Vec::new();
            for (kind, inp, out, b) in g {
                map[off..off + b.len()].copy_from_slice(&b);
                b.release_resident();
                ids.push(meta.len());
                meta.push((kind, inp, out, off..off + b.len()));
                off += b.len().next_multiple_of(4096);
            }
            of.entry(key / 4096).or_default().push(ids);
        }
        let map = Arc::new(map.make_read_only().expect("read only"));
        let at = meta.iter().map(|m| m.3.start).collect();
        let weights = meta.into_iter().map(|(k, inp, out, r)| KQuantWeight::new(k, out, inp, Blocks::Mapped(Arc::clone(&map), r)).expect("blocks")).collect();
        let steps = if experts {
            (0..per / EXPERTS).map(|s| of.values().flat_map(|l| l[s * EXPERTS..(s + 1) * EXPERTS].iter().flatten().copied()).collect()).collect()
        } else {
            vec![of.into_values().flatten().flatten().collect()]
        };
        Arena { map, weights, at, steps }
    }

    fn random(n: usize) -> Vec<f32> {
        let mut s = 0x9e37_79b9u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    // -------------------------------------------------------------- measuring

    /// Processor seconds this process and all processes used.
    fn used() -> (f64, f64) {
        let sum = |s: &str, r: std::ops::Range<usize>| s.split_whitespace().skip(r.start).take(r.len()).filter_map(|v| v.parse::<f64>().ok()).sum::<f64>() / 100.0;
        let own = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let all = std::fs::read_to_string("/proc/stat").unwrap_or_default();
        let line = all.lines().next().unwrap_or("");
        // user nice system, then irq softirq; guest is inside user.
        (sum(own.rsplit(") ").next().unwrap_or(""), 11..13), sum(line, 1..4) + sum(line, 6..8))
    }

    /// A device's step: runs the `i`-th one and says how many bytes of
    /// weights it read.
    type Step<'a> = Box<dyn Fn(usize) -> usize + Send + Sync + 'a>;

    /// GB/s of weights of every step function in `run`, all at once for
    /// `secs`, and the cores other programs used.
    fn together(run: &[&Step<'_>], secs: f64) -> (Vec<f64>, f64) {
        let (stop, start) = (AtomicBool::new(false), Barrier::new(run.len() + 1));
        std::thread::scope(|s| {
            let hs: Vec<_> = run
                .iter()
                .map(|step| {
                    let (stop, start) = (&stop, &start);
                    s.spawn(move || {
                        step(0);
                        start.wait();
                        let (t, mut bytes, mut i) = (Instant::now(), 0, 0);
                        while !stop.load(Ordering::Relaxed) {
                            bytes += step(i);
                            i += 1;
                        }
                        bytes as f64 / t.elapsed().as_secs_f64() / 1e9
                    })
                })
                .collect();
            start.wait();
            let (t, before) = (Instant::now(), used());
            std::thread::sleep(Duration::from_secs_f64(secs));
            let after = used();
            let wall = t.elapsed().as_secs_f64();
            stop.store(true, Ordering::Relaxed);
            let others = ((after.1 - before.1) - (after.0 - before.0)) / wall;
            (hs.into_iter().map(|h| h.join().expect("a device")).collect(), others.max(0.0))
        })
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    }

    /// One attention step as tensor ops, `m` queries over `LEN` cached
    /// positions on each device alone
    /// (ms, medians).
    fn attention(pool: &rayon::ThreadPool, card: Option<&burn::tensor::Device>, rounds: usize, patience: f64) {
        use burn::tensor::{Tensor, activation::softmax};
        const LEN: usize = 4096;
        println!("\nAttention, 12 heads of 128 over {LEN} positions, floats, 8 layers in a row (ms, medians)");
        let mut devices = vec![("host 8", mummu::backend::cpu_device()), ("igpu", mummu::backend::integrated_gpu_device())];
        devices.extend(card.map(|c| ("card", c.clone())));
        let mut patience = Duration::from_secs_f64(patience);
        for m in [1usize, 512] {
            let run = |d: &burn::tensor::Device| {
                let float = mummu::backend::float_dtype(d);
                let kv: Vec<_> = (0..8).map(|i| (Tensor::<3>::ones([12, LEN, 128], (d, float)) * i as f32, Tensor::<3>::ones([12, LEN, 128], (d, float)))).collect();
                let q = Tensor::<3>::ones([12, m, 128], (d, float));
                move || {
                    let mut q = q.clone();
                    for (k, v) in &kv {
                        q = softmax(q.matmul(k.clone().swap_dims(1, 2)) * 0.01, 2).matmul(v.clone());
                    }
                    // Weights that add up to one over values of one.
                    let (sum, want) = (q.mean().into_data().convert::<f32>().try_into_vec::<f32>().expect("a float")[0], 1.0);
                    assert!((sum - want).abs() < 0.05, "attention answered {sum}, not {want}");
                }
            };
            let steps: Vec<_> = devices.iter().map(|(n, d)| (*n, run(d))).collect();
            let timed = |f: &dyn Fn()| {
                let s = Instant::now();
                f();
                s.elapsed().as_secs_f64() * 1e3
            };
            for (i, (name, f)) in steps.iter().enumerate() {
                let mut t = Vec::new();
                for r in 0..=rounds {
                    quiet(&mut patience);
                    let ms = if i == 0 { pool.install(|| timed(f)) } else { timed(f) };
                    if r > 0 {
                        t.push(ms);
                    }
                }
                println!("  m={m}, {name}: {:.2}", median(t));
            }
        }
    }

    /// Most cores other programs may use during a sample.
    const QUIET: f64 = 3.0;

    /// Waits for other programs to leave the machine alone. `false`: they
    /// did not within `patience`, which is used up by waiting.
    fn quiet(patience: &mut Duration) -> bool {
        loop {
            let (t, before) = (Instant::now(), used());
            std::thread::sleep(Duration::from_millis(120));
            let after = used();
            if ((after.1 - before.1) - (after.0 - before.0)) / t.elapsed().as_secs_f64() < QUIET {
                return true;
            }
            if patience.is_zero() {
                return false;
            }
            *patience = patience.saturating_sub(t.elapsed());
        }
    }

    /// Every arm in turn, `rounds` times over, each sample taken in a quiet
    /// moment and again if it did not stay one; medians of the quieter half.
    fn race(title: &str, arms: &[(String, Vec<&Step<'_>>)], secs: f64, rounds: usize, patience: f64) {
        println!("\n{title}\n{:<34} {:>28}  {:>7}  {:>6}", "arm", "GB/s of weights, each", "sum", "other cores");
        let mut seen: Vec<Vec<(Vec<f64>, f64)>> = arms.iter().map(|_| Vec::new()).collect();
        let mut patience = Duration::from_secs_f64(patience);
        for _ in 0..rounds {
            for (a, s) in arms.iter().zip(&mut seen) {
                let mut best = (Vec::new(), f64::MAX);
                for _ in 0..8 {
                    quiet(&mut patience);
                    let got = together(&a.1, secs);
                    if got.1 < best.1 {
                        best = got;
                    }
                    if best.1 < QUIET || patience.is_zero() {
                        break;
                    }
                }
                s.push(best);
            }
        }
        for ((name, _), mut s) in arms.iter().zip(seen) {
            s.sort_by(|a, b| a.1.total_cmp(&b.1));
            s.truncate(rounds.div_ceil(2));
            let each: Vec<f64> = (0..s[0].0.len()).map(|i| median(s.iter().map(|r| r.0[i]).collect())).collect();
            let sums = median(s.iter().map(|r| r.0.iter().sum()).collect());
            let cells = each.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" + ");
            println!("{name:<34} {cells:>28}  {sums:>7.1}  {:>6.1}", median(s.iter().map(|r| r.1).collect()));
        }
    }

    /// What a hand-off costs: the median submission of `ds` and its wait,
    /// asleep and spinning.
    fn hand_off(ig: &Igpu, ds: &[Dispatch], what: &str) {
        let mut patience = Duration::from_secs(20);
        quiet(&mut patience);
        let time = |spin: bool| {
            median((0..300).map(|_| {
                let t = Instant::now();
                ig.submit(ds);
                ig.wait(spin);
                t.elapsed().as_secs_f64() * 1e6
            }).collect())
        };
        println!("hand-off, {what}: {:.0} us asleep, {:.0} us spinning", time(false), time(true));
    }

    /// Host memory as a buffer of a device of its own: does it take it, and
    /// what does every submission of that device cost from then on?
    fn imports(f: &GgufFile) {
        let Blocks::Mapped(file, _) = f.tensor_mapped(&f.tensors[0].name).expect("mapped") else { return };
        let anon = memmap2::MmapMut::map_anon(1 << 29).expect("memory").make_read_only().expect("read only");
        // The driver takes only memory this process may write.
        // SAFETY: a private anonymous map of ours; nothing writes to it.
        unsafe { libc::mprotect(anon.as_ptr().cast_mut().cast(), anon.len(), libc::PROT_READ | libc::PROT_WRITE) };
        for (what, map) in [("the mapped file", &*file), ("512 MiB of anonymous host memory", &anon)] {
            let Some(ig) = Igpu::new() else { return };
            match ig.import(map) {
                Ok(b) => {
                    hand_off(&ig, &[], &format!("{what} imported"));
                    drop(b);
                }
                Err(e) => println!("{what} as a buffer: NO ({e})"),
            }
            let _ = ig.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    pub fn main() {
        let a: Vec<String> = std::env::args().collect();
        let opt = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)?.parse().ok()).unwrap_or(d);
        let (rows, secs, rounds) = (opt("--rows", 64.0) as usize, opt("--secs", 0.5), opt("--rounds", 9.0) as usize);
        let only = a.iter().position(|x| x == "--only").and_then(|i| a.get(i + 1));
        let part = |p: &str| only.is_none_or(|o| o == p);
        let patience = opt("--patience", 240.0);
        let f = GgufFile::open(std::path::Path::new(&a[1])).expect("gguf");
        let Some(ig) = Igpu::new() else {
            println!("no integrated GPU");
            return;
        };
        println!("integrated GPU: {}", ig.name);
        hand_off(&ig, &[], "nothing");
        imports(&f);
        let mut shared = None;
        let ar = arena(&f, |size| match ig.shared(size) {
            Ok((b, map)) => {
                shared = Some(b);
                map
            }
            Err(e) => {
                println!("memory shared with the host: NO ({e})");
                memmap2::MmapMut::map_anon(size).expect("memory")
            }
        });
        let step_bytes = |s: &[usize]| s.iter().map(|&i| ar.weights[i].bytes()).sum::<usize>();
        println!("{}: {} weights, {:.2} GB in {} steps of {:.0} MB", a[1], ar.weights.len(), ar.map.len() as f64 / 1e9, ar.steps.len(), step_bytes(&ar.steps[0]) as f64 / 1e6);

        let widest = ar.weights.iter().map(|w| w.inp).max().unwrap_or(0);
        let tallest = ar.weights.iter().map(|w| w.out).max().unwrap_or(0);
        let x = random(widest * rows);

        // Host: the first 8 and the first 16 cores, a decode team each.
        let pool = |n: usize| mummu::backend::pinned_pool((0..n).collect(), n).expect("pool");
        let pools = [pool(8), pool(16)];
        // A prompt's products take long: a step is a few of them in turn.
        const FEW: usize = 6;
        let products: Vec<usize> = ar.steps[0].clone();
        let few = |i: usize| (i * FEW..(i + 1) * FEW).map(|j| products[j % products.len()]);
        let prompt = |p: usize, m: usize, way: usize| -> Step<'_> {
            let (pool, ar, x, few) = (&pools[p], &ar, &x, &few);
            Box::new(move |i| {
                pool.install(|| {
                    few(i)
                        .map(|w| {
                            let w = &ar.weights[w];
                            let x = &x[..w.inp * m];
                            std::hint::black_box(match way {
                                0 => w.matmul(x, m),
                                1 => w.matmul_gemm(x, m).unwrap_or_default(),
                                _ => w.matmul_dequant(x, m),
                            });
                            w.bytes() * m
                        })
                        .sum()
                })
            })
        };
        let host = |p: &'static str| -> Step<'_> {
            let pool = &pools[usize::from(p == "16")];
            let (ar, x) = (&ar, &x);
            Box::new(move |i| {
                let s = &ar.steps[i % ar.steps.len()];
                pool.install(|| {
                    mummu::flex::team::scoped(|| {
                        for &w in s {
                            let w = &ar.weights[w];
                            std::hint::black_box(w.matmul(&x[..w.inp], 1));
                        }
                    });
                });
                step_bytes(s)
            })
        };
        let host_read = |p: usize| -> Step<'_> {
            use rayon::prelude::*;
            let (pool, map) = (&pools[p], &ar.map);
            Box::new(move |_| {
                pool.install(|| {
                    map.par_chunks(1 << 20).for_each(|c| {
                        // SAFETY: any bytes are valid u64s.
                        let (_, v, _) = unsafe { c.align_to::<u64>() };
                        std::hint::black_box(v.iter().fold(0u64, |a, b| a ^ b));
                    });
                });
                map.len()
            })
        };
        let (h8, h16) = (host("8"), host("16"));
        let (r8, r16) = (host_read(0), host_read(1));
        // The card.
        #[cfg(feature = "cuda")]
        let card_dev = mummu::backend::gpu_candidates().iter().any(|c| c.name == "cuda").then(mummu::backend::cuda_device).filter(|_| opt("--card", 1.0) > 0.0);
        #[cfg(not(feature = "cuda"))]
        let card_dev: Option<burn::tensor::Device> = None;
        let card_at = |dev: &burn::tensor::Device, m: usize| -> Step<'static> {
            use burn::tensor::{Tensor, TensorData};
            use mummu::nn::kquant_gpu::GpuWeight;
            // One step's weights are enough: the card has no cache to hide in.
            let ws: Vec<GpuWeight> = ar.steps[0].iter().map(|&w| GpuWeight::upload(&ar.weights[w], dev)).collect();
            let xs: std::collections::HashMap<usize, Tensor<2>> =
                ar.steps[0].iter().map(|&w| ar.weights[w].inp).map(|n| (n, Tensor::from_data(TensorData::new(x[..n * m].to_vec(), [m, n]), dev))).collect();
            let inps: Vec<usize> = ar.steps[0].iter().map(|&w| ar.weights[w].inp).collect();
            let bytes = step_bytes(&ar.steps[0]) * m;
            Box::new(move |_| {
                let mut last = None;
                for (w, n) in ws.iter().zip(&inps) {
                    last = Some(if m == 1 { w.gemv(xs[n].clone()) } else { w.dequantized(xs[n].clone()) });
                    if m > 1 {
                        // Launched ahead, every product's float weights would
                        // be on the card at once.
                        let _ = last.take().map(|y| y.sum().into_data());
                    }
                }
                let _ = last.map(Tensor::into_data);
                bytes
            })
        };

        let own = |usage| ig.buffer(&ar.map, usage | wgpu::BufferUsages::STORAGE);
        let mut memories = vec![("its own memory", own(wgpu::BufferUsages::empty())), ("host-visible memory", own(wgpu::BufferUsages::MAP_READ))];
        if let Some(b) = shared {
            memories.insert(0, ("the host's memory", b));
        }

        let y = ig.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (tallest * rows * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let store = wgpu::BufferUsages::STORAGE;
        let mut acted = std::collections::HashMap::new();
        for w in &ar.weights {
            for (m, t) in [(1, 1), (rows, 4), (rows, 8)] {
                acted.entry((w.kind, w.inp, t)).or_insert_with(|| {
                    let a = acts(w.kind, &x[..w.inp * m], m, w.inp, t);
                    let raw = |p: *const u8, n: usize| ig.buffer(unsafe { std::slice::from_raw_parts(p, n * 4) }, store);
                    [raw(a.q.as_ptr().cast(), a.q.len()), raw(a.s.as_ptr().cast(), a.s.len()), raw(a.d.as_ptr().cast(), a.d.len())]
                });
            }
        }
        let product = |mem: &wgpu::Buffer, i: usize, m: usize, t: usize, part: std::ops::Range<usize>| -> Dispatch {
            let w = &ar.weights[i];
            let pipe = ig.kinds[&(w.kind, t)].clone();
            let row = w.inp / w.kind.block() * w.kind.block_bytes();
            let p: Vec<u8> = [ar.at[i] + part.start * row, row, w.inp / w.kind.block(), part.len()].iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
            let u = ig.buffer(&p, wgpu::BufferUsages::UNIFORM);
            let [q, s, d] = &acted[&(w.kind, w.inp, t)];
            let mut bufs = vec![(0, mem), (1, q), (3, d), (4, &y), (5, &u)];
            if w.kind != Kind::Q80 {
                bufs.push((2, s));
            }
            let group = ig.bind(&pipe, &bufs);
            Dispatch { group, pipe, size: [part.len().div_ceil(64) as u32, (m / t) as u32] }
        };
        let whole = |mem: &wgpu::Buffer| -> Vec<Vec<Dispatch>> { ar.steps.iter().map(|s| s.iter().map(|&i| product(mem, i, 1, 1, 0..ar.weights[i].out)).collect()).collect() };

        // The same answers as the host's?
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80] {
            let Some(i) = ar.weights.iter().position(|w| w.kind == kind) else { continue };
            for (m, t) in [(1, 1), (rows, 4), (rows, 8)] {
                let w = &ar.weights[i];
                ig.run(&[product(&memories[0].1, i, m, t, 0..w.out)]);
                y.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                ig.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
                let got: Vec<f32> = y.slice(..).get_mapped_range().expect("mapped").chunks_exact(4).take(w.out * m).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                y.unmap();
                let want = w.matmul(&x[..w.inp * m], m);
                let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let off = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs())) / peak;
                println!("{kind:?} [{} x {}] m={m}, {t} at a time: off the host's by {off:.1e} of the peak", w.out, w.inp);
                assert!(off < 1e-3, "the integrated GPU's kernel is wrong");
            }
        }

        let streams = |mem: &wgpu::Buffer| -> Step<'_> {
            let u = ig.buffer(&[0u8; 16], wgpu::BufferUsages::UNIFORM);
            const PIECE: usize = 256 << 20;
            let ds: Vec<Dispatch> = (0..(ar.map.len() / PIECE).max(1))
                .map(|i| {
                    let p: Vec<u8> = [i * PIECE / 16, 0, 0, 0].iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
                    drop(ig.buffer(&p, wgpu::BufferUsages::UNIFORM));
                    let u = ig.buffer(&p, wgpu::BufferUsages::UNIFORM);
                    Dispatch { pipe: ig.read.clone(), group: ig.bind(&ig.read, &[(0, mem), (4, &y), (5, &u)]), size: [(PIECE.min(ar.map.len()) >> 16) as u32, 1] }
                })
                .collect();
            drop(u);
            let n = ds.len() * PIECE.min(ar.map.len()) >> 16 << 16;
            let ig = &ig;
            Box::new(move |_| {
                ig.run(&ds);
                n
            })
        };
        let igpu = |mem: &wgpu::Buffer| -> Step<'_> {
            let ds = whole(mem);
            let (ig, ar) = (&ig, &ar);
            Box::new(move |i| {
                let i = i % ds.len();
                ig.run(&ds[i]);
                step_bytes(&ar.steps[i])
            })
        };
        let igpu_prompt = |t: usize| -> Step<'_> {
            let ds: std::collections::HashMap<usize, Dispatch> = products.iter().map(|&w| (w, product(&memories[0].1, w, rows, t, 0..ar.weights[w].out))).collect();
            let (ig, ar, few) = (&ig, &ar, &few);
            Box::new(move |i| {
                few(i)
                    .map(|w| {
                        ig.run(std::slice::from_ref(&ds[&w]));
                        ar.weights[w].bytes() * rows
                    })
                    .sum()
            })
        };

        hand_off(&ig, &[], "nothing, all buffers there");
        let small = ar.steps[0].iter().copied().min_by_key(|&i| ar.weights[i].bytes()).expect("a weight");
        for m in &memories {
            hand_off(&ig, &[product(&m.1, small, 1, 1, 0..64)], &format!("64 rows, {}", m.0));
        }

        let reads: Vec<Step<'_>> = memories.iter().map(|m| streams(&m.1)).collect();
        let mut arms: Vec<(String, Vec<&Step<'_>>)> = vec![("host 8, reading only".into(), vec![&r8]), ("host 16, reading only".into(), vec![&r16])];
        arms.extend(memories.iter().zip(&reads).map(|(m, r)| (format!("igpu, {}", m.0), vec![r])));
        arms.push(("host 8 + igpu".into(), vec![&r8, &reads[0]]));
        arms.push(("host 16 + igpu".into(), vec![&r16, &reads[0]]));
        if part("read") { race("Reading memory, nothing computed", &arms, secs, rounds, patience); }

        let vs: Vec<Step<'_>> = memories.iter().map(|m| igpu(&m.1)).collect();
        let card1 = card_dev.as_ref().map(|d| card_at(d, 1));
        let mut arms: Vec<(String, Vec<&Step<'_>>)> = vec![("host 8".into(), vec![&h8]), ("host 16".into(), vec![&h16])];
        arms.extend(memories.iter().zip(&vs).map(|(m, r)| (format!("igpu, {}", m.0), vec![r])));
        arms.push(("host 8 + igpu".into(), vec![&h8, &vs[0]]));
        arms.push(("host 16 + igpu".into(), vec![&h16, &vs[0]]));
        if let Some(c) = &card1 {
            arms.push(("card".into(), vec![c]));
            arms.push(("host 8 + card".into(), vec![&h8, c]));
            arms.push(("igpu + card".into(), vec![&vs[0], c]));
            arms.push(("host 8 + igpu + card".into(), vec![&h8, &vs[0], c]));
        }
        if part("token") { race("Generation: one token's products (GEMV)", &arms, secs, rounds, patience); }

        // One step shared: the integrated GPU takes the first rows of every
        // product, a hand-off per product, as a layer's own halves wait for
        // each other.
        for (label, pool) in [("host 8", &pools[0]), ("host 16", &pools[1])].into_iter().filter(|_| part("share")) {
            println!("\nOne token's step, {label}, a share of every {} on the integrated GPU (ms, medians)", if ar.steps.len() > 1 { "layer's experts" } else { "product's rows" });
            let step = &ar.steps[0];
            // Experts: whole ones, one hand-off a layer; else rows, one a product.
            let unit = if ar.steps.len() > 1 { EXPERTS * 3 } else { 1 };
            let shares: &[f64] = &[0.0, 0.125, 0.25, 0.375, 0.5];
            let plans: Vec<Vec<(Vec<Dispatch>, Vec<KQuantWeight>)>> = shares
                .iter()
                .map(|&share| {
                    step.chunks(unit)
                        .map(|c| {
                            if unit > 1 {
                                let n = (EXPERTS as f64 * share).round() as usize * 3;
                                (c[..n].iter().map(|&i| product(&memories[0].1, i, 1, 1, 0..ar.weights[i].out)).collect(), c[n..].iter().map(|&i| ar.weights[i].clone()).collect())
                            } else {
                                let w = &ar.weights[c[0]];
                                let n = ((w.out as f64 * share / 64.0).round() as usize * 64).min(w.out);
                                (if n == 0 { vec![] } else { vec![product(&memories[0].1, c[0], 1, 1, 0..n)] }, vec![w.split_rows(n..w.out)])
                            }
                        })
                        .collect()
                })
                .collect();
            let mut took = vec![Vec::new(); shares.len()];
            let mut patience = Duration::from_secs_f64(patience / 4.0);
            // The order turns: whichever share comes first meets cores that
            // slept through [`quiet`], and always the same one would pay it.
            for r in 0..rounds * 4 {
                quiet(&mut patience);
                for at in 0..shares.len() {
                    let at = (at + r) % shares.len();
                    let (p, t) = (&plans[at], &mut took[at]);
                    pool.install(|| {
                        mummu::flex::team::scoped(|| {
                            let s = Instant::now();
                            for (there, here) in p {
                                let sent = !there.is_empty();
                                if sent {
                                    ig.submit(there);
                                }
                                for w in here.iter().filter(|w| w.out > 0) {
                                    std::hint::black_box(w.matmul(&x[..w.inp], 1));
                                }
                                if sent {
                                    ig.wait(true);
                                }
                            }
                            t.push(s.elapsed().as_secs_f64() * 1e3);
                        });
                    });
                }
            }
            // Against the host alone in the same round: other programs come
            // and go between rounds.
            for (s, t) in shares.iter().zip(&took) {
                let mut of: Vec<f64> = t.iter().zip(&took[0]).map(|(t, alone)| t / alone).collect();
                of.sort_by(f64::total_cmp);
                let at = |q: f64| of[((of.len() - 1) as f64 * q).round() as usize];
                println!("  share {s:.3}: {:.2}, of the host alone in its round {:.2} ({:.2} to {:.2}, middle half)", median(t.clone()), at(0.5), at(0.25), at(0.75));
            }
        }

        if part("attention") {
            attention(&pools[0], card_dev.as_ref(), rounds, patience);
        }
        if !part("prompt") && !part("shared") {
            return;
        }
        let ways: Vec<Step<'_>> = (0..3).map(|w| prompt(0, rows, w)).collect();
        let wide: Vec<Step<'_>> = (0..3).map(|w| prompt(1, rows, w)).collect();
        let vm = [igpu_prompt(4), igpu_prompt(8)];
        let cardm = card_dev.as_ref().map(|d| card_at(d, rows));
        let mut arms: Vec<(String, Vec<&Step<'_>>)> = Vec::new();
        for (n, w) in [("host 8", &ways), ("host 16", &wide)] {
            for (how, s) in ["row by row", "panels", "floats"].iter().zip(w) {
                arms.push((format!("{n}, {how}"), vec![s]));
            }
        }
        for (t, v) in [4, 8].iter().zip(&vm) {
            arms.push((format!("igpu, {t} at a time"), vec![v]));
            arms.push((format!("host 8, panels + igpu, {t}"), vec![&ways[1], v]));
            arms.push((format!("host 16, panels + igpu, {t}"), vec![&wide[1], v]));
        }
        // Does a prompt there slow a token here? One reads little memory,
        // the other nothing but.
        let token = host("8");
        arms.push(("a token on host 8".into(), vec![&token]));
        arms.push(("a token on host 8 + igpu prompt".into(), vec![&token, &vm[1]]));
        if let Some(c) = &cardm {
            arms.push(("card".into(), vec![c]));
            arms.push(("host 8 + igpu + card".into(), vec![&ways[1], &vm[1], c]));
        }
        if part("prompt") { race(&format!("Prompt: {rows} rows a product (GEMM), weights counted once a row"), &arms, secs, rounds, patience); }

        // The library's own prompt products: the host's panels alone, and
        // what its race made of a GPU in the host's memory
        // (`MUMMU_AUTO=trace` prints each shape's).
        let flex = mummu::backend::cpu_device();
        let profile = std::sync::Arc::new(mummu::flex::switches::Profile::default());
        (mummu::flex::switches::int_prefill_knob(&profile).1)(1);
        (mummu::flex::switches::gpu_share_knob(&profile).1)(1);
        for (label, pool) in [("host 8", &pools[0]), ("host 16", &pools[1])] {
            let some = products.iter().take(if ar.steps.len() > 1 { EXPERTS * 3 } else { products.len() });
            let weights: Vec<&KQuantWeight> = some.map(|&i| &ar.weights[i]).collect();
            let sites: Vec<_> = weights
                .iter()
                .map(|w| {
                    let p = mummu::nn::kquant::param((*w).clone(), &flex, "bench");
                    mummu::nn::kquant::site(&p.id).expect("registered above")
                })
                .collect();
            // The same tensors around both.
            let tensor = |v: Vec<f32>, n: usize| burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(v, [rows, n]), &flex);
            let shared = || {
                mummu::flex::switches::scoped(Some(std::sync::Arc::clone(&profile)), || {
                    for (s, w) in sites.iter().zip(&weights) {
                        std::hint::black_box(s.forward(tensor(x[..w.inp * rows].to_vec(), w.inp)));
                    }
                });
            };
            let alone = || {
                for w in &weights {
                    let x = tensor(x[..w.inp * rows].to_vec(), w.inp).into_data().convert::<f32>().try_into_vec::<f32>().expect("floats");
                    std::hint::black_box(tensor(w.matmul_gemm(&x, rows).expect("a kernel"), w.out));
                }
            };
            let mut patience = Duration::from_secs_f64(patience / 2.0);
            let mut took = [Vec::new(), Vec::new()];
            quiet(&mut patience);
            pool.install(shared);
            for _ in 0..rounds {
                for (way, t) in [&alone as &(dyn Fn() + Sync), &shared].into_iter().zip(&mut took) {
                    quiet(&mut patience);
                    let s = Instant::now();
                    pool.install(way);
                    t.push(s.elapsed().as_secs_f64() * 1e3);
                }
            }
            let [alone, shared] = took.map(median);
            println!("\nEvery product of {rows} rows, {label}: {alone:.0} ms alone, {shared:.0} ms as raced");
        }
    }
}
