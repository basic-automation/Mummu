# mummu-serve

A minimal HTTP server + single-page chat UI over [mummu](../mummu). axum on
a multi-threaded tokio runtime, one resident model per backend, streamed
completions over SSE (or a WebSocket, for proxies that cut long responses).

**It serves only mixtures of experts.** A dense model is refused by name wherever it comes from (the
catalog, the models folder, an Ollama import), and listed under `refused` in `/api/models`: it must
be converted to a mixture first. There is no dense path in mummu, and none may be added.

## Endpoints

| Method | Path          | What                                              |
| ------ | ------------- | ------------------------------------------------- |
| GET    | `/`           | the embedded chat UI                              |
| GET    | `/api/health` | device policy + GPU adapter inventory             |
| GET    | `/api/models` | the registry catalog with `installed` flags: `models` (chat), `retrieval`, `voice` |
| POST   | `/api/pull`   | `{"model": name}` — download, SSE progress frames |
| POST   | `/api/chat`   | messages + options — SSE `delta`/`done` frames    |
| POST   | `/api/unload` | drop the resident model (frees VRAM/RAM)          |
| POST   | `/v1/chat/completions` | OpenAI-compatible chat (streaming or buffered, `tools`, `response_format`) |
| GET    | `/v1/models`  | OpenAI-compatible model list                      |
| POST   | `/v1/embeddings` | OpenAI-compatible embeddings                   |
| POST   | `/v1/rerank`  | rerank documents against a query                  |

The OpenAI routes are served on this port **and** on the shim port below,
so switching the shim off removes only the ollama protocol — `/v1/...`
stays reachable on Mummu's own port either way.

## Ollama-compatible shim

A second listener (default `0.0.0.0:11435`, env `MUMMU_OLLAMA_ADDR`, `off`
disables the ollama protocol only — the OpenAI `/v1/...` routes stay on the
main port) speaks the Ollama HTTP protocol over the same engine, so Ollama
clients — open-webui, LangChain's Ollama integration, plain curl scripts —
can use mummu without knowing it isn't ollama. Both surfaces share the
resident model. Port 11435 (not 11434) so a real ollama on the same network
namespace can never collide.

Implemented: `GET /` ("Ollama is running"), `/api/version`, `/api/tags`
(installed catalog models), `/api/show`, `/api/ps`, `/api/chat` and
`/api/generate` (NDJSON streaming and non-stream, ollama option names incl.
`num_predict`), `/api/pull` (catalog names only), `DELETE /api/delete`.
Embeddings / create / copy / push answer with an explicit error. Model names
are mummu catalog names; a trailing `:latest` is accepted and stripped.

While a model load is in flight, a **non-streaming** chat/generate request
answers `503` immediately instead of waiting silently for the whole load
(an hour of zero bytes on a cold 27B looks exactly like a dead server);
streaming requests hold open and deliver frames once the model is up. The
`/api/tags` answer is cached for a few seconds and served stale while a
single background walk refreshes it, so tags stays fast even while a load
saturates the disk; a model's `size` is its weight file (the GGUF), not the
model directory (which also holds the multi-precision `.mummu` pack).

`POST /api/chat` body:

```json
{
  "model": "olmoe-1b-7b-0125-instruct-q4km",
  "messages": [{"role": "user", "content": "hi"}],
  "options": {"temperature": 0.7, "top_p": 0.9, "top_k": 64, "seed": 1, "max_tokens": 512}
}
```

Every option is optional; `temperature: 0` is exact greedy. Roles are
`system` / `user` / `assistant`; the family's byte-verified chat template
(ChatML for Qwen2/Qwen3/LFM2.5, Tulu for OLMoE) renders the prompt.

## Configuration

| Env                | Default        | What                                        |
| ------------------ | -------------- | ------------------------------------------- |
| `MUMMU_ADDR`       | `0.0.0.0:8095` | listen address (native API, UI, OpenAI `/v1/...`) |
| `MUMMU_OLLAMA_ADDR` | `0.0.0.0:11435` | ollama shim listen address; `off` disables the shim only |
| `MUMMU_OPENAI` | on | `off` removes the OpenAI `/v1/...` routes from both listeners; native API and shim stay |
| `MUMMU_MODELS_DIR` | `./models`     | model cache root (registry layout)          |
| `MUMMU_BACKEND`    | unset (auto)   | `cuda` \| `wgpu` \| `cpu`; auto = wgpu probe |
| `MUMMU_FORCE_CPU`  | unset          | `1` forces the CPU backend (wins over all)  |
| `MUMMU_QUANT`      | unset (off)    | starting quant policy `q8` \| `q4` for a GGUF's trunk |

Auto policy is mummu's runtime probe: GPU (wgpu — Vulkan/DX12/Metal, no CUDA
toolchain) when a hardware adapter is present, else CPU (burn-flex). The
`cuda` backend exists only in `--features cuda` builds and is never picked
automatically.

**Where a model runs.** There is nothing to set. A model starts on the preferred backend, and
`mummu::onboard::place` decides part by part (each trunk part, each expert) which device holds it and
at which precision, from what the card has free, what the parts cost on each device and which experts
the requests use. What does not fit stays on the host. It looks again after each request and while
idle, so a co-tenant that grows on the card pushes parts home and one that leaves gets them back.

**`.mummu` pack (P9 stage 3).** A GGUF can be
imported **once** into `<model dir>/pack`: every tensor — and every MoE
expert separately — at every level (`q4.bin`, `q8.bin`, `f16.bin`,
`f32.bin`, block-32 scales, burn's canonical quantized layout), so later
loads are a copy at whatever level placement picks, never a
re-quantization. Pre-import with `cargo run --release --example pack-import
-- <model.gguf> <model dir>/pack`. The import is atomic (temp dir + rename).

## Embedding

The crate is a library plus a thin binary. `src/main.rs` only translates the
environment into arguments; everything else lives in `src/lib.rs`, so another
process can host the same server:

```rust
// Bind and serve until ctrl-c — what the binary does.
mummu_serve::serve("0.0.0.0:8095", Some("0.0.0.0:11435")).await?;

// Or bind first, so you know the port before anything is served on it,
// and stop on your own trigger instead of a signal.
let api = mummu_serve::bind("127.0.0.1:0").await?;
let port = api.local_addr()?.port();
mummu_serve::serve_on(api, None, async { rx.await.ok(); }).await?;
```

`router()` and `ollama_router()` hand back the two axum `Router`s for a
caller that would rather mount them itself; `UI_HTML` is the chat page as
`GET /` serves it. Both surfaces share one process-wide model slot, so this
is embedding, not duplicating — a second `serve_on` in the same process would
contend for the same resident model.

[`mummu-app`](../mummu-app) is the in-tree consumer: a Tauri shell that runs
this server natively on the Windows host, where wgpu can see every local
adapter instead of the one CUDA device a WSL2 container exposes.

## Docker

Build from the **repo root** (the workspace is the context):

```
docker build -f crates/mummu-serve/Dockerfile -t mummu-serve:local .
docker run --gpus all -e MUMMU_BACKEND=cuda -p 8095:8095 -v mummu-models:/models mummu-serve:local
```

GPU-in-container facts (established empirically 2026-08-21, full trail in
the Dockerfile header):

- **Native Linux**: the nvidia container toolkit injects the real NVIDIA
  Vulkan ICD; auto mode uses the parity-validated wgpu stack. Leave
  `MUMMU_BACKEND` unset.
- **Docker Desktop / WSL2**: no NVIDIA Vulkan ICD reaches containers, and
  mesa's dzn (Vulkan-on-D3D12) computes garbage on ~GiB weight buffers —
  the only correct GPU path is `MUMMU_BACKEND=cuda` (libcuda is injected;
  kernels NVRTC-compile at runtime). Correct output verified byte-identical
  to the CPU backend under greedy decode; throughput is launch-latency-bound
  through GPU paravirtualization (≈ CPU parity at ≤1.5B f32), so small
  models may prefer `MUMMU_BACKEND=cpu`.
- With no adapter and no override the server falls back to CPU automatically
  — same binary; the startup log and `/api/health` report the live backend.
