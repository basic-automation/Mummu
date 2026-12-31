# Phase 8C — Architecture Shopping Audit (Generalized into Mummu v2)

Every model conversion in Phase 8C begins with **architecture shopping**: inspecting the source model's code/checkpoint tricks and generalizing useful mechanisms into universal Mummu `op_graph` primitives, `AttentionPolicy` toggles, or conversion-time folds so every model benefits and zero model-specific runtime code exists.

## Exp 8.8 — Small/Medium Causal LMs

| Family | Model-Specific Tricks Shopped | Universal Mummu v2 Generalization |
|---|---|---|
| **Gemma 2 / 3 / 4** | Sliding-window attention (SWA) + global cadence; logit soft-capping (`attn_logit_softcapping`, `final_logit_softcapping`); QK-norm; post-attn / post-FFN RMSNorm; GeGLU; $\sqrt{d}$ embed scale; Gemma 4 shared/borrowed KV (`shared_kv_layers=20`), dual head_dim (`key_length=512` vs `key_length_swa=256`), Per-Layer Embeddings (`per_layer_token_embd`), and LayerScale (`layer_output_scale`). | `AttentionPolicy` (`sliding_window`, `soft_cap`, `elide_soft_cap`, `kv_source_layer`); per-layer `Op::Attention { head_dim, window }`; $N$-D `Op::Lookup { ndim: 2 }` (`nn/ple.rs`); LayerScale & $\sqrt{d}$ folded at conversion into `down`/`o_proj` or `Op::Elementwise { Mul }`; AltUp in `nn/altup.rs`. |
| **LFM2.5 (350M, 1.2B)** | ShortConv depthwise 1D causal conv + gated in/out projections interleaved with GQA attention; SiLU/SwiGLU; `token_embd_norm`. | `nn/conv.rs` (`ShortConv`), `Op::Conv1d`, `Op::Elementwise { Mul }`, `Op::Activation { Silu }`. |
| **Qwen2.5 / Qwen3.5 (0.5B–2B)** | Gated DeltaNet (GDN linear recurrence); output-gated attention queries (`attn_gate`); partial RoPE (`dimension_count=64`) + YaRN; QK-norm; QKV bias (Qwen2.5). | `nn/gdn.rs` + `Op::Recurrence`; `GqaAttention::output_gate`; `nn/rope.rs` (`Stretch`/YaRN); `Op::Linear { bias }`. |

## Exp 8.9 — Large Dense & Coarse Native MoE Re-Splits

| Family | Model-Specific Tricks Shopped | Universal Mummu v2 Generalization |
|---|---|---|
| **OLMoE-1B-7B** | 64-expert top-8 native MoE + QK-norm. | Re-split via AESB into purely routed ragged $2^a/2^a+2^b$ experts (zero coarse fixed-width assumption). |
| **Qwen3.6-35B / Qwen3.8-27B / Qwen4-35B** | 256-expert top-8 + `_shexp` shared expert; GDN + full attention every 4th layer; M-RoPE (`dimension_sections`); QSA (`nn/qsa.rs`); Hyper-Connections (`nn/hyper.rs`); MTP (`nextn_predict_layers`). | `_shexp` absorbed into purely routed experts (no forced `ALWAYS`); QSA via `AttentionPolicy.qsa_enabled`; Hyper-Connections in `nn/hyper.rs`; self-drafting via $\mathcal{H}$ (`spec.rs`, `onboard/mtp.rs`). |
| **Ternary Bonsai 2 27B (`PQ2_0`)** | Normalized Sylvester Walsh-Hadamard rotation (`prism.hadamard.block_size=1024`, explicit sign vector, `gdn_v_grouped=1` value-head grouped Hadamard) + 2-bit ternary quantization (`ggml_type=142`). | Universal Hadamard (`convert/hadamard.rs` + `nn/hadamard.rs`, formally proved in `mummu-prove/proofs/33-v2/V2/Hadamard.lean`) + `Precision::Q2` in `mummu-format`. |

## Exp 8.10 & 8.11 — Retrieval, Audio & Vision/OCR

| Family | Model-Specific Tricks Shopped | Universal Mummu v2 Generalization |
|---|---|---|
| **MiniLM / Harrier / Qwen3-Reranker** | Bidirectional unmasked attention; LayerNorm (mean+bias); CLS/mean/last-token pooling; cross-encoder scoring head. | `Op::Attention { causal: false }`; `Op::Norm { kind: Layer }`; generalized `SubMoE` encoder/head graph. |
| **Kokoro / Whisper** | Kokoro duration predictor + LSTM + AdaIN style modulation + Snake activation + iSTFT vocoder silence skipping; Whisper mel front-end + encoder-decoder cross-attention. | `Op::Norm { kind: AdaIn }`, `ActivationKind::Snake`, `nn/conv_moe.rs`, `nn/lstm.rs`, `nn/stft.rs`, `audio/source.rs` (parallel vocoder excitation), unified `decode.rs` (Whisper folded in). |
| **35B / DeepSeek-OCR Vision Towers** | 2D M-RoPE + Conv patch embed + spatial patch merger; zero dense exemptions. | `RouteRate::Patch`, `Op::Conv1d`/`Reshape`, full AESB conversion into ragged experts (zero dense exemptions). |
