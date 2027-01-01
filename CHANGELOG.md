# Changelog

All notable changes to `mali-llm` are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Claude Code Web Frontend & Dynamic Local Model Picker (`web/` + `src/model_manager.{h,c}`)
- Added `src/model_manager.{h,c}` and `vk_ctx_reset_desc_pool()` in `src/vk_ctx.{h,c}` to dynamically discover all local `"MALI"` v1/v2/v3 checkpoints and switch models on demand while strictly keeping at most one model loaded in mobile RAM/GPU at a time.
- Upgraded `src/server.{h,c}` to a multi-threaded POSIX HTTP+SSE server with non-blocking `/health` & `/api/models` metadata snapshots (`<15 ms` during active streaming), `POST /api/models/select`, atomic `GET`/`PUT /api/chats` persistence (`.mali_chats.json`), transparent auto-switching inside `POST /api/chat` (`event: status` + `event: meta`), and static `web/` asset serving.
- Replaced the minimal embedded grid page with a zero-dependency Claude / Claude Code web reproduction (`web/index.html`, `web/app.css`, `web/app.js`):
  - Exact warm parchment light (`#FAF9F5` / `#F5F4EF` / `#F0EEE6`) and warm charcoal dark (`#262624` / `#1F1E1D` / `#30302E`) themes with terracotta `#C96442`/`#D97757` accents and dual editorial serif + UI sans typography.
  - Collapsible desktop sidebar (`260px` ↔ `52px` icon rail) and Android mobile slide-over drawer with chronological history grouping, real-time search, inline rename, duplicate, Markdown export, and delete.
  - Signature floating rounded composer with integrated **Local Model Picker** popover / mobile bottom sheet (live search, quantization/backend/size/perf details, GPU/CPU toggle, context length selector, unavailable model indicators, keyboard `↑↓ Enter Esc`, and per-conversation model persistence).
  - Rich chat UX: full GFM Markdown (syntax-highlighted code blocks with copy button, tables, nested lists, blockquotes, safe links, Unicode LaTeX math), clean collapsible `<think>` separation for both MiniCPM5 implicit-start and Qwen3 explicit tags, user message edit/re-branch, regenerate, mid-stream abort, real tok/s & KV reuse telemetry, and Android virtual keyboard (`visualViewport`) support.
- Updated `src/main.c` so `./mali-llm --serve` works with or without `-m`, automatically discovering and loading the first available local checkpoint.

### MiniCPM5-2B Integration (`"MALI" v3` + `"MTOK" v2` + Mali-G720 `SDOT` Decode/Prefill + CPU Reference)
- Added `src/model_minicpm5.{h,c}` supporting real `openbmb/MiniCPM5-2B` (`LlamaForCausalLM`, 42 layers, `D=2048`, `FFN=6144`, `16Q/2KV` GQA 8:1, `head_dim=128`, `rope_theta=5e6`, `vocab=130560`, untied `lm_head`, no QK-Norm) in `Q4_0`, `Q4_0+Q8_head`, and `Q8_0` quantizations, plus built-in 8-thread ARM64 CPU reference backend (`--cpu`).
- Added 14 Vulkan 1.3 Mali-G720 compute shaders:
  - `rope_kv.comp` (fused NeoX split-half RoPE without QK-Norm + FP16 KV append).
  - `attn_gqa_split8.comp` (GQA-8 shared FlashDecoding: 8 Q heads share 1 KV head in L1 across up to 32 splits; `19.7×` faster attention at 3,800 tokens).
  - `add_rmsnorm_q8.comp` and `swiglu_q8.comp` (fused residual add + RMSNorm / SwiGLU directly emitting block-major even/odd `Q8_0`, eliminating 85–127 dispatches & barriers per step).
  - `matvec_q4_sdot.comp`, `matvec_q4_sdot_wide.comp`, `matvec_q4_sdot_swiglu_wide.comp`, `matvec_q4_swiglu.comp`, `matmul_q4_fast.comp` (hardware `SDOT` decode + prefill using the exact integer `x_bias` identity, lifting `Q4_0` decode from `14.17 → 23.3–24.1 tok/s` and prefill from `132.5 → 151.7 tok/s`).
  - `matvec_q8.comp`, `matvec_q8_wide.comp`, `matvec_q8_swiglu.comp`, `matvec_q8_swiglu_wide.comp`, `matmul_q8.comp` (zero-unpack `SDOT` `Q8_0` decode at `15.9–16.2 tok/s` and prefill up to `161.4 tok/s`, with `cos=0.999754` / `KL=0.00557` / `5/5` top-5 match vs exact BF16).
- Extended `src/tokenizer.{h,c}` with backwards-compatible `"MTOK" v2` support: Unicode-aware MiniCPM5/Llama-3 pre-tokenizer (`\p{N}{1,3}` digit grouping + exact 7-branch regex, 100% token-ID match across 13 suites / 866 tokens) and official MiniCPM5 ChatML formatting (`<s>`, assistant `<think>\n` prompt).
- Added `packer/pack_minicpm5.py` zero-dependency safetensors → `"MALI" v3` + `"MTOK" v2` converter with exact shape/finiteness/size/CRC32 validation (`--quant q4_0|q4_0_q8head|q8_0`, `--verify`).
- Updated `src/main.c` and `src/server.c` with `"MALI" v3` auto-dispatch, `--cpu`, `-i/--interactive` multi-turn terminal chat, `--system`, `--repeat-penalty`, and MiniCPM5 `<think>` rendering in the embedded UI.
- Added [docs/minicpm5-spec.md](docs/minicpm5-spec.md) and verified zero regression on `Qwen3-4B`, `bench_q4`, and strict `-Werror` builds.

### Phase 2 — Qwen4-35B-A3B Foundation (Stage 2.5 Verified; Real Checkpoint Pending Stage 2.6)
- Added 8 Phase 2 Vulkan 1.3 GLSL compute shaders (`deltanet.comp`, `qsa_rope.comp`, `qsa_index.comp`, `qsa_attn.comp`, `hc_residual.comp`, `moe_route.comp`, `matvec_q4_off.comp`, `q4_dense_mv.comp`).
- Added UFS 4.1 `O_DIRECT` dual-pool streamers:
  - `src/engram_stream.{h,c}`: `"MENG" v1` async 4-thread `O_DIRECT` reader + CPU `IQ4_NL` dequant overlapped behind Layers 0–1 (`1.59 ms` on Xiaomi 15T).
  - `src/expert_cache.{h,c}`: multi-slab (`<= 1700 MB/slab`) GPU unified-memory LRU expert cache, 4-thread parallel `O_DIRECT` miss workers (`2.35 GB/s` under 302-eviction thrash, `bad_words=0`), and `qwen4_hot_experts.bin` warm-start persistence.
- Added `src/model_qwen4.{h,c}` (`"MALI" v2` hybrid DeltaNet + QSA + 4-branch HC + MoE + Layer-2 Engram) with DeltaNet-safe turn-boundary state snapshotting (`qwen4_snapshot_state` / `qwen4_restore_snapshot`).
- Added shared `src/sampler.{h,c}` with `--min-p` and `--presence-penalty` anti-loop controls.
- Added `packer/pack_qwen4.py` pure-Python + NumPy GGUF v2/v3 parser (`--inspect`, `--dry-run`, `--from-gguf`, `--delete-source`), `MTOK v1` exporter, and lossless GGML `Q4_0` → MALI split repacker.
- Added `"MALI" v1`/`v2` magic-header auto-dispatch in `src/main.c` and conditional MoE telemetry (`expert_hit_rate`, `cache_mb`) in `/health` and the embedded grid UI.
- Verified 4-layer synthetic Qwen4 parity (`cos_sim = 0.999975–0.999994`, `nans=0`, 10/10 exact top-1, bit-exact DeltaNet snapshot replay) and zero regression on real `Qwen3-4B`.

### Phase 1.5 + SDOT, FlashDecoding, Prefix Cache & Polish (Verified on Real `Qwen/Qwen3-4B`)
- Added hardware INT8 `SDOT` (`dotPacked4x8EXT`) batched prefill (`quantize_q8.comp` + `matmul_q4.comp`), reaching `88.0–92.8 tok/s` cold prefill (`537.1 GFLOP/s` at `T=64`) and supporting batched tails down to `T >= 2`.
- Added GQA-shared FlashDecoding (`attn_gqa_split.comp` + `attn_gqa_reduce.comp`), cutting 210-token attention latency `4.0×` (`8.54 → 2.15 ms`).
- Added `HOST_CACHED` readback buffers (`vk_buf_create_cached`), cutting CPU logit sampling `30.3×` (`21.804 → 0.720 ms`).
- Added fused `add_rmsnorm.comp`, fused `qknorm_rope.comp`, and split-K=4 `matvec_q4_wide.comp`, cutting total decode latency `1.94×` (`126.67 → 65.34 ms/tok`, `~15 tok/s` CLI).
- Added multi-turn KV prefix caching (`623.8 eff tok/s` CLI / `175.4 eff tok/s` live HTTP+SSE) and `POST /api/reset`.
- Added `VK_QUERY_TYPE_TIMESTAMP` per-stage GPU profiler (`--profile`).
- Fixed Qwen3 Layer 6 `<|im_start|>` FP16 outlier overflow (`gate * up ~ 7934`) via per-block dynamic scaling in Q4_0 matvec shaders.
- Added UTF-8 codepoint boundary buffering in SSE streaming (`src/server.c`), 70 ms/`requestAnimationFrame` DOM repaint batching, and safe inline/fenced markdown rendering in the embedded grid UI.

### Phase 1 — Initial Bare-Metal `Qwen3-4B` Engine
- Built zero-dependency C11 + Vulkan 1.3 compute core (`vk_ctx`, `ufs_stream`, `tokenizer`, `model_qwen3`, `server`, `main`, `bench_q4`).
- Built `"MALI" v1` + `"MTOK" v1` native safetensors packer (`packer/pack_qwen3.py`).
- Delivered CLI inference and POSIX TCP HTTP + SSE server with embedded grid UI on Xiaomi 15T (Mali-G720 MC7).
