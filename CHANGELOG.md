# Changelog

All notable changes to `mali-llm` are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
