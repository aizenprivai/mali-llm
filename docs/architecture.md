# Architecture & Binary Format Specification

## 1. Engine Layering

`mali-llm` keeps GPU, storage, tokenization, sampling, and HTTP serving strictly decoupled from model-specific forward passes:

| Module | Responsibility |
| :--- | :--- |
| `src/vk_ctx.{h,c}` | Vulkan 1.3 compute instance/device/queue setup, unified-memory buffer allocation (`vk_buf_create` coherent + `vk_buf_create_cached` `HOST_CACHED`), SPIR-V pipeline creation, descriptor sets, single-command-buffer recording, `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` barriers, and `VK_QUERY_TYPE_TIMESTAMP` pools. |
| `src/ufs_stream.{h,c}` | 4 KB-aligned `O_DIRECT` `pread()` file I/O with graceful non-`O_DIRECT` fallback and automatic bounce handling for unaligned headers/tails. |
| `src/tokenizer.{h,c}` | Zero-JSON byte-level BPE encoder/decoder reading `"MTOK" v1` (Qwen3/Qwen4) and `"MTOK" v2` (MiniCPM5/Llama-3 Unicode `\p{N}{1,3}` pre-tokenizer + ChatML with `<s>` and `<think>\n`). |
| `src/sampler.{h,c}` | Shared sampler supporting greedy argmax (`temperature <= 0`), `top_k`, `top_p`, `min_p`, `presence_penalty`, and `repeat_penalty`. |
| `src/model_manager.{h,c}` | Dynamic multi-model registry scanning `models/`, `.`, and `qwen4_mali/` for `"MALI"` v1/v2/v3 binaries; enforces strictly one loaded model in mobile RAM/GPU at a time (`model_mgr_unload` + `vk_ctx_reset_desc_pool` before loading the next) and implements the full `ServerEngine` vtable. |
| `src/server.{h,c}` | Multi-threaded POSIX TCP HTTP + SSE server serving `web/` static assets, non-blocking `/health` & `/api/models` snapshots, `/api/models/select`, atomic `/api/chats` persistence (`.mali_chats.json`), transparent per-request model switching, and UTF-8 codepoint boundary buffering. |
| `src/model_qwen3.{h,c}` | Phase 1 `"MALI" v1` backend (dense Qwen3 GQA + QK-Norm + SwiGLU + SDOT batched prefill + FlashDecoding). |
| `src/model_qwen4.{h,c}` | Phase 2 `"MALI" v2` backend (hybrid Gated DeltaNet + QSA + 4-branch hyper-connection residual + 256-expert MoE + Layer-2 Engram). |
| `src/model_minicpm5.{h,c}` | `"MALI" v3` backend for **MiniCPM5-2B** (42-layer dense `LlamaForCausalLM`, GQA 8:1, no QK-Norm, `Q4_0` / `Q4_0+Q8_head` / `Q8_0`, hardware SDOT decode & prefill, fused `add_rmsnorm_q8` & `swiglu_q8`, GQA-8 FlashDecoding, plus built-in 8-thread ARM64 CPU reference `--cpu`). |
| `src/engram_stream.{h,c}` | `"MENG" v1` 4-thread async `O_DIRECT` Engram reader with CPU GGML `IQ4_NL` dequantization. |
| `src/expert_cache.{h,c}` | Multi-slab GPU LRU routed-expert cache (`<= 1700 MB/slab`), 4-thread parallel `O_DIRECT` miss workers, and `qwen4_hot_experts.bin` warm-start persistence. |
| `src/main.c` | Peeks the first 8 bytes of `-m <path>` (`"MALI"` + `version`) to auto-dispatch `v1` (`Qwen3Model`), `v2` (`Qwen4Model`), or `v3` (`MiniCPM5Model`), manages prefix/snapshot caches, CLI, `--interactive`, `--cpu`, and `--profile`. |

---

## 2. Exact Binary Format Specifications

All weight and table payloads are aligned to **4096-byte (4 KB) UFS/page boundaries** (`align4k`) to permit zero-copy `O_DIRECT` `pread()` and direct `mmap()`.

### 2.1 `"MALI" v1` (`qwen3_4b_q4.bin`)

Defined in `src/model_qwen3.c` (`MaliHeader`, packed little-endian at offset `0`, padded to `4096`):

| Offset | Type | Field | Qwen3-4B Value |
| :--- | :--- | :--- | :--- |
| `0x00` | `char[4]` | `magic` | `"MALI"` |
| `0x04` | `uint32_t` | `version` | `1` |
| `0x08` | `uint32_t` | `n_layers` | `36` |
| `0x0C` | `uint32_t` | `dim` | `2560` |
| `0x10` | `uint32_t` | `ffn_dim` | `9728` |
| `0x14` | `uint32_t` | `n_heads` | `32` |
| `0x18` | `uint32_t` | `n_kv_heads` | `8` |
| `0x1C` | `uint32_t` | `head_dim` | `128` |
| `0x20` | `uint32_t` | `vocab_size` | `151936` |
| `0x24` | `float` | `rope_theta` | `1000000.0` |
| `0x28` | `float` | `rms_eps` | `1e-6` |

**Payload layout (starting at `0x1000`, each section padded via `align4k`):**
1. `embed_tokens` — FP16 `[vocab_size, dim]` (`mmap`'d read-only on CPU; never occupies GPU memory).
2. `lm_head` — MALI split Q4_0: `quants` `[vocab_size, dim/32, uvec4]` then `scales` `[vocab_size, dim/32, float16_t]`.
3. `final_norm` — FP32 `[dim]`.
4. Per-layer `l = 0 .. n_layers - 1`:
   - Packed norms (`input_ln[dim]`, `post_attn_ln[dim]`, `q_norm[head_dim]`, `k_norm[head_dim]`, FP32, single `align4k` after the group).
   - 7 split Q4_0 projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), each stored as `quants` (4 KB-aligned) followed by `scales` (4 KB-aligned).

**MALI Split Q4_0 Nibble Packing:** Each 32-weight block stores weights `0..31` mapped from `[-8, 7]` to `[0, 15]` sequentially across 4 `uint32` words (`uvec4`): word `w` packs elements `8w .. 8w+7` from LSB to MSB (4 bits each). Block scales (`max_abs / 7.0`) are stored in a separate contiguous `float16_t` array so GPU loads are 100% coalesced across 16-lane subgroups.

### 2.2 `"MALI" v2` (`qwen4_backbone.bin` + `qwen4_experts.bin`)

Defined in `src/model_qwen4.h` (`MaliV2Header`, `__attribute__((packed))` at offset `0`, padded to `4096`):

| Offset | Type | Field | Target Qwen4-35B-A3B Value |
| :--- | :--- | :--- | :--- |
| `0x00` | `char[4]` | `magic` | `"MALI"` |
| `0x04` | `uint32_t` | `version` | `2` |
| `0x08` | `uint32_t` | `n_layers` | `40` |
| `0x0C` | `uint32_t` | `cycle_len` | `4` (`3 DeltaNet + 1 QSA`) |
| `0x10` | `uint32_t` | `dim` | `2048` |
| `0x14` | `uint32_t` | `vocab_size` | `248320` |
| `0x18` | `uint32_t` | `n_branches` | `4` |
| `0x1C` | `uint32_t` | `hc_rank` | `256` |
| `0x20..0x2C` | `uint32_t[4]` | `dn_v_heads`, `dn_qk_heads`, `dn_head_dim`, `dn_gate_mode` | `32`, `16`, `128`, `0` (sigmoid) / `1` (silu) |
| `0x30..0x4C` | `uint32_t[8]` | `qsa_heads`, `qsa_kv_heads`, `qsa_head_dim`, `qsa_rope_dim`, `qsa_idx_heads`, `qsa_idx_dim`, `qsa_block_size`, `qsa_max_blocks` | `16`, `2`, `256`, `64`, `4`, `128`, `4`, `512` |
| `0x50..0x60` | `uint32_t[5]` | `moe_num_experts`, `moe_top_k`, `moe_inter_dim`, `shared_inter_dim`, `moe_norm_topk` | `256`, `8`, `512`, `512`, `1` |
| `0x64` | `uint64_t` | `expert_bytes` | `1,769,472` (`432 × 4 KB`) |
| `0x6C..0x70` | `uint32_t[2]` | `engram_layer`, `engram_dim` | `2` (`0xFFFFFFFF` if disabled), `2048` |
| `0x74..0x78` | `float[2]` | `rope_theta`, `rms_eps` | `1000000.0`, `1e-6` |

- **`qwen4_backbone.bin` payload (`0x1000`+):** `embed_tokens` (FP16, `mmap`'d) → `lm_head` (split Q4_0) → `final_norm[dim] + hc_collapse_gates[24]` (FP32) → optional `engram_proj` (split Q4_0) → 40 layers (norms + HC gates + DeltaNet `a/b` biases/weights + 5 Q4_0 projections OR QSA `q/k` norms + 6 Q4_0 projections → FP32 router `[moe_num_experts, dim]` → 3 shared-expert Q4_0 projections).
- **`qwen4_experts.bin`:** Flat array of `n_layers × moe_num_experts` contiguous slots (`expert_bytes` each). Within a slot, `[gate_q, gate_s, up_q, up_s, down_q, down_s]` are 64-byte aligned so `matvec_q4_off.comp` indexes directly via push-constant offsets without updating descriptor sets. For `dim=2048, moe_inter=512`, `3 × 2048 × 512 × 18/32 = 1,769,472` bytes = **432 exact 4 KB pages** (`10,240` experts = `18.12 GB`).

### 2.3 `"MENG" v1` (`qwen4_engram.bin`)

Defined in `src/engram_stream.c` (`MengHeader`, packed at offset `0`, payload at `0x1000`):
- `magic="MENG"`, `version=1`, `n_tables`, `n_rows`, `row_dim`, `row_bytes`, `quant_type` (`0 = IQ4_NL`, `1 = FP16`, `2 = FP32`), `ngram_order` (`2` or `3`), `hash_seed` (`uint64_t`).
- Row index per table `t` uses deterministic SplitMix64 hashing (`engram_hash_row`) over `(table_idx, tok_m2, tok_m1, tok_cur)`. `IQ4_NL` rows store 32-value blocks of `2 B fp16 scale + 16 B nibbles` decoded via GGML `KVALUES_IQ4NL[16]`.

### 2.4 `"MALI" v3` (`models/minicpm5_2b_{q4,q4_q8h,q8}.bin`)

Defined in `src/model_minicpm5.h` (`MaliV3Header`, 140 bytes packed at offset `0`, padded to `4096`; full details in [docs/minicpm5-spec.md](minicpm5-spec.md)):

| Offset | Type | Field | MiniCPM5-2B Value |
| :--- | :--- | :--- | :--- |
| `0x00` | `char[4]` | `magic` | `"MALI"` |
| `0x04` | `uint32_t` | `version` | `3` |
| `0x08..0x14` | `uint32_t[4]` | `arch_id`, `flags`, `quant_type`, `lm_head_quant` | `1` (Llama/MiniCPM5), `0x4` (`ADD_BOS_RAW`), `0=Q4_0 / 1=Q8_0`, independent `lm_head` quant |
| `0x18..0x34` | `uint32_t[8]` | `n_layers`, `dim`, `ffn_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `vocab_size`, `max_pos_embed` | `42`, `2048`, `6144`, `16`, `2`, `128`, `130560`, `131072` |
| `0x38..0x3C` | `float[2]` | `rope_theta`, `rms_eps` | `5000000.0`, `1e-6` |
| `0x40..0x48` | `uint64_t`, `uint32_t` | `total_file_bytes`, `header_crc32` | Exact expected file length (truncation check) + sampled payload CRC32 |
| `0x4C..0x8B` | `char[64]` | `model_name` | e.g. `"MiniCPM5-2B-Q4_0"` |

- **Split `Q8_0` Packing:** Each 32-weight block stores `uvec4[2]` (32 signed `int8` packed in even/odd order `[0,2,4,6]`, `[1,3,5,7]` per 8-element group, matching `quantize_q8.comp` / `add_rmsnorm_q8.comp` directly for zero-unpack `dotPacked4x8EXT` `SDOT`) plus a separate `float16_t` scale (`max_abs / 127.0`).
- **Payload (`0x1000`+):** `embed_tokens` (FP16 `mmap`'d on CPU with `MADV_RANDOM`) → `lm_head` (`quants` + `scales`) → `final_norm` (FP32) → 42 layers (`input_layernorm`, `post_attention_layernorm` + 7 projections `q,k,v,o,gate,up,down`).

### 2.5 `"MTOK" v1` / `"MTOK" v2` (`qwen3_tok.bin` / `qwen4_tok.bin` / `minicpm5_tok.bin`)

Defined in `src/tokenizer.c`:
- **v1 (`32`-byte header):** `magic="MTOK"`, `version=1`, `vocab_size`, `num_merges`, `num_special`, `bos_id`, `eos_id`, `pad_id` (defaults to Qwen pre-tokenizer & ChatML).
- **v2 (`40`-byte header):** appends `pretok_mode` (`1` = MiniCPM5/Llama-3 Unicode `\p{N}{1,3}` + 7-branch regex) and `chat_mode` (`1` = MiniCPM5 ChatML starting with `<s>` and emitting `<think>\n` in thinking mode).
- Followed sequentially by: `vocab_size` entries of `(uint16 len, uint8[len])`, `num_merges` triples of `(uint32 left, uint32 right, uint32 merged)`, and `num_special` entries of `(uint32 id, uint16 len, uint8[len])`.

---

## 3. Compute Paths & Shader Inventory

### Phase 1: Qwen3 Decode vs. Batched Prefill
- **Decode (`T = 1`):** Single command buffer across all 36 layers. Uses `matvec_q4.comp` (Q/K/V, gate/up, `lm_head`), `matvec_q4_wide.comp` (split-K=4 for wide-K `o_proj` and `down_proj`), fused `add_rmsnorm.comp`, fused `qknorm_rope.comp`, and either `attn_gqa.comp` (`pos < 64`) or GQA-shared FlashDecoding (`attn_gqa_split.comp` + `attn_gqa_reduce.comp`, `pos >= 64`). Independent projections (`Q/K/V` and `gate/up`) dispatch back-to-back with zero intermediate barriers.
- **Batched Prefill (`T = 2..64`, when `has_int_dot == true`):** `quantize_q8.comp` quantizes FP32 activations into block-major `Q8_0` in even/odd nibble order, followed by `matmul_q4.comp` (`dotPacked4x8EXT` `SDOT`, 8 rows × 32 tokens per 16-lane subgroup, with `has_t1` guarding tail columns for `T < 64`). `lm_head` runs only on the final prompt token (`T - 1`).

### Phase 2: Qwen4 Path B Streaming Architecture
- **4-branch hyper-connection residual:** `hc_residual.comp` expands `x` to `H[4, dim]`, fuses premix + RMSNorm (`mode=1`), applies 4×4 branch postmix + gated injection (`mode=2`), and collapses + final-norms (`mode=3`).
- **30 Gated DeltaNet layers:** FP32 recurrent state `S[32, 128, 128]` (`~62.9 MB` total across 30 layers) avoids FP16 drift. `deltanet.comp` L2-normalizes `q` and `k` per head via `subgroupAdd` so `I - beta * k k^T` stays contractive (`||k||_2 = 1`).
- **10 QSA layers:** `qsa_rope.comp` applies QK-Norm + partial RoPE (`64/256`) + FP16 KV append; `qsa_index.comp` scores `block_size=4` blocks with `4Q/1K` `dim=128` and selects up to `512` blocks (`2048` tokens, always pinning the current block); `qsa_attn.comp` runs zero-spill sparse GQA over selected blocks.
- **MoE slabbed LRU pool:** `expert_cache` allocates fixed unified-memory slabs capped at `1700 MB` each (`--expert-budget-mb`, default `3200 MB` → 2 slabs). Each slab binds 3 descriptor sets once at startup (`gate`, `up`, `down`). After `moe_route.comp` writes top-K IDs/weights to `HOST_CACHED` memory, the CPU cache locks the active batch, serves hits in O(1), and loads misses in parallel via 4 `O_DIRECT` `pread()` worker threads.
- **Async Layer-2 Engram overlap:** `engram_prefetch_async()` launches 4 `O_DIRECT` workers immediately after embedding lookup (before Layer 0) and joins via `engram_wait()` right before Layer 2 injects the projected vector into residual branch 0.
- **DeltaNet-safe multi-turn prefix caching:** Because Gated DeltaNet recurrent states cannot be truncated backwards to an arbitrary prefix like attention KV caches, `model_qwen4` snapshots all DeltaNet states at each completed turn boundary (`qwen4_snapshot_state`). On the next turn, `main.c` restores the snapshot **only** when the new prompt starts with the exact snapped token IDs; otherwise it calls `qwen4_reset_state()` and prefills cleanly from `pos = 0`.

### Complete Shader Inventory (`shaders/`)

| Shader | Kernel | Local Size | Used By |
| :--- | :--- | :--- | :--- |
| `matvec_q4.comp` | Split Q4_0 `f16vec4` MatVec + FP16 outlier guard (4 rows/SG) | `16 × 1 × 1` | Qwen3, Qwen4, `bench_q4` |
| `matvec_q4_wide.comp` | Split-K=4 wide-K Q4_0 MatVec (`o_proj`, `down_proj`) | `16 × 4 × 1` | Qwen3 |
| `matvec_q4_off.comp` | Offset-addressable Q4_0 slab MatVec + weighted accumulate | `16 × 1 × 1` | Qwen4 MoE |
| `quantize_q8.comp` | Block-major even/odd FP32 → Q8_0 activation quantizer | `16 × 1 × 1` | Qwen3 prefill |
| `matmul_q4.comp` | Hardware `SDOT` (`dotPacked4x8EXT`) Q4_0 × Q8_0 GEMM (`T=2..64`) | `16 × 1 × 1` | Qwen3 prefill |
| `add_rmsnorm.comp` | Fused residual add + RMSNorm (modes 0–3, single & batched) | `16 × 8 × 1` | Qwen3 |
| `qknorm_rope.comp` | Fused per-head QK-Norm + split-half RoPE + FP16 KV append | `16 × 1 × 1` | Qwen3 |
| `attn_gqa.comp` | Online-softmax GQA (short decode & causal batched prefill) | `16 × 1 × 1` | Qwen3 |
| `attn_gqa_split.comp` | GQA-shared FlashDecoding Pass 1 (4 Q heads share 1 KV head) | `16 × 4 × 1` | Qwen3 decode (`pos >= 64`) |
| `attn_gqa_reduce.comp` | FlashDecoding Pass 2 log-sum-exp split merge | `16 × 1 × 1` | Qwen3 decode (`pos >= 64`) |
| `swiglu.comp` | Fused `silu(a) * b` (`mode=0`) / residual add `a += b` (`mode=1`) | `64 × 1 × 1` | Qwen3, Qwen4 |
| `rmsnorm.comp` | Standalone RMSNorm reference kernel | `16 × 1 × 1` | Reference / standalone |
| `rope.comp` | Standalone NeoX split-half RoPE reference kernel | `16 × 1 × 1` | Reference / standalone |
| `deltanet.comp` | Gated DeltaNet FP32 state update + L2-normalized Q/K + gate | `16 × 1 × 1` | Qwen4 |
| `qsa_rope.comp` | QSA QK-Norm + partial RoPE (`64/256`) + FP16 KV append | `16 × 1 × 1` | Qwen4 |
| `qsa_index.comp` | QSA 4Q/1K `dim=128` block scorer (`mode=0`) & top-K selector (`mode=1`) | `16 × 1 × 1` | Qwen4 |
| `qsa_attn.comp` | QSA sparse GQA over selected blocks (`hd=256` zero-spill path) | `16 × 1 × 1` | Qwen4 |
| `hc_residual.comp` | 4-branch hyper-connection expand / premix+LN / 4×4 postmix / collapse | `16 × 8 × 1` | Qwen4 |
| `moe_route.comp` | FP32 softmax + exact top-K router (`<= 512` experts, `<= 16` top-K) | `16 × 1 × 1` | Qwen4 |
| `q4_dense_mv.comp` | FP32 MatVec for MoE router (`mode=0`) and DeltaNet `decay`/`beta` (`mode=1,2`) | `16 × 1 × 1` | Qwen4 |
| `rope_kv.comp` | Fused NeoX split-half RoPE (no QK-Norm) + FP16 KV append (decode & prefill) | `16 × 1 × 1` | MiniCPM5 |
| `attn_gqa_split8.comp` | GQA-8 shared FlashDecoding Pass 1 (8 Q heads share 1 KV head in L1, up to 32 splits) | `16 × 8 × 1` | MiniCPM5 (`pos >= 64`) |
| `add_rmsnorm_q8.comp` | Fused residual add + RMSNorm + direct block-major even/odd Q8_0 quantizer | `16 × 8 × 1` | MiniCPM5 (decode & prefill) |
| `swiglu_q8.comp` | Fused batched `silu(gate) * up` + direct block-major Q8_0 quantizer | `16 × 1 × 1` | MiniCPM5 prefill |
| `matvec_q4_sdot.comp` | Hardware `SDOT` Q4_0 × Q8_0 decode MatVec (`x_bias` identity) | `16 × 1 × 1` | MiniCPM5 |
| `matvec_q4_sdot_wide.comp` | Split-K=4 hardware `SDOT` Q4_0 × Q8_0 decode MatVec (`53–63 GB/s`) | `16 × 4 × 1` | MiniCPM5 |
| `matvec_q4_sdot_swiglu_wide.comp` | Split-K=4 fused `SDOT` Q4_0 `gate + up + SwiGLU` decode | `16 × 4 × 1` | MiniCPM5 Q4_0 |
| `matvec_q4_swiglu.comp` | Fused `f16vec4` Q4_0 `gate + up + SwiGLU` decode (non-SDOT fallback) | `16 × 1 × 1` | MiniCPM5 |
| `matmul_q4_fast.comp` | Ultra-lean `SDOT` Q4_0 × Q8_0 GEMM (`x_bias` saves 128 ops/block/SG) | `16 × 1 × 1` | MiniCPM5 Q4_0 prefill |
| `matvec_q8.comp` | Zero-unpack hardware `SDOT` Q8_0 × Q8_0 decode MatVec | `16 × 1 × 1` | MiniCPM5 Q8_0 |
| `matvec_q8_wide.comp` | Split-K=4 zero-unpack `SDOT` Q8_0 × Q8_0 decode MatVec | `16 × 4 × 1` | MiniCPM5 Q8_0 / Q8 head |
| `matvec_q8_swiglu.comp` | Fused `SDOT` Q8_0 `gate + up + SwiGLU` decode | `16 × 1 × 1` | MiniCPM5 Q8_0 |
| `matvec_q8_swiglu_wide.comp` | Split-K=4 fused `SDOT` Q8_0 `gate + up + SwiGLU` decode | `16 × 4 × 1` | MiniCPM5 Q8_0 |
| `matmul_q8.comp` | Zero-unpack hardware `SDOT` Q8_0 × Q8_0 batched GEMM (`161 tok/s`) | `16 × 1 × 1` | MiniCPM5 Q8_0 prefill |
