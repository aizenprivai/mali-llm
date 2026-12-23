# ARM Mali-G720 MC7 & Vulkan 1.3 Engineering Notes

Practical hardware and driver findings observed directly on a **Xiaomi 15T** (Dimensity 8400-Ultra, Mali-G720 MC7, Vulkan 1.3.278 `r49p1`, Android / Termux).

---

## 1. Qwen3 Layer 6 `<|im_start|>` FP16 Outlier Overflow

- **Symptom:** On real `Qwen/Qwen3-4B` weights in ChatML mode, Layer 6's `silu(gate) * up` activation spikes to **`~7934`** on the `<|im_start|>` token. When multiplied by unsigned 4-bit weights `[0..15]` inside `f16vec4` dot products, intermediate products exceed `float16_t` max (`65504`), causing `inf - inf = NaN` in `down_proj` and degenerating output to token 0 (`!!!!`).
- **Fix:** Per-block (`32` elements) dynamic scaling in `matvec_q4.comp`, `matvec_q4_wide.comp`, and `matvec_q4_off.comp`:
  - Compute `bmax = max(|x0..x7|)` in `float16_t`.
  - On the rare outlier block (`if (bmax > float16_t(128.0))`), rescale `x0..x7` by `128.0 / bmax` before the `f16vec4` dot product and multiply the FP32 block accumulator back by `bx_scale`.
  - On normal blocks (`>99.9%` of blocks), the branch is uniformly not taken across the 16-lane subgroup with negligible overhead.
  - `matmul_q4.comp` (`SDOT` Q4_0 × Q8_0) is naturally immune because `quantize_q8.comp` stores a full FP32 scale per 32-element activation block.

---

## 2. `HOST_CACHED` vs. `HOST_COHERENT` Unified Memory Readback (`30.3×` Speedup)

- **Observation:** On Mali-G720 unified memory, memory type 0 (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) is **CPU-uncached**. Scanning `151,936` FP32 logits (`608 KB`) on CPU during sampling took **`21.804 ms/token`** — nearly 18% of total decode latency.
- **Fix:** Allocate CPU-read/written buffers (`b_x`, `b_logits`, `b_route_ids`, `b_route_w`, `b_engram`) from memory type 1 (`DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED`) via `vk_buf_create_cached()`, paired with explicit `vkFlushMappedMemoryRanges` (`vk_buf_flush`) after CPU writes and `vkInvalidateMappedMemoryRanges` (`vk_buf_invalidate`) before CPU reads (aligned to `nonCoherentAtomSize`).
- **Impact:** CPU sampling dropped from **`21.804 ms → 0.720 ms`** (`30.3×` faster).

---

## 3. Hardware `SDOT` (`537.1 GFLOP/s`) vs. `VK_KHR_cooperative_matrix`

- **Finding:** Mali-G720 exposes `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT` / `SDOT`) in hardware, sustaining **`537.1 GFLOP/s`** on `Q4_0 × Q8_0` batched GEMM (`T = 64`) in `matmul_q4.comp`.
- In contrast, `VK_KHR_cooperative_matrix` on Valhall is software-emulated at roughly `~90 GFLOP/s`. `mali-llm` uses `dotPacked4x8EXT` exclusively for batched prefill.
- **GLSL detail:** `dotPacked4x8EXT` requires signed `int` operands for signed 4×8-bit dot products (`dotPacked4x8EXT(int(w0), int(a0))`). Packing `Q8_0` activations in even/odd nibble order (`[0,2,4,6]`, `[1,3,5,7]`) inside `quantize_q8.comp` reduces Q4_0 nibble unpacking in `matmul_q4.comp` to 3 integer ops (`& 0x0F0F0F0F`, `>> 4`).

---

## 4. Whole-Cache `VkMemoryBarrier` & Independent Dispatch Grouping

- On Mali Vulkan drivers, per-buffer offset/range `VkBufferMemoryBarrier` regions collapse to whole-cache flushes anyway. `vk_cmd_barrier()` emits a single minimal `VkMemoryBarrier` (`VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` → `COMPUTE_SHADER_BIT`, `SHADER_WRITE_BIT` → `SHADER_READ_BIT`).
- Eliminating redundant barriers between independent projections that share the same read-only input (`q_proj`, `k_proj`, `v_proj` back-to-back; `gate_proj`, `up_proj` back-to-back) and fusing `residual_add + rmsnorm` (`add_rmsnorm.comp`) removed ~72 dispatches and barriers per token (`rmsnorm + res_add`: `12.984 ms → 1.194 ms`).

---

## 5. `maxStorageBufferRange = 2 GB`, `subgroupSize = 16`, Split-K & Register Spills

- **2 GB SSBO cap:** `maxStorageBufferRange` is exactly `2,147,483,648` bytes. `model_qwen3` allocates per-layer weight buffers; `expert_cache` splits its unified-memory GPU pool into multiple `VkBuf` slabs capped at **`1,700 MB`** (`EXPERT_MAX_SLAB_BYTES`) each.
- **Wide-K Split-K=4:** For projections with moderate `M` and wide `K` (`o_proj [2560 × 4096]`, `down_proj [2560 × 9728]`), 1 subgroup (`16` lanes) per 4 rows under-utilizes memory-level parallelism. `matvec_q4_wide.comp` (`16 × 4 = 64` threads, 4 subgroups reducing via shared `s_acc[4]`) improves saturation.
- **Zero-spill register paths:** Dynamic array indexing (`vec4 q_reg[k]` with push-constant loop bounds) forces scratch DRAM spills on Valhall. `attn_gqa.comp`, `attn_gqa_split.comp`, and `qsa_attn.comp` provide explicitly unrolled scalar/vector registers for the target head dims (`128` for Qwen3, `256` for Qwen4 QSA).
- **Batched tail threshold (`T >= 2`):** Lowering the SDOT batched prefill fallback threshold from `10` down to `2` (guarding unused second-column lanes with `has_t1` in `matmul_q4.comp` and clamping KV/attention to `t < T`) eliminated sequential decode stalls on short prompt remainders (`T = 9` tail runs in `365.0 ms` / `24.7 tok/s`).

---

## 6. Browser Compositing, UTF-8 BPE Boundaries & Repaint Batching

- **UTF-8 split tokens:** Byte-level BPE frequently splits 4-byte UTF-8 sequences (e.g., emojis) across adjacent token IDs. Emitting raw incomplete bytes per SSE event causes browsers to render `` replacement characters. `src/server.c` (`utf8_complete_len`) holds 1–3 trailing incomplete continuation bytes until the codepoint completes, flushing any remainder on `done`.
- **Browser compositing contention:** Updating the DOM on every token triggers Android browser GPU compositing against Mali-G720 compute queues. Batching SSE token text in JS via `setTimeout(..., 70)` + `requestAnimationFrame` (flushing immediately on `done`) reduces UI contention while keeping streaming responsive.
