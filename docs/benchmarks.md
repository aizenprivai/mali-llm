# Benchmarks & Reproduction Guide

All measurements were recorded on a **Xiaomi 15T** (MediaTek Dimensity 8400-Ultra, **ARM Mali-G720 MC7**, Vulkan 1.3.278 `r49p1`, `subgroupSize = 16`, `maxStorageBufferRange = 2.00 GB`, `shaderIntegerDotProduct = true`, 12 GB LPDDR5X-8533, 256 GB UFS 4.1 with `233G` usable).

---

## 0. Real `openbmb/MiniCPM5-2B` (`"MALI" v3` + `"MTOK" v2`)

Official checkpoint verified via SHA256 (`model-00000-of-00001.safetensors`, 5.03 GB BF16, 42 layers, `D=2048`, `FFN=6144`, `16Q/2KV` GQA 8:1, `head_dim=128`, `rope_theta=5e6`, `vocab=130560`, untied `lm_head`, no QK-Norm). Original checkpoint kept untouched in `models/hf/openbmb__MiniCPM5-2B/`.

### 0.1 Mali-G720 MC7 Decode Optimization Progression (`Q4_0`, `1.265 GB/tok` streamed)

| Configuration | Raw Wall (`ms/tok`) | Decode (`tok/s`) | GPU TS (`ms/tok`) | `qkv` | `o_proj` | `gate+up` | `swiglu` | `down` | `lm_head` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `f16vec4` narrow (`16×1`), unfused | `69.31` | `14.43` | `69.58` | `8.34` | `7.21` | `25.14` | `0.37` | `17.04` | `4.62` |
| `f16vec4` Split-K=4 (`16×4`) all projs | `57.95` | `17.26` | `52.55` | `5.96` | `4.72` | `21.32` | `0.35` | `11.07` | `4.92` |
| `f16vec4` Split-K=4 + fused SwiGLU | `56.25` | `17.78` | `51.63` | `6.11` | `4.80` | `20.01` | `0.00` | `11.38` | `5.00` |
| **`SDOT` (`x_bias`) + Split-K=4 + `add_rmsnorm_q8` (unfused)** | **`36.71`** | **`27.24`** | `33.44` | **`3.33`** | **`3.14`** | **`12.26`** | `0.36` | **`7.18`** | `2.71` |
| **`SDOT` (`x_bias`) + Split-K=4 + `add_rmsnorm_q8` + fused SwiGLU** | **`38.69`** | **`25.85`** | **`33.39`** | `3.38` | `3.14` | `12.44` | `0.00` | `7.20` | **`2.67`** |

Effective LPDDR5X-8533 bandwidth on Mali-G720 MC7: `qkv_proj` **`66.1 GB/s`**, `lm_head` **`56.2 GB/s`**, `o_proj` **`56.1 GB/s`**, `gate+up` **`48.5 GB/s`**, `down_proj` **`41.4 GB/s`** (out of `68.2 GB/s` theoretical bus peak).

### 0.2 Quantization, Accuracy (vs Exact BF16), Memory & CPU vs GPU Comparison (`ctx = 4096`)

| Backend / Format | Disk | GPU RAM | Process `MaxRSS` | BF16 `cos` / `KL` / Top-5 | Prefill (`len=64` / `512`) | Steady Decode (`mean` / `min` / `p50` / `sd`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_0` GPU** | `1.80 GB` | `1.35 GB` | `1,614 MB` | `0.977872` / `0.1361` / `4/5` | **`154.4`** / **`140.7 tok/s`** | **`24.02 tok/s`** (`41.64` / `36.11` / `41.12` / `±3.66 ms`) |
| **`Q4_0+Q8_head` GPU** | `1.93 GB` | `1.47 GB` | `1,742 MB` | `0.979766` / `0.1216` / `3/5` | **`107.2 tok/s`** (`25` tok) | **`23.25 tok/s`** (`43.01` / `37.48` / `42.55` / `±2.84 ms`) |
| **`Q8_0` GPU** | `2.93 GB` | `2.40 GB` | `2,666 MB` | **`0.999754`** / **`0.0056`** / **`5/5`** | **`161.4`** / **`147.7 tok/s`** | **`16.22 tok/s`** (`61.67` / `55.95` / `61.11` / `±2.98 ms`) |
| `Q4_0` CPU (`8× Cortex-A725`) | `1.80 GB` | `0.00 GB` | `1,390 MB` | CPU vs GPU `cos=0.999937` | `1.94 tok/s` | `1.83–2.44 tok/s` |
| `Q8_0` CPU (`8× Cortex-A725`) | `2.93 GB` | `0.00 GB` | — | CPU vs GPU `cos=0.999889` | `2.10 tok/s` | `1.92 tok/s` |

Cold first-token decode latency (`tok0` during Mali-G720 DVFS ramp): `83.97 ms` (`Q4_0`), `94.61 ms` (`Q4_0+Q8H`), `128.74 ms` (`Q8_0`).

### 0.3 GQA-8 Long-Context Attention (`attn_gqa.comp` vs `attn_gqa_split8.comp`) & Context Scaling

| Sequence Position | `attn_gqa` (std) Attention / Total | `FlashDec8` Attention / Total | Attention Speedup |
| :---: | :---: | :---: | :---: |
| `pos = 256` | `15.91 ms` / `12.44 tok/s` | **`3.16 ms`** / **`15.54 tok/s`** | `5.0×` |
| `pos = 1024` | `61.39 ms` / `8.33 tok/s` | **`4.94 ms`** / **`15.20 tok/s`** | `12.4×` |
| `pos = 2048` | `127.33 ms` / `4.77 tok/s` | **`8.04 ms`** / **`14.09 tok/s`** | `15.8×` |
| `pos = 3800` | `252.55 ms` / `2.97 tok/s` | **`12.84 ms`** / **`13.10 tok/s`** | **`19.7×`** |

**Context memory scaling (`Q4_0` GPU, KV cache = `42 KB/token`):** `ctx=2048` (`84 MB` KV, `1.27 GB` GPU), `ctx=4096` (`168 MB` KV, `1.35 GB` GPU, `1,614 MB` MaxRSS), `ctx=8192` (`336 MB` KV, `1.51 GB` GPU, `1,782 MB` MaxRSS), `ctx=16384` (`672 MB` KV, `1.84 GB` GPU, `2,120 MB` MaxRSS).

### 0.4 Prefill Scaling (`Q4_0`, `matmul_q4_fast` + `add_rmsnorm_q8` + `swiglu_q8`)

| Prompt Length | TTFT (`ms`) | Throughput (`tok/s`) | Notes |
| :---: | :---: | :---: | :--- |
| `64` | `414.44` | **`154.43`** | `+16.9%` over `matmul_q4` (`484.34 ms` / `132.14 tok/s`) |
| `256` | `1,725.75` | **`148.34`** | `+16.5%` over `matmul_q4` (`2,010.69 ms` / `127.32 tok/s`) |
| `512` | `3,638.02` | **`140.74`** | `Q8_0` `matmul_q8`: `3,466.25 ms` (**`147.71 tok/s`**) |
| `1024` | `7,908.64` | **`129.48`** | Zero NaNs, `cos=0.999926` vs CPU FP32 |

---

## 1. Phase 1: Real `Qwen/Qwen3-4B` (`Q4_0`) Progression

Model file: `qwen3_4b_q4.bin` (`3.04 GB` on disk), `qwen3_tok.bin` (`3.10 MB`), `ctx = 4096`, `gpu_mb = 2744.46 MB` (`2.68 GB` total Vulkan allocation; FP16 `embed_tokens` `mmap`'d on CPU).

### 1.1 Decode `--profile` Breakdown (`VK_QUERY_TYPE_TIMESTAMP`, `ms/tok`)

| Bucket | Phase 1 Baseline | Phase 1.5 (Fused + Split-K + `HOST_CACHED`) | Speedup |
| :--- | :---: | :---: | :---: |
| `rmsnorm + res_add` | `12.984 ms` | `1.194 ms` | `10.9×` |
| `attn_gqa` (short ctx) | `5.314 ms` | `1.036 ms` | `5.1×` |
| `sampling` (CPU readback) | `21.804 ms` | `0.720 ms` | `30.3×` |
| **Total Decode** | **`126.67 ms/tok`** | **`65.34 ms/tok`** | **`1.94×`** |

At longer context (`210` tokens), enabling GQA-shared FlashDecoding (`attn_gqa_split.comp` + `attn_gqa_reduce.comp`) further reduced `attn_gqa` from **`8.54 ms → 2.15 ms` (`4.0×`)**, sustaining **`15.38 tok/s`** CLI decode.

### 1.2 End-to-End CLI, Prefill, Tail Batching & HTTP+SSE Results

| Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| `bench_q4` (`[9728 × 2560]` split Q4_0 MatVec) | Effective bandwidth | `34.69–37.30 GB/s` (`35.42 GB/s` / `0.397 ms` in Stage 2.5 regression) |
| Raw `--temp 0` short prompt (`5 tok` prefill, `32 tok` decode) | Decode tok/s | `8.75 tok/s` (Phase 1) → **`14.99 tok/s`** (Stage 2.5 regression) |
| Cold prompt prefill (`184–210 tok` CLI, `T=64` SDOT) | Prefill tok/s | `~9.5 tok/s` (Phase 1) → `25.7 tok/s` (Phase 1.5) → **`88.0 – 92.8 tok/s`** (`537.1 GFLOP/s` SDOT) |
| Batched tail `T=9` (`T >= 2` path) | Latency / tok/s | **`365.0 ms`** (`24.7 tok/s`) |
| Turn 1 (`201 tok`, `3×64 + 9` tail) | Prefill tok/s / parity | **`68.9 tok/s`** (`cos_sim = 0.999849`, `nans = 0`, top-1 match vs. sequential) |
| Turn 2 (`72` new tok, `1×64 + 8` tail) | Prefill tok/s / parity | **`56.3 tok/s`** (`cos_sim = 0.999566`, `nans = 0`, top-1 match vs. sequential) |
| Multi-turn KV prefix cache (CLI, `204 tok`) | Effective prefill / TTFT | **`623.8 eff tok/s`** (`327 ms` TTFT) |
| Live HTTP+SSE (`curl`), Turn 1 (`217 tok`) | Cold prefill | **`64.2 tok/s`** |
| Live HTTP+SSE (`curl`), Turn 2 (`330 tok`, prefix cached) | Effective prefill / TTFT | **`175.4 eff tok/s`** (`1881.7 ms`) |

### 1.3 CLI vs. Browser & Thermal Caveats

- In-browser mobile chat typically observes **`~8.7–11.3 tok/s`** decode vs. **`~15 tok/s`** in CLI due to foreground Android browser GPU compositing, HyperOS background/foreground scheduling, and sustained thermal throttling during back-to-back long generations.
- **LPDDR5X-8533 ceiling:** `68.2 GB/s` theoretical bus peak with `~2.27 GB/tok` streamed per dense Qwen3-4B Q4_0 decode step caps dense decode around `~15–20 tok/s` on Mali-G720 MC7; current CLI decode runs at ~75% of realistic GPU memory bandwidth.

---

## 2. Phase 2: Stage 2.5 Verification (Synthetic Parity + Real UFS 4.1 `O_DIRECT`)

> **Important:** No real Qwen4-35B-A3B checkpoint has been downloaded or benchmarked yet. All Phase 2 numbers below are from Stage 2.5 synthetic verification and real Xiaomi 15T UFS 4.1 `O_DIRECT` I/O benchmarks.

### 2.1 Real UFS 4.1 `O_DIRECT=1` Microbenchmarks (Xiaomi 15T)

| Workload | Threads | Latency / Throughput | Notes |
| :--- | :---: | :--- | :--- |
| Engram `16 × 4 KB` random reads | `1` | `8.15 ms` (`0.509 ms/read`) | Baseline single-thread |
| Engram `16 × 4 KB` random reads | `4` | **`1.59 ms` (`0.099 ms/read`)** | Overlapped behind Layers 0–1 GPU compute |
| MoE `8 × 1.69 MiB` (`1,769,472 B` experts) | `1` / `2` / `4` | `15.18 ms (0.87 GB/s)` → `9.53 ms (1.38 GB/s)` → **`9.49 ms (1.39 GB/s)`** | Full-scale routed expert reads |
| MoE `32 × 1.69 MiB` | `4` | **`27.84 ms` (`1.89 GB/s`, `0.870 ms/expert`)** | High queue-depth burst |
| `expert_cache` thrash stress (`128 × 1.69 MiB` = `216 MiB`, 18 slots, 320 fetches, 302 forced evictions) | `4` | **`540.0 MB` in `223.9 ms` (`2,411.3 MB/s = 2.35 GB/s`)** | `o_direct=1`, `slab <= 1700 MB`, **`bad_words = 0`**, warm-start reload verified |

### 2.2 Synthetic 4-Layer Qwen4 End-to-End Parity (`3 DeltaNet + 1 QSA`)

Scaled geometry (`dim=64`, `n_branches=4`, `dn_v=4/qk=2/hd=32`, `qsa=4/2/hd=32/rope=16/max_blocks=2`, `moe=64` top-4, Layer-2 `IQ4_NL` Engram, `1 MB` cache budget = `64/256` slots forcing `O_DIRECT` evictions):

- **All 10 decode steps (including steps 8–9 with QSA block eviction):** `cos_sim = 0.999975 – 0.999994`, `nans = 0`, **10/10 exact top-1 token matches** vs. exact CPU FP32 reference.
- **Forced `O_DIRECT` cache telemetry:** `o_direct_exp=1`, `o_direct_eg=1`, `hits=36`, `misses=124`, `evictions=60`, `engram_lookups=10`.
- **DeltaNet snapshot/restore replay (steps 5..9):** `max_abs_diff = 0.0000000`.

---

## 3. Reproducing Benchmarks

```bash
# 1. Build cleanly
make clean && make

# 2. Raw Q4_0 MatVec bandwidth
./bench_q4

# 3. Qwen3-4B decode & per-stage GPU timestamp profile
./mali-llm -m qwen3_4b_q4.bin -p "The capital of France is" -n 32 --temp 0 --profile

# 4. Qwen3-4B ChatML prefill + decode
./mali-llm -m qwen3_4b_q4.bin --chat --no-think -p "Explain Vulkan subgroups briefly." -n 128 --temp 0

# 5. MiniCPM5-2B verification, decode profile, CPU reference & server check
python3 packer/pack_minicpm5.py --verify models/minicpm5_2b_q4.bin
./mali-llm -m models/minicpm5_2b_q4.bin --chat --no-think -p "List 8 technical facts about Vulkan compute shaders." -n 128 --temp 0 --profile
./mali-llm -m models/minicpm5_2b_q8.bin --chat --no-think -p "List 8 technical facts about Vulkan compute shaders." -n 128 --temp 0 --profile
./mali-llm -m models/minicpm5_2b_q4.bin --cpu --chat --no-think -p "Say hello." -n 16 --temp 0

# 6. Live HTTP+SSE server check
./mali-llm -m models/minicpm5_2b_q4.bin --serve --port 8080
# In another shell:
curl -s http://127.0.0.1:8080/health
```

**Profiling & thermal guidance:**
- Let the device cool for 60–90 seconds between long benchmark runs; sustained mobile GPU load triggers DVFS throttling on Dimensity SoCs.
- `--profile` instruments 16 steady-state decode tokens after a 4-token warmup (`VK_QUERY_TYPE_TIMESTAMP`, `76.9 ns/tick` on Mali-G720) with minor barrier/timestamp overhead compared to unprofiled runs (`--profile` off has zero runtime cost).
- Run CLI benchmarks from a clean terminal session (not while a browser is actively animating on screen) to avoid SurfaceFlinger/compositor GPU contention.
