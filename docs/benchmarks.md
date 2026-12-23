# Benchmarks & Reproduction Guide

All measurements were recorded on a **Xiaomi 15T** (MediaTek Dimensity 8400-Ultra, **ARM Mali-G720 MC7**, Vulkan 1.3.278 `r49p1`, `subgroupSize = 16`, `maxStorageBufferRange = 2.00 GB`, `shaderIntegerDotProduct = true`, 12 GB LPDDR5X-8533, 256 GB UFS 4.1 with `233G` usable).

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

# 5. Live HTTP+SSE server check
./mali-llm -m qwen3_4b_q4.bin --serve --port 8080
# In another shell:
curl -s http://127.0.0.1:8080/health
```

**Profiling & thermal guidance:**
- Let the device cool for 60–90 seconds between long benchmark runs; sustained mobile GPU load triggers DVFS throttling on Dimensity SoCs.
- `--profile` instruments 16 steady-state decode tokens after a 4-token warmup (`VK_QUERY_TYPE_TIMESTAMP`, `76.9 ns/tick` on Mali-G720) with minor barrier/timestamp overhead compared to unprofiled runs (`--profile` off has zero runtime cost).
- Run CLI benchmarks from a clean terminal session (not while a browser is actively animating on screen) to avoid SurfaceFlinger/compositor GPU contention.
