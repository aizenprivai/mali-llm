# mali-llm

Bare-metal, zero-framework C11 + Vulkan 1.3 LLM inference engine tuned for ARM Mali Valhall / 5th-Gen GPUs (tested on Xiaomi 15T, Dimensity 8400-Ultra, Mali-G720 MC7).

[![CI](https://github.com/swa17448/mali-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/swa17448/mali-llm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C11](https://img.shields.io/badge/C-C11-555555.svg)](#prerequisites--build)
[![Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3-ac162c.svg)](#verified-hardware--benchmarks)

---

## Project Status

| Architecture | Binary Format | Engine Status | Verification |
| :--- | :--- | :--- | :--- |
| **Qwen3-4B** (Dense GQA + QK-Norm + SwiGLU) | `"MALI" v1` | Phase 1 / 1.5 / SDOT / FlashDecoding complete | **Verified end-to-end on real `Qwen/Qwen3-4B` weights** (`qwen3_4b_q4.bin`, 3.04 GB) |
| **Qwen4-35B-A3B** (Hybrid DeltaNet + QSA + 256-expert MoE + Layer-2 Engram) | `"MALI" v2` + `"MENG" v1` | Phase 2 engine, shaders, UFS 4.1 `O_DIRECT` streamers, and GGUF packer complete | **Verified through Stage 2.5** (4-layer synthetic GPU vs CPU FP32 parity + real UFS 4.1 `O_DIRECT` streaming microbenchmarks). Real checkpoint not yet downloaded or benchmarked (pending Stage 2.6). |

---

## Why `mali-llm`

- **Zero external C dependencies:** Compiles as strict C11 (`-std=c11 -O3 -Wall -Wextra`) linking only `-lvulkan -lm -lpthread`. No C++, no third-party JSON parsers, no ML runtime frameworks.
- **Tuned for ARM Valhall (`subgroupSize = 16`):** 20 hand-written GLSL Vulkan 1.3 compute shaders using `subgroupAdd`/`subgroupMax`, native `float16_t` `f16vec4` dot products, split-K=4 wide matvecs, hardware INT8 `SDOT` (`VK_KHR_shader_integer_dot_product` / `dotPacked4x8EXT`), and GQA-shared FlashDecoding.
- **Unified-memory aware:** Zero staging copies on `DEVICE_LOCAL | HOST_VISIBLE` LPDDR5X, with explicit `HOST_CACHED` readback buffers (`vk_buf_create_cached`) for logits and MoE router outputs, and CPU-`mmap`'d FP16 `embed_tokens` to stay well inside mobile RAM budgets.
- **UFS 4.1 `O_DIRECT` streaming:** Purpose-built 4 KB-aligned `pread()` streamers (`ufs_stream`, `engram_stream`, `expert_cache`) with multi-slab (`<= 1700 MB/slab`) GPU LRU pools respecting Mali's 2 GB `maxStorageBufferRange`.
- **Self-contained runtime:** Single binary (`~118 KB` stripped/O3) providing CLI inference, `VK_QUERY_TYPE_TIMESTAMP` per-stage profiling (`--profile`), and a POSIX TCP HTTP + SSE server with an embedded, zero-CDN grid chat UI and multi-turn prefix caching.

---

## Architecture

```mermaid
flowchart TD
    CLI["src/main.c (CLI / HTTP Server Entry)\nAuto-detects 'MALI' v1 vs 'MALI' v2"]
    CLI --> Q3["src/model_qwen3.c (Phase 1)\nDense Q4_0 + SDOT Prefill + FlashDecoding GQA"]
    CLI --> Q4["src/model_qwen4.c (Phase 2)\n10x (3 DeltaNet + 1 QSA) + 4-Branch HC + 256-Expert MoE"]

    Q4 --> EC["src/expert_cache.c\nMulti-Slab LRU GPU Pool (<=1.7 GB/slab)\n4-Thread O_DIRECT Miss Workers"]
    Q4 --> EG["src/engram_stream.c\nAsync 4-Thread O_DIRECT IQ4_NL\nOverlapped Behind Layers 0-1"]

    EC --> UFS["src/ufs_stream.c (4 KB-Aligned O_DIRECT pread)"]
    EG --> UFS
    Q3 --> CORE["Shared Core\nvk_ctx | tokenizer (MTOK v1) | sampler | server (HTTP+SSE + Grid UI)"]
    Q4 --> CORE
    CORE --> SHADERS["shaders/*.comp -> *.spv\n20 Vulkan 1.3 Compute Shaders (local_size_x = 16)"]
```

See [docs/architecture.md](docs/architecture.md) for exact binary layouts (`MALI` v1, `MALI` v2, `MENG` v1, `MTOK` v1), shader dispatch details, and DeltaNet turn-boundary state snapshotting.

---

## Verified Hardware & Benchmarks

All measurements were collected on a **Xiaomi 15T** (MediaTek Dimensity 8400-Ultra, **ARM Mali-G720 MC7**, Vulkan 1.3.278 `r49p1`, `subgroupSize = 16`, `maxStorageBufferRange = 2.00 GB`, `shaderIntegerDotProduct = true`, 12 GB LPDDR5X-8533, 256 GB UFS 4.1 with `233G` usable).

### Phase 1: Real `Qwen/Qwen3-4B` (`Q4_0`, `qwen3_4b_q4.bin` 3.04 GB, `gpu_mb = 2744.46`, `ctx = 4096`)

| Stage / Workload | Phase 1 Baseline | Phase 1.5 (Fusions + Split-K + `HOST_CACHED`) | Current (SDOT + FlashDecoding + Prefix Cache + Tail `T>=2`) |
| :--- | :---: | :---: | :---: |
| `bench_q4` `[9728 × 2560]` Q4_0 MatVec | 34.69 GB/s | 37.30 GB/s | **35.42 GB/s** (Stage 2.5 regression check) |
| Decode `--profile` total (`ms/tok`) | 126.67 ms | 65.34 ms (`1.94×`) | **~65 ms/tok** (`14.99–15.38 tok/s` CLI) |
| — `sampling` (CPU readback) | 21.804 ms | 0.720 ms (`30.3×`) | **0.720 ms** (`HOST_CACHED`) |
| — `rmsnorm + res_add` | 12.984 ms | 1.194 ms (`10.9×`) | **1.194 ms** (fused `add_rmsnorm`) |
| — `attn_gqa` (short / 210-tok long ctx) | 5.314 ms / 8.54 ms | 1.036 ms / 8.54 ms | **1.036 ms / 2.15 ms** (`4.0×` FlashDecoding) |
| Cold prompt prefill (184–210 tok CLI) | ~9.5 tok/s | 25.7 tok/s | **88.0 – 92.8 tok/s** (`537.1 GFLOP/s` SDOT at `T=64`) |
| Batched tail `T=9` / Turn 1 (`201 tok`) / Turn 2 (`72 new`) | sequential fallback | sequential fallback | **24.7 tok/s** (`365.0 ms`) / **68.9 tok/s** (`cos=0.999849`) / **56.3 tok/s** (`cos=0.999566`) |
| Multi-turn KV prefix cache (CLI, `204 tok`) | — | — | **623.8 eff tok/s** (`327 ms` TTFT) |
| Live HTTP+SSE (`curl`): Turn 1 (`217 tok`) / Turn 2 (`330 tok`) | — | — | **64.2 tok/s** / **175.4 eff tok/s** (`1881.7 ms`) |

- **Bandwidth ceiling (LPDDR5X-8533):** The 64-bit LPDDR5X-8533 bus peaks at `68.2 GB/s` theoretical (~`45–50 GB/s` realistic single-GPU ceiling). Dense Qwen3-4B Q4_0 decode streams `~2.27 GB/token`, putting `15 tok/s` (`~34 GB/s` effective end-to-end across all layers, norms, and attention) at roughly **~75% of realistic GPU memory bandwidth**. The large `10×–100×` speedups come from compute-bound `SDOT` prefill, FlashDecoding at long context, and multi-turn KV prefix reuse rather than dense decode bandwidth.
- **CLI vs. Browser & Thermals:** Foreground mobile browser compositing, HyperOS background scheduling, and sustained thermal throttling lower browser decode rates compared to CLI benchmarks (observed `~8.7–11.3 tok/s` in-browser vs. `~15 tok/s` CLI).

### Phase 2: Qwen4-35B-A3B Foundation (Stage 2.5 — Synthetic Parity + Real UFS 4.1 `O_DIRECT` Only)

> Real Qwen4-35B-A3B weights have **not** been downloaded or benchmarked yet. Numbers below are from Stage 2.5 synthetic verification and real Xiaomi 15T UFS 4.1 `O_DIRECT` microbenchmarks.

| Test / Microbenchmark | Result |
| :--- | :--- |
| 4-layer synthetic Qwen4 (`3 DeltaNet + 1 QSA`, 4-branch HC, 64-expert MoE top-4, Layer-2 `IQ4_NL` Engram, QSA block eviction at `pos >= 8`) | **`cos_sim = 0.999975 – 0.999994`**, `0` NaNs, **10/10 exact top-1** vs. CPU FP32 reference |
| DeltaNet turn-boundary snapshot/restore replay (steps 5..9) | **`max_abs_diff = 0.0000000`** (bit-exact) |
| UFS 4.1 `O_DIRECT=1` Engram (`16 × 4 KB`, 4 threads) | **`1.59 ms`** (`0.099 ms/read`, hidden behind Layers 0–1) |
| UFS 4.1 `O_DIRECT=1` MoE (`8 × 1.69 MiB` / `32 × 1.69 MiB`, 4 threads) | **`9.49 ms` (`1.39 GB/s`)** / **`27.84 ms` (`1.89 GB/s`)** |
| `expert_cache` UFS 4.1 thrash stress test (`128 × 1.69 MiB` = `216 MiB`, 18 slots, 302 forced evictions) | **`2,411.3 MB/s` (`2.35 GB/s`)**, **`bad_words = 0`**, warm-start reload verified |

See [docs/benchmarks.md](docs/benchmarks.md) for full `--profile` breakdowns and reproduction commands.

---

## Prerequisites & Build

### Termux (Android)

```bash
pkg update && pkg install clang make shaderc vulkan-headers vulkan-loader-android python python-numpy curl
```

### Linux (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y clang make glslc libvulkan-dev python3 python3-numpy
```

### Compile Shaders & Binaries

```bash
make clean && make
```

Verified `Makefile` targets:
- `all` (default): compiles all 20 `shaders/*.comp` → `shaders/*.spv` with `glslc --target-env=vulkan1.3 -O`, links `mali-llm` (`clang -std=c11 -O3 -Wall -Wextra ... -lvulkan -lm -lpthread`) and `bench_q4`.
- `clean`: removes `mali-llm`, `bench_q4`, `src/*.o`, and `shaders/*.spv`.

---

## Quickstart

### 1. Verify Q4_0 Kernel Bandwidth

```bash
./bench_q4
```

### 2. Pack `Qwen/Qwen3-4B` (`"MALI" v1` + `"MTOK" v1`)

`packer/pack_qwen3.py` uses only Python stdlib + `numpy` (no `torch`/`safetensors` dependencies) and streams shards cleanly on mobile RAM:

```bash
python3 packer/pack_qwen3.py --model Qwen/Qwen3-4B --out qwen3_4b_q4.bin --tok-out qwen3_tok.bin
rm -rf .hf_cache   # optional: reclaim download cache after packing
```

### 3. CLI Inference & Profiling

```bash
# Raw completion (greedy)
./mali-llm -m qwen3_4b_q4.bin -p "The capital of France is" -n 32 --temp 0

# ChatML without <think> block
./mali-llm -m qwen3_4b_q4.bin --chat --no-think -p "Explain Vulkan subgroups briefly." -n 128

# ChatML with <think> reasoning + anti-loop penalties
./mali-llm -m qwen3_4b_q4.bin --chat -p "Solve 17 * 23." -n 256 --min-p 0.05 --presence-penalty 0.5

# Per-stage VK_QUERY_TYPE_TIMESTAMP GPU profiler
./mali-llm -m qwen3_4b_q4.bin -p "The capital of France is" -n 32 --temp 0 --profile
```

### 4. HTTP + SSE Server & Embedded Grid UI

```bash
./mali-llm -m qwen3_4b_q4.bin --serve --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in a browser, or query directly via `curl`:

```bash
curl -s http://127.0.0.1:8080/health

curl -sN http://127.0.0.1:8080/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain Vulkan subgroups briefly."}],"temperature":0.6,"top_p":0.95,"max_tokens":128,"think":false}'

curl -s -X POST http://127.0.0.1:8080/api/reset
```

---

## CLI Flags Reference

Derived directly from [src/main.c](src/main.c):

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model <path>` | *(required)* | Path to 4 KB-aligned `"MALI"` v1 (Qwen3) or v2 (Qwen4) binary |
| `-t, --tokenizer <path>` | auto-detected | Path to `"MTOK"` v1 binary (`<dir>/qwen3_tok.bin` or `<dir>/qwen4_tok.bin`) |
| `-s, --shaders <dir>` | `shaders` | Directory containing compiled `.spv` compute shaders |
| `-p, --prompt <text>` | `"The capital of France is"` | Prompt text for CLI generation |
| `-n, --max-tokens <int>` | `256` | Maximum tokens to generate |
| `-c, --ctx <int>` | `4096` | Maximum sequence length / KV cache capacity |
| `--temp <float>` | `0.6` | Sampling temperature (`0` = greedy argmax) |
| `--top-p <float>` | `0.95` | Top-p nucleus sampling threshold |
| `--top-k <int>` | `20` | Top-k truncation (`0` = off) |
| `--min-p <float>` | `0.0` | Min-p relative probability floor (`0.0` = off) |
| `--presence-penalty <float>` | `0.0` | Additive presence penalty for anti-looping (`0.0` = off) |
| `--expert-budget-mb <int>` | `3200` | Qwen4 MoE unified-RAM expert LRU cache budget in MB |
| `--hot-cache <path>` | *(none)* | Qwen4 warm-start hot-expert frequency file (loaded on start, saved on exit) |
| `--chat` | `false` | Wrap `-p` prompt in ChatML template |
| `--no-think` | `false` | Disable `<think>` block in chat mode |
| `--profile` | `false` | Print per-stage GPU timestamp / UFS timing breakdown |
| `--serve` | `false` | Start POSIX TCP HTTP + SSE server |
| `--host <ip>` | `127.0.0.1` | Server bind IP address |
| `--port <port>` | `8080` | Server bind TCP port |

---

## HTTP API Reference

Derived directly from [src/server.c](src/server.c):

| Endpoint | Method | Request / Response |
| :--- | :--- | :--- |
| `/` | `GET` | Serves embedded single-file HTML/CSS/JS grid chat UI (`text/html; charset=utf-8`, `Cache-Control: no-store`). |
| `/health` | `GET` | Returns JSON: `{"status":"ok","model":...,"device":...,"sdot":bool,"layers":u32,"dim":u32,"max_seq_len":u32,"gpu_mb":f64}` plus `"expert_hit_rate"` and `"cache_mb"` when running an MoE (`"MALI" v2`) model. |
| `/api/chat` | `POST` | JSON body: `messages` (`[{role, content}]`) or `prompt`, plus optional `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `max_tokens` (capped at `4096`), `think` (`true`/`false`). Streams `text/event-stream` events: `stats` (`phase`, `tokens`, `ms`, `tok_s`), `token` (`text`, `id`, `decode_tok_s`, `tokens` — UTF-8 boundary buffered), and `done` (`prompt_tokens`, `gen_tokens`, `prefill_tok_s`, `decode_tok_s`). |
| `/api/reset` | `POST` | Clears KV / DeltaNet prefix cache and returns `{"reset":true}`. |
| `*` | `OPTIONS` | CORS preflight (`204 No Content`). |

---

## Repository Layout

```text
mali-llm/
├── Makefile                    # Builds 20 .spv shaders, mali-llm, and bench_q4
├── src/
│   ├── vk_ctx.{h,c}            # Vulkan 1.3 compute context, HOST_CACHED buffers, timestamp queries
│   ├── ufs_stream.{h,c}        # 4 KB-aligned O_DIRECT pread() file streamer
│   ├── engram_stream.{h,c}     # Async 4-thread O_DIRECT IQ4_NL Engram prefetcher ("MENG" v1)
│   ├── expert_cache.{h,c}      # Multi-slab (<=1700 MB/slab) GPU LRU expert cache + warm-start
│   ├── tokenizer.{h,c}         # Zero-JSON byte-level BPE + ChatML special tokens ("MTOK" v1)
│   ├── sampler.{h,c}           # Greedy / top-k / top-p / min-p / presence & repeat penalties
│   ├── model_qwen3.{h,c}       # Phase 1 Qwen3-4B (decode + SDOT batched prefill + FlashDecoding)
│   ├── model_qwen4.{h,c}       # Phase 2 Qwen4-35B-A3B (DeltaNet + QSA + 4-branch HC + MoE + Engram)
│   ├── server.{h,c}            # POSIX TCP HTTP+SSE server, UTF-8 boundary buffer, embedded grid UI
│   ├── main.c                  # CLI + "MALI" v1/v2 auto-dispatch + prefix/snapshot cache hygiene
│   └── bench_q4.c              # Standalone [9728x2560] split Q4_0 MatVec microbenchmark
├── shaders/                    # 20 Vulkan 1.3 GLSL compute shaders (see docs/architecture.md)
├── packer/
│   ├── pack_qwen3.py           # Native safetensors -> MALI v1 + MTOK v1 packer (stdlib + numpy)
│   ├── pack_qwen4.py           # Native GGUF v2/v3 -> MALI v2 split packer + --inspect / --dry-run
│   └── requirements.txt        # Python packer dependencies (numpy only)
└── docs/
    ├── architecture.md         # Engine layering, binary formats, shader inventory, Path B design
    ├── mali-vulkan-notes.md    # Mali-G720 MC7 silicon/driver findings and workarounds
    ├── benchmarks.md           # Full benchmark tables and reproduction guide
    └── qwen4-packing.md        # Storage budget math and Stage 2.6 GGUF inspection/packing workflow
```

---

## Limitations & Roadmap

- **Tested hardware scope:** Tuned and measured on a single device (Xiaomi 15T / Mali-G720 MC7 / Vulkan 1.3.278 `r49p1`). Other Vulkan 1.3 GPUs with `shaderFloat16` and `storageBuffer16BitAccess` can run it, though workgroup sizes (`local_size_x = 16`) are specialized for 16-lane Mali Valhall subgroups.
- **Stage 2.6 (Next):** Inspect a real quantized Qwen4-35B-A3B GGUF header (verifying exact tensor naming, BF16/FP16 sensitive tensors, `blk.40` MTP head presence, and `per_layer_token_embd.weight` dtype), complete final tensor mapping in [packer/pack_qwen4.py](packer/pack_qwen4.py), and benchmark real Qwen4-35B-A3B end-to-end on-device.
- **Future exploration:** Batched prefill for `model_qwen4.c`, `io_uring` async queues for UFS 4.1 expert prefetching, and speculative decoding / lightweight draft heads to amortize dense decode bandwidth.
- **Server security scope:** The embedded HTTP server binds `127.0.0.1` by default with zero authentication and is intended strictly for local loopback use (see [SECURITY.md](SECURITY.md)).

---

## License

MIT License — see [LICENSE](LICENSE).
