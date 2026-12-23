# Qwen4-35B-A3B Storage Budget & Packing Guide (Stage 2.6)

> **Status:** The `"MALI" v2` engine, shaders, UFS 4.1 `O_DIRECT` streamers, and `packer/pack_qwen4.py` GGUF v2/v3 parser + Q4_0 repacker are verified through Stage 2.5 (synthetic parity + real UFS 4.1 microbenchmarks). Real Qwen4-35B-A3B checkpoints have **not** been downloaded or mapped yet — always run `--inspect` first to verify exact tensor names against real metadata.

---

## 1. Storage Budget on 256 GB UFS 4.1 (`112 GB` Free)

Measured on Xiaomi 15T (`/dev/block/dm-67`, `233G` usable, `120G` used, `112G` free after clearing `.hf_cache`):

| Artifact | Estimated Size | Notes |
| :--- | :---: | :--- |
| Raw BF16 checkpoint (DO NOT download on-device) | `~114 GB` | Exceeds `112 GB` free — will not fit on-phone |
| Quantized source GGUF (`Q4_0`/`Q4_K` + `IQ4_NL` Engram) | `~30–36 GB` | Fits comfortably for on-device conversion |
| Output: `qwen4_backbone.bin` | `~2.3–3.0 GB` | FP16 `embed_tokens` (`~1.02 GB`, `mmap`'d on CPU) + Q4_0 `lm_head` + dense/DeltaNet/QSA/HC/router/shared-expert |
| Output: `qwen4_experts.bin` | `~18.12 GB` | `40 × 256 = 10,240` experts × `1,769,472 B` (`432 × 4 KB` pages exact) |
| Output: `qwen4_engram.bin` | `~11.52 GB` | Layer-2 PLE/Engram (`~20.5B` params at `IQ4_NL`) |
| Output: `qwen4_tok.bin` | `~5 MB` | `"MTOK" v1` supporting `248,320` padded vocab |
| **Peak during on-device pack** | **`~62–70 GB`** | Leaves **`~42–50 GB` headroom** inside `112 GB` free |
| **Steady-state after deleting source GGUF** | **`~32–34 GB`** | Leaves **`~78–80 GB` free** |

`packer/pack_qwen4.py` enforces a built-in free-space guard (`< 38 GB` aborts before writing).

---

## 2. Verified `packer/pack_qwen4.py` CLI Flags

Derived directly from [packer/pack_qwen4.py](../packer/pack_qwen4.py):

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--inspect <GGUF>` | — | Parse GGUF v2/v3 header, print `general.architecture`, metadata keys, sample tensor names/shapes/types, and free-space budget, then exit. |
| `--from-gguf <GGUF>` | — | Source quantized GGUF path. |
| `--out-dir <DIR>` | `qwen4_mali` | Output directory for split `"MALI" v2` files (`qwen4_tok.bin`, etc.). |
| `--dry-run` | `false` | Inspect GGUF tensor map & disk budget without writing output files. |
| `--delete-source` | `false` | Guarded cleanup flag (skipped until full verified pack completes). |

Dependencies: Python 3 stdlib + `numpy` (`packer/requirements.txt`). No `safetensors`, `torch`, `transformers`, or Rust build toolchains required.

---

## 3. Safe Stage 2.6 Packing Workflow

Never guess unverified tensor names, quantization dtypes, or auxiliary heads. Follow this sequence when a real quantized Qwen4-35B-A3B GGUF becomes available:

### Step 1: Probe the GGUF Header Before Full Download
Before pulling `~30–36 GB`, fetch only the leading header (e.g., first few MB via an HTTP `Range` request with `curl -r 0-16777215`) or inspect an already-downloaded file locally:

```bash
python3 packer/pack_qwen4.py --inspect path/to/qwen4-35b-a3b-q4.gguf
```

### Step 2: Verify Critical Schema Details from `--inspect` Output
Check and record:
1. **Exact tensor naming** for DeltaNet (`a`, `b`, `z`, `q/k/v/o`), QSA (`q/k/v/o`, QK-Norms, block indexer `idx_q`/`idx_k`), 4-branch HC residual gates, MoE router, shared expert, and routed experts (`ffn_*_exps`).
2. **Sensitive tensor dtypes:** Confirm norms, routers, HC gates, and DeltaNet `a`/`b` weights remain FP32/FP16/BF16 (not overly quantized).
3. **`blk.40` / MTP head check:** Identify whether the GGUF includes a Multi-Token Prediction (`blk.40`) head and verify it is either cleanly skipped or explicitly handled rather than miscounted as a 41st decoder layer.
4. **Engram / PLE tensor (`per_layer_token_embd.weight` or equivalent):** Verify exact tensor name, shape, quantization type (`IQ4_NL` vs. `Q4_0`/other), table count, and hash/lookup metadata.

### Step 3: Dry-Run & Convert
```bash
# Dry-run layout & free-space check
python3 packer/pack_qwen4.py --from-gguf path/to/qwen4-35b-a3b-q4.gguf --dry-run

# Pack split MALI v2 files
python3 packer/pack_qwen4.py --from-gguf path/to/qwen4-35b-a3b-q4.gguf --out-dir ./qwen4_mali
```

### Alternative: PC-Side Conversion + Push to Device
If desktop download/CPU conversion is faster, run `packer/pack_qwen4.py` on a workstation and push the `~32–34 GB` split directory (`qwen4_backbone.bin`, `qwen4_experts.bin`, `qwen4_engram.bin`, `qwen4_tok.bin`) directly to the phone via `adb push` or Termux `rsync`/SSH, avoiding temporary double storage on-device altogether.

### Step 4: Launch with Explicit Unified-RAM Budget
```bash
./mali-llm -m qwen4_mali/qwen4_backbone.bin \
  --expert-budget-mb 3200 \
  --hot-cache qwen4_hot_experts.bin \
  --min-p 0.05 --presence-penalty 0.5 \
  --serve
```
