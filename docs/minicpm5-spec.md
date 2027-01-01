# MiniCPM5-2B Integration Specification (`mali-llm`)

## 1. Verified Official Model Specification (`openbmb/MiniCPM5-2B`)

Verified directly from Hugging Face (`openbmb/MiniCPM5-2B`, Apache-2.0 license, `config.json`, `tokenizer.json`, `chat_template.jinja`, `model.safetensors.index.json`, and safetensors header):

| Parameter | Verified Value | Notes |
| :--- | :--- | :--- |
| Architecture | `LlamaForCausalLM` (`model_type: "llama"`) | Standard dense Transformer, zero biases, no QK-Norm, no muP scaling |
| Source checkpoint | `model-00000-of-00001.safetensors` | Single BF16 file, 381 tensors, `5,033,512,960` payload bytes (`2,516,756,480` params) |
| `num_hidden_layers` | `42` | |
| `hidden_size` (`dim`) | `2048` | Divisible by 32 & 128 |
| `intermediate_size` (`ffn_dim`) | `6144` | SwiGLU (`silu`), divisible by 32 & 128 |
| `num_attention_heads` (`n_heads`) | `16` | `q_dim = 2048` |
| `num_key_value_heads` (`n_kv_heads`) | `2` | **GQA 8:1**, `kv_dim = 256` |
| `head_dim` | `128` | NeoX split-half RoPE |
| `rope_theta` | `5,000,000.0` | `rope_scaling = null`, `max_position_embeddings = 131072` |
| `rms_norm_eps` | `1e-6` | Pre-attention and post-attention RMSNorm + final RMSNorm |
| `vocab_size` | `130560` | `130072` base BPE + `488` added/reserved tokens |
| `tie_word_embeddings` | `false` | Independent `model.embed_tokens.weight` and `lm_head.weight` |
| Special / Stop tokens | `bos=0 (<s>)`, `eos=[1 (</s>), 130073 (<|im_end|>)]`, `pad=1 (</s>)` | 32 active non-normalized added tokens (including `<think>=8`, `</think>=9`, `<|im_start|>=130072`, `<|im_end|>=130073`) |

### Per-Layer Tensor Shapes & Mathematical Operations

For each layer $l \in \{0, \dots, 41\}$:

1. **Input RMSNorm**:
   $$\hat{x} = \text{RMSNorm}(x, w_{\text{in}}) = \frac{x}{\sqrt{\frac{1}{D}\sum_{i=0}^{D-1} x_i^2 + \varepsilon}} \odot w_{\text{in}}, \quad w_{\text{in}} \in \mathbb{R}^{2048},\ \varepsilon = 10^{-6}$$
2. **QKV Projections (no bias)**:
   $$q = W_q \hat{x} \in \mathbb{R}^{2048},\quad k = W_k \hat{x} \in \mathbb{R}^{256},\quad v = W_v \hat{x} \in \mathbb{R}^{256}$$
   with $W_q \in \mathbb{R}^{2048 \times 2048}$, $W_k, W_v \in \mathbb{R}^{256 \times 2048}$.
3. **NeoX Split-Half RoPE (no QK-Norm)** at position $p$:
   For each head and pair $(i, i + d/2)$ with $d = 128$, $i \in [0, 63]$:
   $$\theta_i = p \cdot 5000000^{-2i/d}, \quad \begin{pmatrix} x'_i \\ x'_{i+d/2} \end{pmatrix} = \begin{pmatrix} \cos\theta_i & -\sin\theta_i \\ \sin\theta_i & \cos\theta_i \end{pmatrix} \begin{pmatrix} x_i \\ x_{i+d/2} \end{pmatrix}$$
   $k'$ and $v$ are stored into the FP16 KV cache at slot $p$ (`42 KB/token` total across all 42 layers).
4. **Causal GQA Attention (8:1)**:
   For query head $h \in [0, 15]$, KV head $h_{\text{kv}} = \lfloor h / 8 \rfloor$:
   $$o_h = \sum_{t=0}^{p} \text{softmax}_t\!\left(\frac{q_h^\top k_{h_{\text{kv}}, t}}{\sqrt{128}}\right) v_{h_{\text{kv}}, t}$$
5. **Output Projection + Residual**:
   $$x \leftarrow x + W_o o, \quad W_o \in \mathbb{R}^{2048 \times 2048}$$
6. **Post-Attention RMSNorm + SwiGLU MLP + Residual**:
   $$\hat{x}_2 = \text{RMSNorm}(x, w_{\text{post}}), \quad h = \text{SiLU}(W_{\text{gate}} \hat{x}_2) \odot (W_{\text{up}} \hat{x}_2)$$
   $$x \leftarrow x + W_{\text{down}} h, \quad W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{6144 \times 2048},\ W_{\text{down}} \in \mathbb{R}^{2048 \times 6144}$$
7. **Final Norm + Untied LM Head**:
   $$\text{logits} = W_{\text{lm}} \text{RMSNorm}(x, w_{\text{final}}) \in \mathbb{R}^{130560}$$

---

## 2. Quantization Tradeoff Analysis for Mali-G720 MC7 (12 GB LPDDR5X-8533)

Non-embedding weight count: `2,249,369,600` (`1,981,980,672` in 42 layers + `267,386,880` in `lm_head`). `embed_tokens` stays FP16 `mmap`'d on CPU (`534.8 MB` on disk, `0 MB` GPU).

| Format | Bits/Param | GPU Weights | Total Disk | Hardware Kernel Path | Tradeoff Summary |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Q4_0`** | `4.50` (`18 B / 32`) | **`1.265 GB`** | **`1.80 GB`** | Split Q4_0 `f16vec4` / fused SwiGLU decode + `SDOT` Q4×Q8 prefill | **Best decode speed & lowest RAM** (~2× less DRAM traffic than Q8_0) |
| **`Q4_0_Q8HEAD`** | `4.50` layers / `8.50` head | **`1.399 GB`** | **`1.93 GB`** | Q4_0 layers + Q8_0 `lm_head` (`SDOT`) | Higher logit fidelity over 130.5K vocab for only `+134 MB/tok` |
| **`Q8_0`** | `8.50` (`34 B / 32`) | **`2.390 GB`** | **`2.92 GB`** | Native int8 `SDOT` (`dotPacked4x8EXT`) decode + prefill | Near-FP16 numerical parity, zero nibble-unpack overhead, fits easily in 12 GB RAM |
| `Q5_0` *(rejected)* | `5.50` (`22 B / 32`) | `1.55 GB` | `2.08 GB` | Unaligned 5th-bit bit-twiddling breaks 3-op `SDOT` unpack | Worse ALU/bandwidth balance on Valhall than Q4_0+Q8head or Q8_0 |
| `FP16` / `BF16` *(ref only)* | `16.0` | `4.50 GB` | `5.03 GB` | Bandwidth-heavy (`~8 tok/s` ceiling), tight under Android ~4.2 GB free RAM | Kept intact as original safetensors reference checkpoint |

All three optimal formats (`q4_0`, `q4_0_q8head`, `q8_0`) are supported natively by `"MALI" v3` and benchmarked on the Xiaomi 15T.

---

## 3. Binary Formats (`"MALI" v3` & `"MTOK" v2`)

### 3.1 `"MALI" v3` Header (offset `0x0000`, padded to `4096` bytes)

Preserves `"MALI" v1` (Qwen3) and `"MALI" v2` (Qwen4) untouched.

```c
typedef struct __attribute__((packed)) {
    char     magic[4];         /* "MALI" */
    uint32_t version;          /* 3 */
    uint32_t arch_id;          /* 1 = MiniCPM5 / LlamaForCausalLM */
    uint32_t flags;            /* bit 0: has_qk_norm, bit 1: tie_embed, bit 2: add_bos_raw */
    uint32_t quant_type;       /* 0 = Q4_0, 1 = Q8_0 (layer weight quant) */
    uint32_t lm_head_quant;    /* 0 = Q4_0, 1 = Q8_0 (independent lm_head quant) */
    uint32_t n_layers;         /* 42 */
    uint32_t dim;              /* 2048 */
    uint32_t ffn_dim;          /* 6144 */
    uint32_t n_heads;          /* 16 */
    uint32_t n_kv_heads;       /* 2 */
    uint32_t head_dim;         /* 128 */
    uint32_t vocab_size;       /* 130560 */
    uint32_t max_pos_embed;    /* 131072 */
    float    rope_theta;       /* 5000000.0f */
    float    rms_eps;          /* 1e-6f */
    uint64_t total_file_bytes; /* exact expected size for truncation detection */
    uint32_t header_crc32;     /* CRC32 of header bytes [0..68) + sampled payload */
    char     model_name[64];   /* NUL-terminated ASCII identifier */
} MaliV3Header;
```

**4 KB-aligned payload layout (`0x1000`+):**
1. `embed_tokens`: FP16 `[vocab_size, dim]` (`mmap`'d read-only on CPU) → `pad4k`.
2. `lm_head`: split `lm_head_quant` (`quants` + `pad4k`, `scales` + `pad4k`).
3. `final_norm`: FP32 `[dim]` → `pad4k`.
4. Layers `0 .. n_layers - 1`:
   - Contiguous FP32 norms (`input_layernorm[dim]`, `post_attention_layernorm[dim]`, plus optional `q_norm[head_dim]`, `k_norm[head_dim]` iff `flags & 1`) → `pad4k`.
   - 7 projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), each stored as `quants` (`pad4k`) + `scales` (`pad4k`).

**Split Quantization Layouts (32-weight blocks):**
- **`Q4_0`**: `quants` = `uvec4[M, K/32]` (4 `uint32` words; word `w` packs weights `8w..8w+7` as 4-bit unsigned nibbles `round(x/s)+8` in `[0, 15]` LSB→MSB), `scales` = `float16_t[M, K/32]` (`max_abs / 7.0`). Identical to `"MALI" v1`.
- **`Q8_0`**: `quants` = `uvec4[M, K/32, 2]` (8 `uint32` words = 32 signed `int8` packed in even/odd order `[0,2,4,6]`, `[1,3,5,7]` per 8-element group, matching `quantize_q8.comp` directly for zero-unpack `dotPacked4x8EXT` `SDOT`!), `scales` = `float16_t[M, K/32]` (`max_abs / 127.0`).

### 3.2 `"MTOK" v2` Tokenizer Binary (Backwards-Compatible with `"MTOK" v1`)

- Version `1`: unchanged (`32`-byte header, `pretok_mode = 0`, `chat_mode = 0` for Qwen3/Qwen4).
- Version `2`: adds `uint32_t pretok_mode` (`1` = Llama3/MiniCPM5 `\p{N}{1,3}` + exact Unicode regex) and `uint32_t chat_mode` (`1` = MiniCPM5 ChatML with leading `<s>`, assistant `<think>\n\n</think>\n\n` normalization, and `<think>\n` generation prefix when `enable_thinking == true`).

---

## 4. Mali-G720 MC7 Kernel & Optimization Plan

1. **`shaders/rope_kv.comp`**: Fused split-half RoPE (no QK-Norm) + FP16 KV append (single dispatch for decode & batched prefill).
2. **`shaders/attn_gqa_split8.comp`**: GQA-8 FlashDecoding Pass 1 (`16 × 8 = 128` threads/WG; all 8 Q heads share 1 KV head in Mali-G720 L1 cache, up to `32` splits across the 7 cores).
3. **`shaders/matvec_q4_swiglu.comp`**: Fused Q4_0 `gate_proj + up_proj + SwiGLU` (eliminates 42 dispatches, 42 full barriers, and 42× duplicate `xb` reads + `gate`/`up` intermediate DRAM writes).
4. **`shaders/matvec_q8.comp` & `shaders/matmul_q8.comp`**: Native `SDOT` (`dotPacked4x8EXT`) Q8_0 MatVec and batched GEMM sharing `quantize_q8.comp` with zero bit-unpacking overhead.
5. **Empirical kernel selection**: Benchmark `matvec_q4` vs `matvec_q4_wide` vs `matvec_q4_sdot` vs `matvec_q4_swiglu`, plus `attn_gqa` vs `attn_gqa_split8` and prefill batch sizes (`T = 32 / 64`) directly on the Xiaomi 15T using `VK_QUERY_TYPE_TIMESTAMP`.
