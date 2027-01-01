#ifndef MALI_MODEL_MINICPM5_H
#define MALI_MODEL_MINICPM5_H

#include "model_qwen3.h"
#include "sampler.h"
#include "vk_ctx.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MINICPM5_MAX_PREFILL_BATCH 64u
#define MINICPM5_ATTN_MAX_SPLITS   32u

#define MALI_V3_ARCH_MINICPM5    1u
#define MALI_V3_FLAG_QK_NORM     (1u << 0)
#define MALI_V3_FLAG_TIE_EMBED   (1u << 1)
#define MALI_V3_FLAG_ADD_BOS_RAW (1u << 2)

#define MALI_QUANT_Q4_0          0u
#define MALI_QUANT_Q8_0          1u

typedef struct __attribute__((packed)) {
    char     magic[4];         /* "MALI" */
    uint32_t version;          /* 3 */
    uint32_t arch_id;          /* 1 = MiniCPM5 / LlamaForCausalLM */
    uint32_t flags;            /* MALI_V3_FLAG_* */
    uint32_t quant_type;       /* 0 = Q4_0, 1 = Q8_0 (layer projections) */
    uint32_t lm_head_quant;    /* 0 = Q4_0, 1 = Q8_0 (lm_head projection) */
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
    uint64_t total_file_bytes; /* exact expected file size */
    uint32_t header_crc32;     /* CRC32 of header + sampled payload */
    char     model_name[64];   /* NUL-terminated identifier */
} MaliV3Header;

typedef struct {
    MaliV3Header hdr;
    uint32_t     max_seq_len;
} MiniCPM5Config;

/* Per-layer CPU mmap pointers (used when use_cpu == true) */
typedef struct {
    const float    *in_ln;
    const float    *post_ln;
    const uint32_t *proj_q[7];
    const uint16_t *proj_s[7];
    uint16_t       *k_cache; /* [max_seq_len * kv_dim] FP16 */
    uint16_t       *v_cache; /* [max_seq_len * kv_dim] FP16 */
} MiniCPM5CpuLayer;

/* Per-layer Vulkan GPU buffers & pre-bound descriptor sets */
typedef struct {
    VkBuf w_buf;
    VkBuf kv_buf;

    VkDescriptorSet ds_in_ln;
    VkDescriptorSet ds_in_ln_q8;
    VkDescriptorSet ds_q_proj;
    VkDescriptorSet ds_k_proj;
    VkDescriptorSet ds_v_proj;
    VkDescriptorSet ds_q_mm;
    VkDescriptorSet ds_k_mm;
    VkDescriptorSet ds_v_mm;
    VkDescriptorSet ds_rope_kv;
    VkDescriptorSet ds_attn;
    VkDescriptorSet ds_attn_split8;
    VkDescriptorSet ds_o_proj;
    VkDescriptorSet ds_o_mm;
    VkDescriptorSet ds_post_add_ln;
    VkDescriptorSet ds_post_add_ln_q8;
    VkDescriptorSet ds_gate_proj;
    VkDescriptorSet ds_up_proj;
    VkDescriptorSet ds_gate_up_swiglu;
    VkDescriptorSet ds_gate_up_swiglu_sdot;
    VkDescriptorSet ds_gate_mm;
    VkDescriptorSet ds_up_mm;
    VkDescriptorSet ds_down_proj;
    VkDescriptorSet ds_down_mm;
    VkDescriptorSet ds_next_add_ln;
    VkDescriptorSet ds_next_add_ln_q8;
} MiniCPM5GpuLayer;

/* Simple persistent pthread pool for fast multi-core CPU reference inference */
typedef struct {
    pthread_t       *threads;
    uint32_t         n_threads;
    pthread_mutex_t  mu;
    pthread_cond_t   cv_start;
    pthread_cond_t   cv_done;
    bool             stop;
    uint64_t         job_gen;
    uint32_t         active_workers;

    /* Current MatVec job */
    const uint32_t  *q_ptr;
    const uint16_t  *s_ptr;
    const float     *x_ptr;
    float           *y_ptr;
    uint32_t         M;
    uint32_t         K;
    uint32_t         qtype;
} CpuThreadPool;

typedef struct {
    VkCtx          *vk;        /* NULL in CPU-only mode */
    bool            use_cpu;
    MiniCPM5Config  cfg;

    /* Empirical optimization flags (tunable for A/B benchmarks on Mali-G720) */
    bool opt_fused_swiglu;     /* default: true */
    bool opt_sdot_decode;      /* default: true when SDOT available (empirically faster on Mali-G720) */
    bool opt_flash_dec;        /* default: true (GQA-8 FlashDecoding at pos >= 64) */
    bool opt_wide_o_proj;      /* default: true */
    bool opt_wide_down_proj;   /* default: true */
    bool opt_wide_all;         /* default: true (Split-K=4 on qkv, gate/up, lm_head) */
    bool opt_fast_matmul;      /* default: true (matmul_q4_fast with x_bias trick) */

    /* mmap of MALI v3 binary (zero-copy CPU FP16 embed_tokens + CPU weights) */
    int             mmap_fd;
    const uint8_t  *mmap_base;
    size_t          mmap_size;
    const uint16_t *embed_f16;

    /* CPU backend state */
    const uint32_t   *cpu_lm_q;
    const uint16_t   *cpu_lm_s;
    const float      *cpu_final_norm;
    MiniCPM5CpuLayer *cpu_layers;
    float            *cpu_x;
    float            *cpu_xb;
    float            *cpu_q;
    float            *cpu_k;
    float            *cpu_v;
    float            *cpu_attn_out;
    float            *cpu_gate;
    float            *cpu_up;
    float            *cpu_logits;
    CpuThreadPool     cpu_pool;
    uint32_t          cpu_threads;

    /* GPU Vulkan pipelines */
    VkPipe pipe_matvec_q4;
    VkPipe pipe_matvec_q4_wide;
    VkPipe pipe_matvec_q4_sdot;
    VkPipe pipe_matvec_q4_sdot_wide;
    VkPipe pipe_matvec_q4_sdot_swiglu_wide;
    VkPipe pipe_matvec_q4_swiglu;
    VkPipe pipe_matvec_q8;
    VkPipe pipe_matvec_q8_wide;
    VkPipe pipe_matvec_q8_swiglu;
    VkPipe pipe_matvec_q8_swiglu_wide;
    VkPipe pipe_quantize_q8;
    VkPipe pipe_matmul_q4;
    VkPipe pipe_matmul_q4_fast;
    VkPipe pipe_matmul_q8;
    VkPipe pipe_add_rmsnorm;
    VkPipe pipe_add_rmsnorm_q8;
    VkPipe pipe_rope_kv;
    VkPipe pipe_attn;
    VkPipe pipe_attn_split8;
    VkPipe pipe_attn_reduce;
    VkPipe pipe_swiglu;
    VkPipe pipe_swiglu_q8;

    /* Global GPU weights (lm_head + final_norm) */
    VkBuf b_global_w;

    /* Per-layer GPU weights + KV caches */
    MiniCPM5GpuLayer *layers;

    /* GPU activation scratch buffers */
    VkBuf b_x;
    VkBuf b_xb;
    VkBuf b_q;
    VkBuf b_k;
    VkBuf b_v;
    VkBuf b_attn_out;
    VkBuf b_gate;
    VkBuf b_up;
    VkBuf b_logits;
    VkBuf b_xq8;
    VkBuf b_xscales;
    VkBuf b_attn_part_o;
    VkBuf b_attn_part_ml;

    /* Shared GPU descriptor sets */
    VkDescriptorSet ds_q8_xb;
    VkDescriptorSet ds_q8_attn;
    VkDescriptorSet ds_q8_gate;
    VkDescriptorSet ds_attn_reduce;
    VkDescriptorSet ds_swiglu;
    VkDescriptorSet ds_swiglu_q8;
    VkDescriptorSet ds_final_add_ln;
    VkDescriptorSet ds_final_add_ln_q8;
    VkDescriptorSet ds_lm_head;
    VkDescriptorSet ds_lm_head_sdot;
} MiniCPM5Model;

/* Load MiniCPM5-2B ("MALI" v3) on GPU Vulkan (use_cpu=false) or multi-core CPU (use_cpu=true). */
int  minicpm5_load(MiniCPM5Model *m, VkCtx *vk, const char *model_path,
                   const char *shader_dir, uint32_t max_seq_len, bool use_cpu);
void minicpm5_free(MiniCPM5Model *m);

/* Clear KV cache (reset conversation state). */
void minicpm5_reset_kv(MiniCPM5Model *m);

/* Single-token forward pass at position `pos` (0-based). Pass prof=NULL for zero overhead. */
const float *minicpm5_forward(MiniCPM5Model *m, uint32_t token_id, uint32_t pos,
                              bool compute_logits, ProfStats *prof);

/* Batched prompt prefill for 1 <= n_tokens <= MINICPM5_MAX_PREFILL_BATCH starting at pos_start. */
const float *minicpm5_forward_batch(MiniCPM5Model *m, const uint32_t *token_ids,
                                    uint32_t n_tokens, uint32_t pos_start,
                                    bool compute_logits, ProfStats *prof);

/* IEEE 754 FP32 -> FP16 helper (for CPU KV cache) */
uint16_t fp32_to_fp16(float v);

#endif /* MALI_MODEL_MINICPM5_H */
