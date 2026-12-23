#ifndef MALI_MODEL_QWEN3_H
#define MALI_MODEL_QWEN3_H

#include "vk_ctx.h"
#include "ufs_stream.h"
#include "sampler.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define QWEN3_MAX_PREFILL_BATCH 64u
#define QWEN3_ATTN_MAX_SPLITS   16u

typedef struct {
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
    uint32_t max_seq_len;
} Qwen3Config;

typedef struct {
    VkBuf w_buf;   /* per-layer norms + 7 Q4_0 projections (<< 2 GB) */
    VkBuf kv_buf;  /* per-layer FP16 K cache + V cache */

    VkDescriptorSet ds_in_ln;       /* used for layer 0 initial rmsnorm */
    VkDescriptorSet ds_q_proj;
    VkDescriptorSet ds_k_proj;
    VkDescriptorSet ds_v_proj;
    VkDescriptorSet ds_q_mm;        /* SDOT batched Q4_0 x Q8_0 matmul */
    VkDescriptorSet ds_k_mm;
    VkDescriptorSet ds_v_mm;
    VkDescriptorSet ds_qknorm_rope; /* fused QK-Norm + RoPE + FP16 KV append */
    VkDescriptorSet ds_attn;
    VkDescriptorSet ds_attn_split;  /* GQA-shared FlashDecoding Pass 1 */
    VkDescriptorSet ds_o_proj;
    VkDescriptorSet ds_o_mm;
    VkDescriptorSet ds_post_add_ln; /* fused x += xb; xb = rmsnorm(x, post_attn_ln) */
    VkDescriptorSet ds_gate_proj;
    VkDescriptorSet ds_up_proj;
    VkDescriptorSet ds_gate_mm;
    VkDescriptorSet ds_up_mm;
    VkDescriptorSet ds_down_proj;
    VkDescriptorSet ds_down_mm;
    VkDescriptorSet ds_next_add_ln; /* fused x += xb; xb = rmsnorm(x, next_layer.input_ln) */
} Qwen3Layer;

typedef struct {
    VkCtx      *vk;
    Qwen3Config cfg;

    /* mmap of model file for zero-copy CPU FP16 embed_tokens lookup */
    int             mmap_fd;
    const uint8_t  *mmap_base;
    size_t          mmap_size;
    const uint16_t *embed_f16;

    /* Compute pipelines */
    VkPipe pipe_matvec;
    VkPipe pipe_matvec_wide;
    VkPipe pipe_quantize_q8;
    VkPipe pipe_matmul;
    VkPipe pipe_add_rmsnorm;
    VkPipe pipe_qknorm_rope;
    VkPipe pipe_attn;
    VkPipe pipe_attn_split;
    VkPipe pipe_attn_reduce;
    VkPipe pipe_swiglu;

    /* Global weights (LM head Q4_0 + final RMSNorm) */
    VkBuf b_global_w;

    /* Per-layer weights, KV caches, and descriptor sets */
    Qwen3Layer *layers;

    /* Activation scratch buffers (unified memory; b_x and b_logits CPU-cached) */
    VkBuf b_x;
    VkBuf b_xb;
    VkBuf b_q;
    VkBuf b_k;
    VkBuf b_v;
    VkBuf b_attn_out;
    VkBuf b_gate;
    VkBuf b_up;
    VkBuf b_logits;

    /* Q8_0 batched activation scratch + FlashDecoding split scratch (< 1 MB total) */
    VkBuf b_xq8;
    VkBuf b_xscales;
    VkBuf b_attn_part_o;
    VkBuf b_attn_part_ml;

    /* Shared descriptor sets */
    VkDescriptorSet ds_q8_xb;
    VkDescriptorSet ds_q8_attn;
    VkDescriptorSet ds_q8_gate;
    VkDescriptorSet ds_attn_reduce;
    VkDescriptorSet ds_swiglu;
    VkDescriptorSet ds_final_add_ln; /* fused x += xb; xb = rmsnorm(x, final_norm) */
    VkDescriptorSet ds_lm_head;
} Qwen3Model;

typedef enum {
    PROF_EMBED = 0,
    PROF_RMSNORM_RES,
    PROF_QKV_PROJ,
    PROF_QKNORM_ROPE,
    PROF_ATTN,
    PROF_O_PROJ,
    PROF_GATE_UP,
    PROF_SWIGLU,
    PROF_DOWN_PROJ,
    PROF_FINAL_LM_HEAD,
    PROF_SAMPLE,
    PROF_COUNT
} ProfBucket;

typedef struct {
    double   ms[PROF_COUNT];
    double   wall_ms;
    uint32_t tokens;
    uint32_t calls;
    bool     gpu_timestamps;
} ProfStats;

/* Load Qwen3 Q4_0 model from 4 KB-aligned "MALI" v1 binary. */
int  qwen3_load(Qwen3Model *m, VkCtx *vk, const char *model_path,
                const char *shader_dir, uint32_t max_seq_len);
void qwen3_free(Qwen3Model *m);

/* Clear KV cache (reset conversation state). */
void qwen3_reset_kv(Qwen3Model *m);

/* Single-token forward pass at position `pos` (0-based).
 * If `compute_logits` is true, runs final RMSNorm + LM head and returns pointer
 * to `cfg.vocab_size` FP32 logits in unified memory.
 * If false (prompt prefill intermediate tokens), skips LM head and returns NULL. */
const float *qwen3_forward(Qwen3Model *m, uint32_t token_id, uint32_t pos,
                           bool compute_logits);

/* Profiled variant accumulating per-bucket GPU timestamps (or CPU fallback).
 * Zero overhead on qwen3_forward() when profiling is disabled. */
const float *qwen3_forward_prof(Qwen3Model *m, uint32_t token_id, uint32_t pos,
                                bool compute_logits, ProfStats *prof);

/* Batched prompt prefill for 1 <= n_tokens <= QWEN3_MAX_PREFILL_BATCH starting at pos_start.
 * Uses matmul_q4.comp when n_tokens >= 4 (falling back to single-token decode for < 4).
 * If compute_logits is true, returns logits for the FINAL token (token index n_tokens - 1).
 * Pass prof = NULL for zero profiling overhead. */
const float *qwen3_forward_batch(Qwen3Model *m, const uint32_t *token_ids,
                                 uint32_t n_tokens, uint32_t pos_start,
                                 bool compute_logits, ProfStats *prof);

void prof_print(const char *label, const ProfStats *prof);

/* Sampling (delegates to shared sampler.h) */
uint32_t qwen3_sample(Qwen3Model *m, Sampler *s, const float *logits,
                      const uint32_t *recent_tokens, size_t num_recent);

/* IEEE 754 FP16 <-> FP32 helper exposed for tests */
float fp16_to_fp32(uint16_t h);

#endif /* MALI_MODEL_QWEN3_H */
