#ifndef MALI_MODEL_QWEN4_H
#define MALI_MODEL_QWEN4_H

#include "engram_stream.h"
#include "expert_cache.h"
#include "sampler.h"
#include "vk_ctx.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct __attribute__((packed)) {
    char     magic[4];         /* "MALI" */
    uint32_t version;          /* 2 */
    uint32_t n_layers;         /* 40 */
    uint32_t cycle_len;        /* 4 (3 DeltaNet + 1 QSA) */
    uint32_t dim;              /* 2048 */
    uint32_t vocab_size;       /* 248320 */
    uint32_t n_branches;       /* 4 */
    uint32_t hc_rank;          /* 256 */

    /* Gated DeltaNet */
    uint32_t dn_v_heads;       /* 32 */
    uint32_t dn_qk_heads;      /* 16 */
    uint32_t dn_head_dim;      /* 128 */
    uint32_t dn_gate_mode;     /* 0 = sigmoid, 1 = silu */

    /* QSA (Qwen Sparse Attention) */
    uint32_t qsa_heads;        /* 16 */
    uint32_t qsa_kv_heads;     /* 2 */
    uint32_t qsa_head_dim;     /* 256 */
    uint32_t qsa_rope_dim;     /* 64 */
    uint32_t qsa_idx_heads;    /* 4 */
    uint32_t qsa_idx_dim;      /* 128 */
    uint32_t qsa_block_size;   /* 4 */
    uint32_t qsa_max_blocks;   /* 512 */

    /* MoE */
    uint32_t moe_num_experts;  /* 256 */
    uint32_t moe_top_k;        /* 8 */
    uint32_t moe_inter_dim;    /* 512 */
    uint32_t shared_inter_dim; /* 512 */
    uint32_t moe_norm_topk;    /* 1 */
    uint64_t expert_bytes;     /* exact 4 KB-aligned size per routed expert */

    /* Engram / PLE */
    uint32_t engram_layer;     /* 2 (0xFFFFFFFF if disabled) */
    uint32_t engram_dim;       /* 2048 */

    float    rope_theta;       /* 1000000.0 */
    float    rms_eps;          /* 1e-6 */
} MaliV2Header;

typedef struct {
    MaliV2Header hdr;
    uint32_t     max_seq_len;
} Qwen4Config;

typedef struct {
    double   embed_ms;
    double   hc_ms;
    double   deltanet_ms;
    double   qsa_ms;
    double   moe_route_ms;
    double   moe_ffn_ms;
    double   final_lm_ms;
    double   sample_ms;
    double   engram_ufs_ms;
    double   expert_ufs_ms;
    double   expert_hit_rate;
    double   cache_mb;
    double   wall_ms;
    uint32_t tokens;
} Qwen4ProfStats;

typedef struct {
    bool is_qsa;

    VkBuf w_buf;        /* per-layer backbone weights (norms, HC gates, seq mixer, router, shared expert) */
    VkBuf state_buf;    /* DeltaNet FP32 recurrent state OR QSA FP16 KV + idx K cache */

    /* Hyper-connection residual + norm */
    VkDescriptorSet ds_hc_attn_pre;
    VkDescriptorSet ds_hc_attn_post;
    VkDescriptorSet ds_hc_moe_pre;
    VkDescriptorSet ds_hc_moe_post;

    /* DeltaNet sets (used when !is_qsa) */
    VkDescriptorSet ds_dn_q;
    VkDescriptorSet ds_dn_k;
    VkDescriptorSet ds_dn_v;
    VkDescriptorSet ds_dn_z;
    VkDescriptorSet ds_dn_a;
    VkDescriptorSet ds_dn_b;
    VkDescriptorSet ds_dn_step;
    VkDescriptorSet ds_dn_o;

    /* QSA sets (used when is_qsa) */
    VkDescriptorSet ds_qsa_q;
    VkDescriptorSet ds_qsa_k;
    VkDescriptorSet ds_qsa_v;
    VkDescriptorSet ds_qsa_rope;
    VkDescriptorSet ds_qsa_idx_q;
    VkDescriptorSet ds_qsa_idx_k;
    VkDescriptorSet ds_qsa_index;
    VkDescriptorSet ds_qsa_attn;
    VkDescriptorSet ds_qsa_o;

    /* MoE router + shared expert */
    VkDescriptorSet ds_router;
    VkDescriptorSet ds_sh_gate;
    VkDescriptorSet ds_sh_up;
    VkDescriptorSet ds_sh_down;
} Qwen4Layer;

typedef struct {
    VkCtx       *vk;
    Qwen4Config  cfg;

    /* mmap of qwen4_backbone.bin for zero-GPU-RAM FP16 embed_tokens */
    int             mmap_fd;
    const uint8_t  *mmap_base;
    size_t          mmap_size;
    const uint16_t *embed_f16;

    /* UFS 4.1 O_DIRECT streaming pools */
    ExpertCache  ecache;
    bool         has_ecache;
    EngramStream engram;
    bool         has_engram;

    /* Routed expert intra-slot offsets (in uvec4 and float16_t units) */
    uint32_t exp_gate_q_u4, exp_gate_s_f16;
    uint32_t exp_up_q_u4,   exp_up_s_f16;
    uint32_t exp_dn_q_u4,   exp_dn_s_f16;

    /* Compute pipelines */
    VkPipe pipe_matvec;
    VkPipe pipe_matvec_off;
    VkPipe pipe_dense_mv;
    VkPipe pipe_hc;
    VkPipe pipe_deltanet;
    VkPipe pipe_qsa_rope;
    VkPipe pipe_qsa_index;
    VkPipe pipe_qsa_attn;
    VkPipe pipe_moe_route;
    VkPipe pipe_swiglu;

    /* Global weights (lm_head + final_norm + hc_collapse + optional engram_proj) */
    VkBuf b_global_w;
    bool  has_engram_proj;

    Qwen4Layer *layers;

    /* Activation buffers */
    VkBuf b_x;            /* CPU-cached [dim] */
    VkBuf b_hc_h;         /* [4 * dim] 4-branch residual streams */
    VkBuf b_xb;           /* [dim] */
    VkBuf b_seq_out;      /* [dim] */
    VkBuf b_moe_out;      /* [dim] */
    VkBuf b_q;            /* max(dn_qk_dim, qsa_q_dim) */
    VkBuf b_k;            /* max(dn_qk_dim, qsa_kv_dim) */
    VkBuf b_v;            /* max(dn_v_dim, qsa_kv_dim) */
    VkBuf b_z;            /* [dn_v_dim] */
    VkBuf b_dn_decay;     /* [dn_v_heads] */
    VkBuf b_dn_beta;      /* [dn_v_heads] */
    VkBuf b_attn_out;     /* max(dn_v_dim, qsa_q_dim) */
    VkBuf b_idx_q;        /* [qsa_idx_heads * qsa_idx_dim] */
    VkBuf b_idx_k;        /* [qsa_idx_dim] */
    VkBuf b_idx_scores;   /* [max_blocks] */
    VkBuf b_idx_sel;      /* [1 + max_top_blocks] */
    VkBuf b_router_log;   /* [moe_num_experts] */
    VkBuf b_route_ids;    /* CPU-cached [moe_top_k] uint32 */
    VkBuf b_route_w;      /* CPU-cached [moe_top_k] float */
    VkBuf b_gate;         /* max(shared_inter_dim, moe_inter_dim) */
    VkBuf b_up;           /* max(shared_inter_dim, moe_inter_dim) */
    VkBuf b_engram;       /* CPU-cached [engram_dim] */
    VkBuf b_logits;       /* CPU-cached [vocab_size] */

    /* Per-slab descriptor sets for zero-churn routed expert matvec_q4_off */
    VkDescriptorSet ds_slab_gate[EXPERT_MAX_SLABS];
    VkDescriptorSet ds_slab_up[EXPERT_MAX_SLABS];
    VkDescriptorSet ds_slab_down[EXPERT_MAX_SLABS];

    /* Shared descriptor sets */
    VkDescriptorSet ds_hc_expand;
    VkDescriptorSet ds_hc_collapse;
    VkDescriptorSet ds_lm_head;
    VkDescriptorSet ds_moe_route;
    VkDescriptorSet ds_swiglu;
    VkDescriptorSet ds_engram_proj;
    VkDescriptorSet ds_engram_add;

    /* Token history for Engram n-gram hashing */
    uint32_t tok_m2;
    uint32_t tok_m1;

    /* DeltaNet-safe turn-boundary recurrent state snapshot */
    float   *dn_snapshot;
    size_t   dn_snapshot_bytes;
    uint32_t *snap_tokens;
    size_t   snap_len;
} Qwen4Model;

int  qwen4_load(Qwen4Model *m, VkCtx *vk, const char *backbone_path,
                const char *shader_dir, uint32_t max_seq_len,
                uint32_t expert_budget_mb, const char *hot_cache_path);
void qwen4_free(Qwen4Model *m);

/* Reset ALL DeltaNet recurrent states, QSA KV caches, Engram history, and snapshot. */
void qwen4_reset_state(Qwen4Model *m);

/* Snapshot/restore DeltaNet recurrent state at exact turn boundary (DeltaNet-safe prefix cache). */
void qwen4_snapshot_state(Qwen4Model *m, const uint32_t *tokens, size_t len);
bool qwen4_restore_snapshot(Qwen4Model *m);

/* Single-token forward pass at position `pos` (0-based). Pass prof = NULL for zero overhead. */
const float *qwen4_forward(Qwen4Model *m, uint32_t token_id, uint32_t pos,
                           bool compute_logits, Qwen4ProfStats *prof);

void qwen4_prof_print(const char *label, const Qwen4ProfStats *p);

#endif /* MALI_MODEL_QWEN4_H */
