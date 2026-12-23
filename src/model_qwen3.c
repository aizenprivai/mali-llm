#define _POSIX_C_SOURCE 200809L
#include "model_qwen3.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double q3_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
} MaliHeader;

static inline uint64_t align4k(uint64_t off) {
    return (off + 4095ULL) & ~4095ULL;
}

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;

    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            /* Subnormal */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

typedef struct {
    uint32_t M;
    uint32_t num_blocks;
} PcMatvec;

typedef struct {
    uint32_t M;
    uint32_t num_blocks;
    uint32_t T;
} PcMatmul;

typedef struct {
    uint32_t num_blocks;
    uint32_t T;
} PcQuantQ8;

typedef struct {
    uint32_t dim;
    float    eps;
    uint32_t mode;
    uint32_t tok_off;
} PcAddRmsNorm;

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    float    rope_theta;
    float    eps;
} PcQkNormRope;

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    float    scale;
} PcAttn;

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    float    scale;
    uint32_t num_splits;
} PcAttnSplit;

typedef struct {
    uint32_t n_heads;
    uint32_t num_splits;
} PcAttnReduce;

typedef struct {
    uint32_t n;
    uint32_t mode;
} PcSwiglu;

typedef struct {
    VkDeviceSize q_off;
    VkDeviceSize q_len;
    VkDeviceSize s_off;
    VkDeviceSize s_len;
} ProjSlice;

static VkDeviceSize q4_quants_bytes(uint32_t M, uint32_t K) {
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * 16ULL;
}

static VkDeviceSize q4_scales_bytes(uint32_t M, uint32_t K) {
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * 2ULL;
}

static int bind_matvec(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                       VkBuffer w_buf, const ProjSlice *ps,
                       const VkBuf *in_buf, const VkBuf *out_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[4]     = { w_buf, w_buf, in_buf->buf, out_buf->buf };
    VkDeviceSize offs[4] = { ps->q_off, ps->s_off, 0, 0 };
    VkDeviceSize rngs[4] = { ps->q_len, ps->s_len, in_buf->size, out_buf->size };
    vk_dset_bind(vk, *out_ds, 4, bufs, offs, rngs);
    return 0;
}

static int bind_matmul_sdot(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                            VkBuffer w_buf, const ProjSlice *ps,
                            const VkBuf *xq8_buf, const VkBuf *xsc_buf,
                            const VkBuf *out_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[5]     = { w_buf, w_buf, xq8_buf->buf, xsc_buf->buf, out_buf->buf };
    VkDeviceSize offs[5] = { ps->q_off, ps->s_off, 0, 0, 0 };
    VkDeviceSize rngs[5] = { ps->q_len, ps->s_len, xq8_buf->size, xsc_buf->size, out_buf->size };
    vk_dset_bind(vk, *out_ds, 5, bufs, offs, rngs);
    return 0;
}

static int bind_quant_q8(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                         const VkBuf *in_buf, const VkBuf *xq8_buf, const VkBuf *xsc_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[3]     = { in_buf->buf, xq8_buf->buf, xsc_buf->buf };
    VkDeviceSize rngs[3] = { in_buf->size, xq8_buf->size, xsc_buf->size };
    vk_dset_bind(vk, *out_ds, 3, bufs, NULL, rngs);
    return 0;
}

static int bind_add_rmsnorm(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                            const VkBuf *x_buf, const VkBuf *r_buf,
                            VkBuffer w_buf, VkDeviceSize w_off, VkDeviceSize w_len,
                            const VkBuf *y_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[4]     = { x_buf->buf, r_buf->buf, w_buf, y_buf->buf };
    VkDeviceSize offs[4] = { 0, 0, w_off, 0 };
    VkDeviceSize rngs[4] = { x_buf->size, r_buf->size, w_len, y_buf->size };
    vk_dset_bind(vk, *out_ds, 4, bufs, offs, rngs);
    return 0;
}

int qwen3_load(Qwen3Model *m, VkCtx *vk, const char *model_path,
               const char *shader_dir, uint32_t max_seq_len) {
    memset(m, 0, sizeof(*m));
    m->vk = vk;
    m->mmap_fd = -1;

    if (!shader_dir || !shader_dir[0]) shader_dir = "shaders";
    if (max_seq_len == 0) max_seq_len = 4096;

    /* 1. Open via UfsStream for aligned pread() weight loading */
    UfsStream ufs;
    if (ufs_stream_open(&ufs, model_path, false) != 0) {
        return -1;
    }

    MaliHeader hdr;
    if (ufs_pread(&ufs, &hdr, sizeof(hdr), 0) != 0) {
        ufs_stream_close(&ufs);
        return -1;
    }
    if (memcmp(hdr.magic, "MALI", 4) != 0 || hdr.version != 1) {
        fprintf(stderr, "[qwen3] invalid header magic/version in '%s'\n", model_path);
        ufs_stream_close(&ufs);
        return -1;
    }

    m->cfg.n_layers    = hdr.n_layers;
    m->cfg.dim         = hdr.dim;
    m->cfg.ffn_dim     = hdr.ffn_dim;
    m->cfg.n_heads     = hdr.n_heads;
    m->cfg.n_kv_heads  = hdr.n_kv_heads;
    m->cfg.head_dim    = hdr.head_dim;
    m->cfg.vocab_size  = hdr.vocab_size;
    m->cfg.rope_theta  = hdr.rope_theta;
    m->cfg.rms_eps     = hdr.rms_eps;
    m->cfg.max_seq_len = max_seq_len;

    const uint32_t dim      = m->cfg.dim;
    const uint32_t ffn_dim  = m->cfg.ffn_dim;
    const uint32_t n_heads  = m->cfg.n_heads;
    const uint32_t n_kv     = m->cfg.n_kv_heads;
    const uint32_t head_dim = m->cfg.head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = m->cfg.vocab_size;

    if ((dim % 32u) != 0 || (ffn_dim % 32u) != 0 ||
        (q_dim % 32u) != 0 || (head_dim % 16u) != 0 || head_dim > 256u ||
        (n_heads % n_kv) != 0) {
        fprintf(stderr, "[qwen3] unsupported model dimensions (dim=%u ffn=%u q_dim=%u head_dim=%u)\n",
                dim, ffn_dim, q_dim, head_dim);
        ufs_stream_close(&ufs);
        return -1;
    }

    /* 2. mmap file read-only for zero-GPU-memory FP16 embed_tokens lookup */
    m->mmap_fd = open(model_path, O_RDONLY);
    if (m->mmap_fd < 0) {
        fprintf(stderr, "[qwen3] open('%s') failed: %s\n", model_path, strerror(errno));
        ufs_stream_close(&ufs);
        return -1;
    }
    struct stat st;
    if (fstat(m->mmap_fd, &st) != 0) {
        ufs_stream_close(&ufs);
        qwen3_free(m);
        return -1;
    }
    m->mmap_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, m->mmap_fd, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "[qwen3] mmap('%s') failed: %s\n", model_path, strerror(errno));
        ufs_stream_close(&ufs);
        qwen3_free(m);
        return -1;
    }
    m->mmap_base = (const uint8_t *)mapped;

    /* 3. Create compute pipelines */
    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_matvec, spv_path, 4, sizeof(PcMatvec)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_wide.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_matvec_wide, spv_path, 4, sizeof(PcMatvec)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/quantize_q8.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_quantize_q8, spv_path, 3, sizeof(PcQuantQ8)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/matmul_q4.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_matmul, spv_path, 5, sizeof(PcMatmul)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/add_rmsnorm.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_add_rmsnorm, spv_path, 4, sizeof(PcAddRmsNorm)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/qknorm_rope.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_qknorm_rope, spv_path, 7, sizeof(PcQkNormRope)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn, spv_path, 4, sizeof(PcAttn)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa_split.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn_split, spv_path, 5, sizeof(PcAttnSplit)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa_reduce.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn_reduce, spv_path, 3, sizeof(PcAttnReduce)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/swiglu.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_swiglu, spv_path, 2, sizeof(PcSwiglu)) != 0) goto fail;

    /* 4. Allocate activation buffers sized for MAX_PREFILL_BATCH */
    const VkDeviceSize B = (VkDeviceSize)QWEN3_MAX_PREFILL_BATCH;
    uint32_t max_k = dim;
    if (q_dim > max_k) max_k = q_dim;
    if (ffn_dim > max_k) max_k = ffn_dim;

    if (vk_buf_create_cached(vk, &m->b_x,        B * (VkDeviceSize)dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_xb,       B * (VkDeviceSize)dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_q,        B * (VkDeviceSize)q_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_k,        B * (VkDeviceSize)kv_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_v,        B * (VkDeviceSize)kv_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_attn_out, B * (VkDeviceSize)q_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_gate,     B * (VkDeviceSize)ffn_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_up,       B * (VkDeviceSize)ffn_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create_cached(vk, &m->b_logits,   (VkDeviceSize)vocab * sizeof(float)) != 0) goto fail;

    if (vk_buf_create(vk, &m->b_xq8,          B * (VkDeviceSize)max_k) != 0) goto fail;
    if (vk_buf_create(vk, &m->b_xscales,      B * (VkDeviceSize)(max_k / 32u) * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk, &m->b_attn_part_o,  (VkDeviceSize)QWEN3_ATTN_MAX_SPLITS * q_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk, &m->b_attn_part_ml, (VkDeviceSize)QWEN3_ATTN_MAX_SPLITS * n_heads * 2u * sizeof(float)) != 0) goto fail;

    /* 5. Parse file layout & load global weights (lm_head + final_norm) */
    uint64_t foff = 4096ULL;
    size_t embed_bytes = (size_t)vocab * (size_t)dim * sizeof(uint16_t);
    if (foff + embed_bytes > m->mmap_size) {
        fprintf(stderr, "[qwen3] model file truncated in embed_tokens\n");
        goto fail;
    }
    m->embed_f16 = (const uint16_t *)(m->mmap_base + foff);
    foff = align4k(foff + embed_bytes);

    const VkDeviceSize align = vk->min_storage_buf_align ? vk->min_storage_buf_align : 64ULL;

    ProjSlice lm_slice;
    lm_slice.q_len = q4_quants_bytes(vocab, dim);
    lm_slice.s_len = q4_scales_bytes(vocab, dim);
    VkDeviceSize fnorm_len = (VkDeviceSize)dim * sizeof(float);

    uint64_t lm_q_foff = foff;
    foff = align4k(foff + lm_slice.q_len);
    uint64_t lm_s_foff = foff;
    foff = align4k(foff + lm_slice.s_len);
    uint64_t fnorm_foff = foff;
    foff = align4k(foff + fnorm_len);

    VkDeviceSize g_off = 0;
    lm_slice.q_off = g_off; g_off = vk_align_up(g_off + lm_slice.q_len, align);
    lm_slice.s_off = g_off; g_off = vk_align_up(g_off + lm_slice.s_len, align);
    VkDeviceSize fnorm_off = g_off; g_off = vk_align_up(g_off + fnorm_len, align);

    if (vk_buf_create(vk, &m->b_global_w, g_off) != 0) goto fail;
    uint8_t *gp = (uint8_t *)m->b_global_w.ptr;
    if (ufs_pread(&ufs, gp + lm_slice.q_off, (size_t)lm_slice.q_len, lm_q_foff) != 0) goto fail;
    if (ufs_pread(&ufs, gp + lm_slice.s_off, (size_t)lm_slice.s_len, lm_s_foff) != 0) goto fail;
    if (ufs_pread(&ufs, gp + fnorm_off,      (size_t)fnorm_len,      fnorm_foff) != 0) goto fail;

    /* Shared descriptor sets */
    {
        if (bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_xb,   &m->b_xb,       &m->b_xq8, &m->b_xscales) != 0) goto fail;
        if (bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_attn, &m->b_attn_out, &m->b_xq8, &m->b_xscales) != 0) goto fail;
        if (bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_gate, &m->b_gate,     &m->b_xq8, &m->b_xscales) != 0) goto fail;

        m->ds_attn_reduce = vk_dset_alloc(vk, &m->pipe_attn_reduce);
        if (!m->ds_attn_reduce) goto fail;
        {
            VkBuffer rb[3] = { m->b_attn_part_o.buf, m->b_attn_part_ml.buf, m->b_attn_out.buf };
            VkDeviceSize rr[3] = { m->b_attn_part_o.size, m->b_attn_part_ml.size, m->b_attn_out.size };
            vk_dset_bind(vk, m->ds_attn_reduce, 3, rb, NULL, rr);
        }

        m->ds_swiglu = vk_dset_alloc(vk, &m->pipe_swiglu);
        if (!m->ds_swiglu) goto fail;

        VkBuffer sw_b[2] = { m->b_gate.buf, m->b_up.buf };
        VkDeviceSize sw_r[2] = { m->b_gate.size, m->b_up.size };
        vk_dset_bind(vk, m->ds_swiglu, 2, sw_b, NULL, sw_r);

        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &m->ds_final_add_ln,
                             &m->b_x, &m->b_xb, m->b_global_w.buf, fnorm_off, fnorm_len, &m->b_xb) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &m->ds_lm_head,
                        m->b_global_w.buf, &lm_slice, &m->b_xb, &m->b_logits) != 0) goto fail;
    }

    /* 6. Load per-layer weights + allocate per-layer FP16 KV cache */
    m->layers = (Qwen3Layer *)calloc(m->cfg.n_layers, sizeof(Qwen3Layer));
    if (!m->layers) goto fail;

    /* Precompute intra-layer GPU buffer layout (identical for every layer) */
    const VkDeviceSize ln_bytes   = (VkDeviceSize)dim * sizeof(float);
    const VkDeviceSize qkn_bytes  = (VkDeviceSize)head_dim * sizeof(float);
    const uint32_t proj_dims[7][2] = {
        { q_dim,   dim     }, /* 0: q_proj */
        { kv_dim,  dim     }, /* 1: k_proj */
        { kv_dim,  dim     }, /* 2: v_proj */
        { dim,     q_dim   }, /* 3: o_proj */
        { ffn_dim, dim     }, /* 4: gate_proj */
        { ffn_dim, dim     }, /* 5: up_proj */
        { dim,     ffn_dim }  /* 6: down_proj */
    };

    VkDeviceSize l_off = 0;
    VkDeviceSize off_in_ln   = l_off; l_off = vk_align_up(l_off + ln_bytes,  align);
    VkDeviceSize off_post_ln = l_off; l_off = vk_align_up(l_off + ln_bytes,  align);
    VkDeviceSize off_q_norm  = l_off; l_off = vk_align_up(l_off + qkn_bytes, align);
    VkDeviceSize off_k_norm  = l_off; l_off = vk_align_up(l_off + qkn_bytes, align);

    ProjSlice ps[7];
    for (int p = 0; p < 7; p++) {
        ps[p].q_len = q4_quants_bytes(proj_dims[p][0], proj_dims[p][1]);
        ps[p].s_len = q4_scales_bytes(proj_dims[p][0], proj_dims[p][1]);
        ps[p].q_off = l_off; l_off = vk_align_up(l_off + ps[p].q_len, align);
        ps[p].s_off = l_off; l_off = vk_align_up(l_off + ps[p].s_len, align);
    }
    const VkDeviceSize layer_w_total = l_off;

    const VkDeviceSize kv_half_bytes = (VkDeviceSize)max_seq_len * (VkDeviceSize)kv_dim * sizeof(uint16_t);
    const VkDeviceSize kv_v_off      = vk_align_up(kv_half_bytes, align);
    const VkDeviceSize kv_total      = kv_v_off + kv_half_bytes;

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        Qwen3Layer *ly = &m->layers[l];
        if (vk_buf_create(vk, &ly->w_buf, layer_w_total) != 0) goto fail;
        if (vk_buf_create(vk, &ly->kv_buf, kv_total) != 0) goto fail;
        memset(ly->kv_buf.ptr, 0, (size_t)kv_total);

        uint8_t *wp = (uint8_t *)ly->w_buf.ptr;

        /* Norms packed contiguously in file, followed by one pad4k */
        uint64_t n_off = foff;
        if (ufs_pread(&ufs, wp + off_in_ln,   (size_t)ln_bytes,  n_off) != 0) goto fail;
        n_off += ln_bytes;
        if (ufs_pread(&ufs, wp + off_post_ln, (size_t)ln_bytes,  n_off) != 0) goto fail;
        n_off += ln_bytes;
        if (ufs_pread(&ufs, wp + off_q_norm,  (size_t)qkn_bytes, n_off) != 0) goto fail;
        n_off += qkn_bytes;
        if (ufs_pread(&ufs, wp + off_k_norm,  (size_t)qkn_bytes, n_off) != 0) goto fail;
        n_off += qkn_bytes;
        foff = align4k(n_off);

        /* 7 Q4_0 projections (each: quants + pad4k, scales + pad4k) */
        for (int p = 0; p < 7; p++) {
            if (ufs_pread(&ufs, wp + ps[p].q_off, (size_t)ps[p].q_len, foff) != 0) goto fail;
            foff = align4k(foff + ps[p].q_len);
            if (ufs_pread(&ufs, wp + ps[p].s_off, (size_t)ps[p].s_len, foff) != 0) goto fail;
            foff = align4k(foff + ps[p].s_len);
        }

        /* Pre-bind fused descriptor sets for this layer */
        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &ly->ds_in_ln,
                             &m->b_x, &m->b_xb, ly->w_buf.buf, off_in_ln, ln_bytes, &m->b_xb) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_q_proj,
                        ly->w_buf.buf, &ps[0], &m->b_xb, &m->b_q) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_k_proj,
                        ly->w_buf.buf, &ps[1], &m->b_xb, &m->b_k) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_v_proj,
                        ly->w_buf.buf, &ps[2], &m->b_xb, &m->b_v) != 0) goto fail;

        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_q_mm,
                             ly->w_buf.buf, &ps[0], &m->b_xq8, &m->b_xscales, &m->b_q) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_k_mm,
                             ly->w_buf.buf, &ps[1], &m->b_xq8, &m->b_xscales, &m->b_k) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_v_mm,
                             ly->w_buf.buf, &ps[2], &m->b_xq8, &m->b_xscales, &m->b_v) != 0) goto fail;

        ly->ds_qknorm_rope = vk_dset_alloc(vk, &m->pipe_qknorm_rope);
        if (!ly->ds_qknorm_rope) goto fail;
        {
            VkBuffer qb[7] = {
                m->b_q.buf, m->b_k.buf, m->b_v.buf,
                ly->w_buf.buf, ly->w_buf.buf,
                ly->kv_buf.buf, ly->kv_buf.buf
            };
            VkDeviceSize qo[7] = { 0, 0, 0, off_q_norm, off_k_norm, 0, kv_v_off };
            VkDeviceSize qr[7] = {
                m->b_q.size, m->b_k.size, m->b_v.size,
                qkn_bytes, qkn_bytes,
                kv_half_bytes, kv_half_bytes
            };
            vk_dset_bind(vk, ly->ds_qknorm_rope, 7, qb, qo, qr);
        }

        ly->ds_attn = vk_dset_alloc(vk, &m->pipe_attn);
        if (!ly->ds_attn) goto fail;
        {
            VkBuffer ab[4] = {
                m->b_q.buf, ly->kv_buf.buf, ly->kv_buf.buf, m->b_attn_out.buf
            };
            VkDeviceSize ao[4] = { 0, 0, kv_v_off, 0 };
            VkDeviceSize ar[4] = {
                m->b_q.size, kv_half_bytes, kv_half_bytes, m->b_attn_out.size
            };
            vk_dset_bind(vk, ly->ds_attn, 4, ab, ao, ar);
        }

        ly->ds_attn_split = vk_dset_alloc(vk, &m->pipe_attn_split);
        if (!ly->ds_attn_split) goto fail;
        {
            VkBuffer sb[5] = {
                m->b_q.buf, ly->kv_buf.buf, ly->kv_buf.buf,
                m->b_attn_part_o.buf, m->b_attn_part_ml.buf
            };
            VkDeviceSize so[5] = { 0, 0, kv_v_off, 0, 0 };
            VkDeviceSize sr[5] = {
                m->b_q.size, kv_half_bytes, kv_half_bytes,
                m->b_attn_part_o.size, m->b_attn_part_ml.size
            };
            vk_dset_bind(vk, ly->ds_attn_split, 5, sb, so, sr);
        }

        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_o_proj,
                        ly->w_buf.buf, &ps[3], &m->b_attn_out, &m->b_xb) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_o_mm,
                             ly->w_buf.buf, &ps[3], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0) goto fail;
        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &ly->ds_post_add_ln,
                             &m->b_x, &m->b_xb, ly->w_buf.buf, off_post_ln, ln_bytes, &m->b_xb) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_gate_proj,
                        ly->w_buf.buf, &ps[4], &m->b_xb, &m->b_gate) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_up_proj,
                        ly->w_buf.buf, &ps[5], &m->b_xb, &m->b_up) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_gate_mm,
                             ly->w_buf.buf, &ps[4], &m->b_xq8, &m->b_xscales, &m->b_gate) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_up_mm,
                             ly->w_buf.buf, &ps[5], &m->b_xq8, &m->b_xscales, &m->b_up) != 0) goto fail;
        if (bind_matvec(vk, &m->pipe_matvec, &ly->ds_down_proj,
                        ly->w_buf.buf, &ps[6], &m->b_gate, &m->b_xb) != 0) goto fail;
        if (bind_matmul_sdot(vk, &m->pipe_matmul, &ly->ds_down_mm,
                             ly->w_buf.buf, &ps[6], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0) goto fail;
    }

    /* Bind fused residual-add + next-layer input RMSNorm descriptor sets */
    for (uint32_t l = 0; l + 1 < m->cfg.n_layers; l++) {
        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &m->layers[l].ds_next_add_ln,
                             &m->b_x, &m->b_xb, m->layers[l + 1].w_buf.buf,
                             off_in_ln, ln_bytes, &m->b_xb) != 0) goto fail;
    }

    ufs_stream_close(&ufs);
    return 0;

fail:
    ufs_stream_close(&ufs);
    qwen3_free(m);
    return -1;
}

void qwen3_free(Qwen3Model *m) {
    if (!m) return;
    if (m->vk && m->vk->dev) {
        vkDeviceWaitIdle(m->vk->dev);
        if (m->layers) {
            for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                vk_buf_destroy(m->vk, &m->layers[l].w_buf);
                vk_buf_destroy(m->vk, &m->layers[l].kv_buf);
            }
            free(m->layers);
        }
        vk_buf_destroy(m->vk, &m->b_global_w);
        vk_buf_destroy(m->vk, &m->b_x);
        vk_buf_destroy(m->vk, &m->b_xb);
        vk_buf_destroy(m->vk, &m->b_q);
        vk_buf_destroy(m->vk, &m->b_k);
        vk_buf_destroy(m->vk, &m->b_v);
        vk_buf_destroy(m->vk, &m->b_attn_out);
        vk_buf_destroy(m->vk, &m->b_gate);
        vk_buf_destroy(m->vk, &m->b_up);
        vk_buf_destroy(m->vk, &m->b_logits);
        vk_buf_destroy(m->vk, &m->b_xq8);
        vk_buf_destroy(m->vk, &m->b_xscales);
        vk_buf_destroy(m->vk, &m->b_attn_part_o);
        vk_buf_destroy(m->vk, &m->b_attn_part_ml);

        vk_pipe_destroy(m->vk, &m->pipe_matvec);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_wide);
        vk_pipe_destroy(m->vk, &m->pipe_quantize_q8);
        vk_pipe_destroy(m->vk, &m->pipe_matmul);
        vk_pipe_destroy(m->vk, &m->pipe_add_rmsnorm);
        vk_pipe_destroy(m->vk, &m->pipe_qknorm_rope);
        vk_pipe_destroy(m->vk, &m->pipe_attn);
        vk_pipe_destroy(m->vk, &m->pipe_attn_split);
        vk_pipe_destroy(m->vk, &m->pipe_attn_reduce);
        vk_pipe_destroy(m->vk, &m->pipe_swiglu);
    }
    if (m->mmap_base && m->mmap_base != MAP_FAILED) {
        munmap((void *)m->mmap_base, m->mmap_size);
    }
    if (m->mmap_fd >= 0) close(m->mmap_fd);
    memset(m, 0, sizeof(*m));
    m->mmap_fd = -1;
}

void qwen3_reset_kv(Qwen3Model *m) {
    if (!m || !m->layers) return;
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        if (m->layers[l].kv_buf.ptr) {
            memset(m->layers[l].kv_buf.ptr, 0, (size_t)m->layers[l].kv_buf.size);
        }
    }
}

const float *qwen3_forward(Qwen3Model *m, uint32_t token_id, uint32_t pos,
                           bool compute_logits) {
    const Qwen3Config *c = &m->cfg;
    if (token_id >= c->vocab_size) token_id = 0;
    if (pos >= c->max_seq_len) {
        fprintf(stderr, "[qwen3] pos %u >= max_seq_len %u\n", pos, c->max_seq_len);
        return NULL;
    }

    const uint32_t dim      = c->dim;
    const uint32_t ffn_dim  = c->ffn_dim;
    const uint32_t n_heads  = c->n_heads;
    const uint32_t n_kv     = c->n_kv_heads;
    const uint32_t head_dim = c->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = c->vocab_size;

    /* 1. Direct CPU FP16 -> FP32 embedding lookup into CPU-cached unified memory */
    const uint16_t *emb_row = m->embed_f16 + (size_t)token_id * (size_t)dim;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t i = 0; i < dim; i++) {
        x_dst[i] = fp16_to_fp32(emb_row[i]);
    }
    vk_buf_flush(m->vk, &m->b_x, 0, (VkDeviceSize)dim * sizeof(float));

    /* 2. Record all 36 fused layers (+ optional LM head) into a single command buffer */
    VkCtx *vk = m->vk;
    if (vk_cmd_begin(vk) != 0) return NULL;

    const PcAddRmsNorm pc_ln_only = { dim, c->rms_eps, 0u, 0u };
    const PcAddRmsNorm pc_add_ln  = { dim, c->rms_eps, 1u, 0u };
    const PcAddRmsNorm pc_add_end = { dim, c->rms_eps, 2u, 0u };
    const PcMatvec     pc_q_proj  = { q_dim,    dim / 32u };
    const PcMatvec     pc_kv_proj = { kv_dim,   dim / 32u };
    const PcMatvec     pc_o_proj  = { dim,      q_dim / 32u };
    const PcMatvec     pc_up_proj = { ffn_dim,  dim / 32u };
    const PcMatvec     pc_dn_proj = { dim,      ffn_dim / 32u };
    const PcMatvec     pc_lm_head = { vocab,    dim / 32u };
    const PcQkNormRope pc_qkr     = { n_heads, n_kv, head_dim, pos, c->rope_theta, c->rms_eps };
    const PcAttn       pc_attn    = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim) };
    const PcSwiglu     pc_sw      = { ffn_dim, 0u };

    const uint32_t sw_gx = (ffn_dim + 63u) / 64u;
    const bool use_flash_dec = (head_dim == 128u && (n_heads / n_kv) <= 4u && pos >= 64u);
    uint32_t num_splits = (pos + 1u + 31u) / 32u;
    if (num_splits > QWEN3_ATTN_MAX_SPLITS) num_splits = QWEN3_ATTN_MAX_SPLITS;
    const PcAttnSplit  pc_attn_sp = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim), num_splits };
    const PcAttnReduce pc_attn_rd = { n_heads, num_splits };

    /* Initial Layer 0 input RMSNorm: x -> xb */
    vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->layers[0].ds_in_ln,
                    &pc_ln_only, sizeof(pc_ln_only), 1, 1, 1);
    vk_cmd_barrier(vk);

    for (uint32_t l = 0; l < c->n_layers; l++) {
        const Qwen3Layer *ly = &m->layers[l];

        /* Q, K, V projections in parallel (no barrier between independent readers of xb) */
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_q_proj,
                        &pc_q_proj, sizeof(pc_q_proj), 1, (q_dim + 3u) / 4u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_k_proj,
                        &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_v_proj,
                        &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
        vk_cmd_barrier(vk);

        /* Fused QK-Norm + RoPE + FP16 KV cache append in 1 dispatch */
        vk_cmd_dispatch(vk, &m->pipe_qknorm_rope, ly->ds_qknorm_rope,
                        &pc_qkr, sizeof(pc_qkr), n_heads + n_kv, 1, 1);
        vk_cmd_barrier(vk);

        /* GQA Attention (auto-switches to GQA-Shared FlashDecoding at pos >= 64) */
        if (use_flash_dec) {
            vk_cmd_dispatch(vk, &m->pipe_attn_split, ly->ds_attn_split,
                            &pc_attn_sp, sizeof(pc_attn_sp), n_kv, num_splits, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_attn_reduce, m->ds_attn_reduce,
                            &pc_attn_rd, sizeof(pc_attn_rd), n_heads, 1, 1);
        } else {
            vk_cmd_dispatch(vk, &m->pipe_attn, ly->ds_attn,
                            &pc_attn, sizeof(pc_attn), n_heads, 1, 1);
        }
        vk_cmd_barrier(vk);

        /* Output projection: attn_out -> xb (wide K=4096 -> split-K=4) */
        vk_cmd_dispatch(vk, &m->pipe_matvec_wide, ly->ds_o_proj,
                        &pc_o_proj, sizeof(pc_o_proj), 1, (dim + 3u) / 4u, 1);
        vk_cmd_barrier(vk);

        /* Fused residual add + post-attention RMSNorm: x += xb; xb = rmsnorm(x, post_attn_ln) */
        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_post_add_ln,
                        &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
        vk_cmd_barrier(vk);

        /* Gate & Up projections in parallel */
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_gate_proj,
                        &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_up_proj,
                        &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
        vk_cmd_barrier(vk);

        /* SwiGLU: gate = silu(gate) * up */
        vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu,
                        &pc_sw, sizeof(pc_sw), sw_gx, 1, 1);
        vk_cmd_barrier(vk);

        /* Down projection: gate -> xb (wide K=9728 -> split-K=4) */
        vk_cmd_dispatch(vk, &m->pipe_matvec_wide, ly->ds_down_proj,
                        &pc_dn_proj, sizeof(pc_dn_proj), 1, (dim + 3u) / 4u, 1);
        vk_cmd_barrier(vk);

        /* Fused residual add + next layer input_ln (or final_norm on last layer) */
        if (l + 1 < c->n_layers) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_next_add_ln,
                            &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
            vk_cmd_barrier(vk);
        } else if (compute_logits) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                            &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_matvec, m->ds_lm_head,
                            &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
        } else {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                            &pc_add_end, sizeof(pc_add_end), 1, 1, 1);
        }
    }

    if (vk_cmd_submit_and_wait(vk) != 0) return NULL;
    if (compute_logits) {
        vk_buf_invalidate(vk, &m->b_logits, 0, m->b_logits.size);
        return (const float *)m->b_logits.ptr;
    }
    return NULL;
}

const float *qwen3_forward_prof(Qwen3Model *m, uint32_t token_id, uint32_t pos,
                                bool compute_logits, ProfStats *prof) {
    if (!prof) return qwen3_forward(m, token_id, pos, compute_logits);

    const Qwen3Config *c = &m->cfg;
    if (token_id >= c->vocab_size) token_id = 0;
    if (pos >= c->max_seq_len) return NULL;

    VkCtx *vk = m->vk;
    const uint32_t dim      = c->dim;
    const uint32_t ffn_dim  = c->ffn_dim;
    const uint32_t n_heads  = c->n_heads;
    const uint32_t n_kv     = c->n_kv_heads;
    const uint32_t head_dim = c->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = c->vocab_size;

    const uint32_t max_q = 2u + c->n_layers * 9u + 2u;
    bool use_gpu_ts = (vk_ctx_enable_timestamps(vk, max_q) == 0);
    prof->gpu_timestamps = use_gpu_ts;

    double t_wall0 = q3_now_ms();

    /* 1. CPU embed lookup */
    double t_emb0 = q3_now_ms();
    const uint16_t *emb_row = m->embed_f16 + (size_t)token_id * (size_t)dim;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t i = 0; i < dim; i++) x_dst[i] = fp16_to_fp32(emb_row[i]);
    vk_buf_flush(vk, &m->b_x, 0, (VkDeviceSize)dim * sizeof(float));
    prof->ms[PROF_EMBED] += (q3_now_ms() - t_emb0);

    const PcAddRmsNorm pc_ln_only = { dim, c->rms_eps, 0u, 0u };
    const PcAddRmsNorm pc_add_ln  = { dim, c->rms_eps, 1u, 0u };
    const PcAddRmsNorm pc_add_end = { dim, c->rms_eps, 2u, 0u };
    const PcMatvec     pc_q_proj  = { q_dim,    dim / 32u };
    const PcMatvec     pc_kv_proj = { kv_dim,   dim / 32u };
    const PcMatvec     pc_o_proj  = { dim,      q_dim / 32u };
    const PcMatvec     pc_up_proj = { ffn_dim,  dim / 32u };
    const PcMatvec     pc_dn_proj = { dim,      ffn_dim / 32u };
    const PcMatvec     pc_lm_head = { vocab,    dim / 32u };
    const PcQkNormRope pc_qkr     = { n_heads, n_kv, head_dim, pos, c->rope_theta, c->rms_eps };
    const PcAttn       pc_attn    = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim) };
    const PcSwiglu     pc_sw      = { ffn_dim, 0u };

    const uint32_t sw_gx = (ffn_dim + 63u) / 64u;
    const bool use_flash_dec = (head_dim == 128u && (n_heads / n_kv) <= 4u && pos >= 64u);
    uint32_t num_splits = (pos + 1u + 31u) / 32u;
    if (num_splits > QWEN3_ATTN_MAX_SPLITS) num_splits = QWEN3_ATTN_MAX_SPLITS;
    const PcAttnSplit  pc_attn_sp = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim), num_splits };
    const PcAttnReduce pc_attn_rd = { n_heads, num_splits };

    if (use_gpu_ts) {
        if (vk_cmd_begin(vk) != 0) return NULL;
        vk_cmd_reset_queries(vk, 0, max_q);

        uint32_t qidx = 0;
        ProfBucket seg_bucket[512];
        uint32_t n_seg = 0;
        vk_cmd_write_timestamp(vk, qidx++);

        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->layers[0].ds_in_ln,
                        &pc_ln_only, sizeof(pc_ln_only), 1, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES;

        for (uint32_t l = 0; l < c->n_layers; l++) {
            const Qwen3Layer *ly = &m->layers[l];

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_q_proj, &pc_q_proj, sizeof(pc_q_proj), 1, (q_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_k_proj, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_v_proj, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKV_PROJ;

            vk_cmd_dispatch(vk, &m->pipe_qknorm_rope, ly->ds_qknorm_rope, &pc_qkr, sizeof(pc_qkr), n_heads + n_kv, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKNORM_ROPE;

            if (use_flash_dec) {
                vk_cmd_dispatch(vk, &m->pipe_attn_split, ly->ds_attn_split, &pc_attn_sp, sizeof(pc_attn_sp), n_kv, num_splits, 1);
                vk_cmd_barrier(vk);
                vk_cmd_dispatch(vk, &m->pipe_attn_reduce, m->ds_attn_reduce, &pc_attn_rd, sizeof(pc_attn_rd), n_heads, 1, 1);
            } else {
                vk_cmd_dispatch(vk, &m->pipe_attn, ly->ds_attn, &pc_attn, sizeof(pc_attn), n_heads, 1, 1);
            }
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_ATTN;

            vk_cmd_dispatch(vk, &m->pipe_matvec_wide, ly->ds_o_proj, &pc_o_proj, sizeof(pc_o_proj), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_O_PROJ;

            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_post_add_ln, &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES;

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_gate_proj, &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_up_proj, &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_GATE_UP;

            vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu, &pc_sw, sizeof(pc_sw), sw_gx, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_SWIGLU;

            vk_cmd_dispatch(vk, &m->pipe_matvec_wide, ly->ds_down_proj, &pc_dn_proj, sizeof(pc_dn_proj), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_DOWN_PROJ;

            if (l + 1 < c->n_layers) {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_next_add_ln, &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES;
            } else if (compute_logits) {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln, &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
                vk_cmd_barrier(vk);
                vk_cmd_dispatch(vk, &m->pipe_matvec, m->ds_lm_head, &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_FINAL_LM_HEAD;
            } else {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln, &pc_add_end, sizeof(pc_add_end), 1, 1, 1);
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES;
            }
        }

        if (vk_cmd_submit_and_wait(vk) != 0) return NULL;

        double ts_ms[512];
        if (vk_ctx_read_timestamps_ms(vk, qidx, ts_ms) == 0) {
            for (uint32_t s = 0; s < n_seg; s++) {
                double dt = ts_ms[s + 1] - ts_ms[s];
                if (dt > 0.0) prof->ms[seg_bucket[s]] += dt;
            }
        }
    } else {
        /* Fallback when timestampValidBits == 0 */
        const float *r = qwen3_forward(m, token_id, pos, compute_logits);
        prof->wall_ms += (q3_now_ms() - t_wall0);
        prof->tokens  += 1u;
        prof->calls   += 1u;
        return r;
    }

    if (compute_logits) {
        vk_buf_invalidate(vk, &m->b_logits, 0, m->b_logits.size);
    }

    prof->wall_ms += (q3_now_ms() - t_wall0);
    prof->tokens  += 1u;
    prof->calls   += 1u;
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

const float *qwen3_forward_batch(Qwen3Model *m, const uint32_t *token_ids,
                                 uint32_t n_tokens, uint32_t pos_start,
                                 bool compute_logits, ProfStats *prof) {
    if (!m || !token_ids || n_tokens == 0) return NULL;
    if (n_tokens > QWEN3_MAX_PREFILL_BATCH) {
        fprintf(stderr, "[qwen3] batch size %u > MAX_PREFILL_BATCH %u\n",
                n_tokens, QWEN3_MAX_PREFILL_BATCH);
        return NULL;
    }

    /* Fall back to single-token decode path only when T < 2 (or GPU lacks SDOT) */
    if (n_tokens < 2u || !m->vk->has_int_dot) {
        const float *logits = NULL;
        for (uint32_t i = 0; i < n_tokens; i++) {
            bool is_last = compute_logits && (i + 1u == n_tokens);
            logits = prof ? qwen3_forward_prof(m, token_ids[i], pos_start + i, is_last, prof)
                          : qwen3_forward(m, token_ids[i], pos_start + i, is_last);
            if (is_last && !logits) return NULL;
        }
        return logits;
    }

    const Qwen3Config *c = &m->cfg;
    if (pos_start + n_tokens > c->max_seq_len) {
        fprintf(stderr, "[qwen3] batch range [%u..%u) exceeds max_seq_len %u\n",
                pos_start, pos_start + n_tokens, c->max_seq_len);
        return NULL;
    }

    VkCtx *vk = m->vk;
    const uint32_t dim      = c->dim;
    const uint32_t ffn_dim  = c->ffn_dim;
    const uint32_t n_heads  = c->n_heads;
    const uint32_t n_kv     = c->n_kv_heads;
    const uint32_t head_dim = c->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = c->vocab_size;
    const uint32_t T        = n_tokens;

    const uint32_t max_q = 2u + c->n_layers * 9u + 2u;
    bool use_gpu_ts = (prof != NULL) && (vk_ctx_enable_timestamps(vk, max_q) == 0);
    if (prof) prof->gpu_timestamps = use_gpu_ts;

    double t_wall0 = prof ? q3_now_ms() : 0.0;

    /* 1. Direct CPU FP16 -> FP32 embedding lookup for all T tokens into b_x[0..T-1] */
    double t_emb0 = prof ? q3_now_ms() : 0.0;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t tid = token_ids[t];
        if (tid >= vocab) tid = 0;
        const uint16_t *emb_row = m->embed_f16 + (size_t)tid * (size_t)dim;
        float *row_dst = x_dst + (size_t)t * (size_t)dim;
        for (uint32_t i = 0; i < dim; i++) {
            row_dst[i] = fp16_to_fp32(emb_row[i]);
        }
    }
    vk_buf_flush(vk, &m->b_x, 0, (VkDeviceSize)T * (VkDeviceSize)dim * sizeof(float));
    if (prof) prof->ms[PROF_EMBED] += (q3_now_ms() - t_emb0);

    /* 2. Record all 36 batched SDOT layers into a single command buffer */
    if (vk_cmd_begin(vk) != 0) return NULL;
    if (use_gpu_ts) vk_cmd_reset_queries(vk, 0, max_q);

    uint32_t qidx = 0;
    ProfBucket seg_bucket[512];
    uint32_t n_seg = 0;
    if (use_gpu_ts) vk_cmd_write_timestamp(vk, qidx++);

    const PcAddRmsNorm pc_ln_only   = { dim, c->rms_eps, 0u, 0u };
    const PcAddRmsNorm pc_add_ln    = { dim, c->rms_eps, 1u, 0u };
    const PcAddRmsNorm pc_add_end   = { dim, c->rms_eps, 2u, 0u };
    const PcAddRmsNorm pc_final_ln  = { dim, c->rms_eps, 3u, T - 1u };
    const PcQuantQ8    pc_q8_dim    = { dim / 32u,     T };
    const PcQuantQ8    pc_q8_qdim   = { q_dim / 32u,   T };
    const PcQuantQ8    pc_q8_ffn    = { ffn_dim / 32u, T };
    const PcMatmul     pc_q_mm      = { q_dim,    dim / 32u,     T };
    const PcMatmul     pc_kv_mm     = { kv_dim,   dim / 32u,     T };
    const PcMatmul     pc_o_mm      = { dim,      q_dim / 32u,   T };
    const PcMatmul     pc_up_mm     = { ffn_dim,  dim / 32u,     T };
    const PcMatmul     pc_dn_mm     = { dim,      ffn_dim / 32u, T };
    const PcMatvec     pc_lm_head   = { vocab,    dim / 32u };
    const PcQkNormRope pc_qkr       = { n_heads, n_kv, head_dim, pos_start, c->rope_theta, c->rms_eps };
    const PcAttn       pc_attn      = { n_heads, n_kv, head_dim, pos_start, 1.0f / sqrtf((float)head_dim) };
    const PcSwiglu     pc_sw        = { T * ffn_dim, 0u };

    const uint32_t mm_gx    = (T + 31u) / 32u;
    const uint32_t sw_gx    = (T * ffn_dim + 63u) / 64u;
    const uint32_t q8_d_gx  = (dim / 32u + 15u) / 16u;
    const uint32_t q8_q_gx  = (q_dim / 32u + 15u) / 16u;
    const uint32_t q8_f_gx  = (ffn_dim / 32u + 15u) / 16u;

    /* Initial Layer 0 input RMSNorm across all T tokens */
    vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->layers[0].ds_in_ln,
                    &pc_ln_only, sizeof(pc_ln_only), T, 1, 1);
    vk_cmd_barrier(vk);
    if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

    for (uint32_t l = 0; l < c->n_layers; l++) {
        const Qwen3Layer *ly = &m->layers[l];

        /* Quantize xb -> block-major Q8_0 once, then run SDOT Q, K, V in parallel */
        vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_xb,
                        &pc_q8_dim, sizeof(pc_q8_dim), q8_d_gx, T, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_q_mm,
                        &pc_q_mm, sizeof(pc_q_mm), mm_gx, (q_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_k_mm,
                        &pc_kv_mm, sizeof(pc_kv_mm), mm_gx, (kv_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_v_mm,
                        &pc_kv_mm, sizeof(pc_kv_mm), mm_gx, (kv_dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKV_PROJ; }

        /* Batched QK-Norm + RoPE + FP16 KV cache append for all T tokens */
        vk_cmd_dispatch(vk, &m->pipe_qknorm_rope, ly->ds_qknorm_rope,
                        &pc_qkr, sizeof(pc_qkr), n_heads + n_kv, T, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKNORM_ROPE; }

        /* Batched Causal GQA Attention across all T tokens */
        vk_cmd_dispatch(vk, &m->pipe_attn, ly->ds_attn,
                        &pc_attn, sizeof(pc_attn), n_heads, T, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_ATTN; }

        /* Quantize attn_out -> Q8_0, then SDOT O projection */
        vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_attn,
                        &pc_q8_qdim, sizeof(pc_q8_qdim), q8_q_gx, T, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_o_mm,
                        &pc_o_mm, sizeof(pc_o_mm), mm_gx, (dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_O_PROJ; }

        /* Batched fused residual add + post-attention RMSNorm */
        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_post_add_ln,
                        &pc_add_ln, sizeof(pc_add_ln), T, 1, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

        /* Quantize xb -> Q8_0 once, then SDOT Gate & Up in parallel */
        vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_xb,
                        &pc_q8_dim, sizeof(pc_q8_dim), q8_d_gx, T, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_gate_mm,
                        &pc_up_mm, sizeof(pc_up_mm), mm_gx, (ffn_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_up_mm,
                        &pc_up_mm, sizeof(pc_up_mm), mm_gx, (ffn_dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_GATE_UP; }

        /* Batched SwiGLU */
        vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu,
                        &pc_sw, sizeof(pc_sw), sw_gx, 1, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_SWIGLU; }

        /* Quantize gate -> Q8_0, then SDOT Down projection */
        vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_gate,
                        &pc_q8_ffn, sizeof(pc_q8_ffn), q8_f_gx, T, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matmul, ly->ds_down_mm,
                        &pc_dn_mm, sizeof(pc_dn_mm), mm_gx, (dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_DOWN_PROJ; }

        /* Batched residual add + next layer input_ln (or final token norm + lm_head on last layer) */
        if (l + 1u < c->n_layers) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_next_add_ln,
                            &pc_add_ln, sizeof(pc_add_ln), T, 1, 1);
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }
        } else if (compute_logits) {
            /* Only normalize final token (index T-1) into b_xb slot 0 and run 1-token lm_head */
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                            &pc_final_ln, sizeof(pc_final_ln), 1, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_matvec, m->ds_lm_head,
                            &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            if (use_gpu_ts) {
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++);
                seg_bucket[n_seg++] = PROF_FINAL_LM_HEAD;
            }
        } else {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                            &pc_add_end, sizeof(pc_add_end), T, 1, 1);
            if (use_gpu_ts) {
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++);
                seg_bucket[n_seg++] = PROF_RMSNORM_RES;
            }
        }
    }

    if (vk_cmd_submit_and_wait(vk) != 0) return NULL;

    if (use_gpu_ts) {
        double ts_ms[512];
        if (vk_ctx_read_timestamps_ms(vk, qidx, ts_ms) == 0) {
            for (uint32_t s = 0; s < n_seg; s++) {
                double dt = ts_ms[s + 1] - ts_ms[s];
                if (dt > 0.0) prof->ms[seg_bucket[s]] += dt;
            }
        }
    }

    if (compute_logits) {
        vk_buf_invalidate(vk, &m->b_logits, 0, m->b_logits.size);
    }

    if (prof) {
        prof->wall_ms += (q3_now_ms() - t_wall0);
        prof->tokens  += T;
        prof->calls   += 1u;
    }
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

void prof_print(const char *label, const ProfStats *prof) {
    if (!prof || prof->tokens == 0) return;
    static const char *names[PROF_COUNT] = {
        "embed_lookup (CPU)",
        "rmsnorm + res_add",
        "qkv_proj (Q4_0)",
        "qk_norm + rope",
        "attn_gqa",
        "o_proj (Q4_0)",
        "gate_up_proj (Q4_0)",
        "swiglu",
        "down_proj (Q4_0)",
        "final_norm + lm_head",
        "sampling (CPU)"
    };
    double sum_ms = 0.0;
    for (int i = 0; i < PROF_COUNT; i++) sum_ms += prof->ms[i];
    double denom = (sum_ms > 0.0) ? sum_ms : 1.0;
    double inv_tok = 1.0 / (double)prof->tokens;

    fprintf(stderr, "\n[profile:%s] tokens=%u | calls=%u | source=%s | sum=%.2f ms/tok | wall=%.2f ms/tok\n",
            label, prof->tokens, prof->calls,
            prof->gpu_timestamps ? "VK_QUERY_TYPE_TIMESTAMP" : "CPU_WALL_FALLBACK",
            sum_ms * inv_tok, prof->wall_ms * inv_tok);
    fprintf(stderr, "  %-22s %10s %8s\n", "Bucket", "ms/tok", "Share");
    fprintf(stderr, "  %-22s %10s %8s\n", "----------------------", "----------", "--------");
    for (int i = 0; i < PROF_COUNT; i++) {
        fprintf(stderr, "  %-22s %10.3f %7.2f%%\n",
                names[i], prof->ms[i] * inv_tok, (prof->ms[i] / denom) * 100.0);
    }
}

/* ==================== Sampling (shared sampler.c) ==================== */

uint32_t qwen3_sample(Qwen3Model *m, Sampler *s, const float *logits,
                      const uint32_t *recent_tokens, size_t num_recent) {
    if (!m || !s || !logits) return 0;
    return sampler_sample(s, logits, m->cfg.vocab_size, recent_tokens, num_recent);
}
