#define _POSIX_C_SOURCE 200809L
#include "model_qwen4.h"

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

static double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t align4k(uint64_t off) {
    return (off + 4095ULL) & ~4095ULL;
}

static float q4_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static VkDeviceSize q4_q_bytes(uint32_t M, uint32_t K) {
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * 16ULL;
}
static VkDeviceSize q4_s_bytes(uint32_t M, uint32_t K) {
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * 2ULL;
}

typedef struct { VkDeviceSize q_off, q_len, s_off, s_len; } PSlice;

typedef struct { uint32_t M, num_blocks; } PcMv;
typedef struct { uint32_t M, num_blocks, q_u4, s_f16; float out_scale; uint32_t accum; } PcMvOff;
typedef struct { uint32_t M, K, mode; } PcDenseMv;
typedef struct { uint32_t dim; float eps; uint32_t mode, n_branches; } PcHc;
typedef struct { uint32_t n_v, n_qk, hd, gate_mode; } PcDelta;
typedef struct { uint32_t nh, nkv, hd, rope_dim, pos; float theta, eps; } PcQsaRope;
typedef struct { uint32_t n_ih, idim, bsz, pos, max_b, mode; float scale; } PcQsaIdx;
typedef struct { uint32_t nh, nkv, hd, bsz, pos; float scale; } PcQsaAttn;
typedef struct { uint32_t n_exp, top_k, norm_topk; } PcRoute;
typedef struct { uint32_t n, mode; } PcSw;

static int bind_mv(VkCtx *vk, const VkPipe *p, VkDescriptorSet *ds,
                   VkBuffer wb, const PSlice *ps, const VkBuf *inb, const VkBuf *outb) {
    *ds = vk_dset_alloc(vk, p);
    if (!*ds) return -1;
    VkBuffer b[4]     = { wb, wb, inb->buf, outb->buf };
    VkDeviceSize o[4] = { ps->q_off, ps->s_off, 0, 0 };
    VkDeviceSize r[4] = { ps->q_len, ps->s_len, inb->size, outb->size };
    vk_dset_bind(vk, *ds, 4, b, o, r);
    return 0;
}

static int bind_dense(VkCtx *vk, const VkPipe *p, VkDescriptorSet *ds,
                      VkBuffer wb, VkDeviceSize wo, VkDeviceSize wl,
                      VkBuffer bb, VkDeviceSize bo, VkDeviceSize bl,
                      const VkBuf *inb, const VkBuf *outb) {
    *ds = vk_dset_alloc(vk, p);
    if (!*ds) return -1;
    VkBuffer b[4]     = { wb, bb, inb->buf, outb->buf };
    VkDeviceSize o[4] = { wo, bo, 0, 0 };
    VkDeviceSize r[4] = { wl, bl, inb->size, outb->size };
    vk_dset_bind(vk, *ds, 4, b, o, r);
    return 0;
}

static int bind_hc(VkCtx *vk, const VkPipe *p, VkDescriptorSet *ds,
                   const VkBuf *hb, const VkBuf *rb,
                   VkBuffer wb, VkDeviceSize wo, VkDeviceSize wl,
                   VkBuffer gb, VkDeviceSize go, VkDeviceSize gl,
                   const VkBuf *yb) {
    *ds = vk_dset_alloc(vk, p);
    if (!*ds) return -1;
    VkBuffer b[5]     = { hb->buf, rb->buf, wb, gb, yb->buf };
    VkDeviceSize o[5] = { 0, 0, wo, go, 0 };
    VkDeviceSize r[5] = { hb->size, rb->size, wl, gl, yb->size };
    vk_dset_bind(vk, *ds, 5, b, o, r);
    return 0;
}

static void derive_sibling_path(const char *backbone_path, const char *filename,
                                char *out, size_t out_sz) {
    const char *slash = strrchr(backbone_path, '/');
    if (slash) {
        size_t dlen = (size_t)(slash - backbone_path);
        if (dlen + strlen(filename) + 2 < out_sz) {
            memcpy(out, backbone_path, dlen);
            snprintf(out + dlen, out_sz - dlen, "/%s", filename);
            return;
        }
    }
    snprintf(out, out_sz, "%s", filename);
}

int qwen4_load(Qwen4Model *m, VkCtx *vk, const char *backbone_path,
               const char *shader_dir, uint32_t max_seq_len,
               uint32_t expert_budget_mb, const char *hot_cache_path) {
    memset(m, 0, sizeof(*m));
    m->vk = vk;
    m->mmap_fd = -1;
    if (!shader_dir || !shader_dir[0]) shader_dir = "shaders";
    if (max_seq_len == 0) max_seq_len = 4096;
    if (expert_budget_mb == 0) expert_budget_mb = 3200;

    UfsStream ufs;
    if (ufs_stream_open(&ufs, backbone_path, false) != 0) return -1;

    MaliV2Header hdr;
    if (ufs_pread(&ufs, &hdr, sizeof(hdr), 0) != 0 ||
        memcmp(hdr.magic, "MALI", 4) != 0 || hdr.version != 2u) {
        fprintf(stderr, "[qwen4] invalid MALI v2 header in '%s'\n", backbone_path);
        ufs_stream_close(&ufs);
        return -1;
    }

    m->cfg.hdr = hdr;
    m->cfg.max_seq_len = max_seq_len;

    const uint32_t dim      = hdr.dim;
    const uint32_t vocab    = hdr.vocab_size;
    const uint32_t n_layers = hdr.n_layers;
    const uint32_t cyc      = hdr.cycle_len ? hdr.cycle_len : 4u;
    const uint32_t dn_qk_d  = hdr.dn_qk_heads * hdr.dn_head_dim;
    const uint32_t dn_v_d   = hdr.dn_v_heads * hdr.dn_head_dim;
    const uint32_t qsa_q_d  = hdr.qsa_heads * hdr.qsa_head_dim;
    const uint32_t qsa_kv_d = hdr.qsa_kv_heads * hdr.qsa_head_dim;
    const uint32_t idx_q_d  = hdr.qsa_idx_heads * hdr.qsa_idx_dim;
    const uint32_t idx_k_d  = hdr.qsa_idx_dim;
    const uint32_t moe_int  = hdr.moe_inter_dim;
    const uint32_t sh_int   = hdr.shared_inter_dim;

    if ((dim % 32u) != 0 || (dn_qk_d % 32u) != 0 || (dn_v_d % 32u) != 0 ||
        (qsa_q_d % 32u) != 0 || (qsa_kv_d % 32u) != 0 ||
        (moe_int % 32u) != 0 || (sh_int % 32u) != 0) {
        fprintf(stderr, "[qwen4] unsupported non-32-aligned dims in '%s'\n", backbone_path);
        ufs_stream_close(&ufs);
        return -1;
    }

    /* Compute exact intra-expert slot layout (64-byte aligned sub-slices) */
    {
        uint64_t off = 0;
        uint64_t q_up = vk_align_up(q4_q_bytes(moe_int, dim), 64);
        uint64_t s_up = vk_align_up(q4_s_bytes(moe_int, dim), 64);
        uint64_t q_dn = vk_align_up(q4_q_bytes(dim, moe_int), 64);
        uint64_t s_dn = vk_align_up(q4_s_bytes(dim, moe_int), 64);

        m->exp_gate_q_u4  = (uint32_t)(off / 16ULL); off += q_up;
        m->exp_gate_s_f16 = (uint32_t)(off / 2ULL);  off += s_up;
        m->exp_up_q_u4    = (uint32_t)(off / 16ULL); off += q_up;
        m->exp_up_s_f16   = (uint32_t)(off / 2ULL);  off += s_up;
        m->exp_dn_q_u4    = (uint32_t)(off / 16ULL); off += q_dn;
        m->exp_dn_s_f16   = (uint32_t)(off / 2ULL);  off += s_dn;
    }

    /* 1. mmap backbone for zero-GPU-RAM FP16 embed_tokens */
    m->mmap_fd = open(backbone_path, O_RDONLY);
    if (m->mmap_fd < 0) { ufs_stream_close(&ufs); return -1; }
    struct stat st;
    if (fstat(m->mmap_fd, &st) != 0) { ufs_stream_close(&ufs); qwen4_free(m); return -1; }
    m->mmap_size = (size_t)st.st_size;
    void *mp = mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, m->mmap_fd, 0);
    if (mp == MAP_FAILED) { ufs_stream_close(&ufs); qwen4_free(m); return -1; }
    m->mmap_base = (const uint8_t *)mp;

    /* 2. Load pipelines */
    char spv[512];
    snprintf(spv, sizeof(spv), "%s/matvec_q4.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_matvec, spv, 4, sizeof(PcMv)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/matvec_q4_off.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_matvec_off, spv, 4, sizeof(PcMvOff)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/q4_dense_mv.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_dense_mv, spv, 4, sizeof(PcDenseMv)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/hc_residual.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_hc, spv, 5, sizeof(PcHc)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/deltanet.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_deltanet, spv, 8, sizeof(PcDelta)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/qsa_rope.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_qsa_rope, spv, 7, sizeof(PcQsaRope)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/qsa_index.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_qsa_index, spv, 5, sizeof(PcQsaIdx)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/qsa_attn.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_qsa_attn, spv, 5, sizeof(PcQsaAttn)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/moe_route.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_moe_route, spv, 3, sizeof(PcRoute)) != 0) goto fail;
    snprintf(spv, sizeof(spv), "%s/swiglu.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_swiglu, spv, 2, sizeof(PcSw)) != 0) goto fail;

    /* 3. Allocate activation scratch buffers */
    uint32_t max_q = (dn_qk_d > qsa_q_d) ? dn_qk_d : qsa_q_d;
    uint32_t max_k = (dn_qk_d > qsa_kv_d) ? dn_qk_d : qsa_kv_d;
    uint32_t max_v = (dn_v_d > qsa_kv_d) ? dn_v_d : qsa_kv_d;
    uint32_t max_a = (dn_v_d > qsa_q_d) ? dn_v_d : qsa_q_d;
    uint32_t max_i = (sh_int > moe_int) ? sh_int : moe_int;
    uint32_t max_blks = (max_seq_len + hdr.qsa_block_size - 1u) / hdr.qsa_block_size;
    if (max_blks < 16u) max_blks = 16u;

    if (vk_buf_create_cached(vk, &m->b_x,          (VkDeviceSize)dim * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_hc_h,       (VkDeviceSize)4u * dim * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_xb,         (VkDeviceSize)dim * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_seq_out,    (VkDeviceSize)dim * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_moe_out,    (VkDeviceSize)dim * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_q,          (VkDeviceSize)max_q * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_k,          (VkDeviceSize)max_k * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_v,          (VkDeviceSize)max_v * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_z,          (VkDeviceSize)dn_v_d * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_dn_decay,   (VkDeviceSize)hdr.dn_v_heads * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_dn_beta,    (VkDeviceSize)hdr.dn_v_heads * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_attn_out,   (VkDeviceSize)max_a * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_idx_q,      (VkDeviceSize)idx_q_d * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_idx_k,      (VkDeviceSize)idx_k_d * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_idx_scores, (VkDeviceSize)max_blks * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_idx_sel,    (VkDeviceSize)(1u + hdr.qsa_max_blocks) * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_router_log, (VkDeviceSize)hdr.moe_num_experts * 4u) != 0) goto fail;
    if (vk_buf_create_cached(vk, &m->b_route_ids,  (VkDeviceSize)hdr.moe_top_k * 4u) != 0) goto fail;
    if (vk_buf_create_cached(vk, &m->b_route_w,    (VkDeviceSize)hdr.moe_top_k * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_gate,       (VkDeviceSize)max_i * 4u) != 0) goto fail;
    if (vk_buf_create(vk,        &m->b_up,         (VkDeviceSize)max_i * 4u) != 0) goto fail;
    if (vk_buf_create_cached(vk, &m->b_engram,     (VkDeviceSize)(hdr.engram_dim ? hdr.engram_dim : dim) * 4u) != 0) goto fail;
    if (vk_buf_create_cached(vk, &m->b_logits,     (VkDeviceSize)vocab * 4u) != 0) goto fail;

    /* 4. Open sibling UFS 4.1 O_DIRECT stores (qwen4_experts.bin + optional qwen4_engram.bin) */
    char sib_path[512];
    derive_sibling_path(backbone_path, "qwen4_experts.bin", sib_path, sizeof(sib_path));
    if (expert_cache_init(&m->ecache, vk, sib_path, 0, n_layers, hdr.moe_num_experts,
                          hdr.expert_bytes, expert_budget_mb, 4) != 0) {
        goto fail;
    }
    m->has_ecache = true;
    if (hot_cache_path && hot_cache_path[0]) {
        int pre = expert_cache_load_hot(&m->ecache, hot_cache_path);
        if (pre > 0) fprintf(stderr, "[qwen4] preloaded %d hot experts from '%s'\n", pre, hot_cache_path);
    }

    /* Bind 3 descriptor sets per expert slab (zero per-token descriptor churn!) */
    for (uint32_t s = 0; s < m->ecache.n_slabs; s++) {
        VkBuf *sb = &m->ecache.slabs[s].buf;
        m->ds_slab_gate[s] = vk_dset_alloc(vk, &m->pipe_matvec_off);
        m->ds_slab_up[s]   = vk_dset_alloc(vk, &m->pipe_matvec_off);
        m->ds_slab_down[s] = vk_dset_alloc(vk, &m->pipe_matvec_off);
        if (!m->ds_slab_gate[s] || !m->ds_slab_up[s] || !m->ds_slab_down[s]) goto fail;

        VkBuffer bg[4] = { sb->buf, sb->buf, m->b_xb.buf, m->b_gate.buf };
        VkDeviceSize rg[4] = { sb->size, sb->size, m->b_xb.size, m->b_gate.size };
        vk_dset_bind(vk, m->ds_slab_gate[s], 4, bg, NULL, rg);

        VkBuffer bu[4] = { sb->buf, sb->buf, m->b_xb.buf, m->b_up.buf };
        VkDeviceSize ru[4] = { sb->size, sb->size, m->b_xb.size, m->b_up.size };
        vk_dset_bind(vk, m->ds_slab_up[s], 4, bu, NULL, ru);

        VkBuffer bd[4] = { sb->buf, sb->buf, m->b_gate.buf, m->b_moe_out.buf };
        VkDeviceSize rd[4] = { sb->size, sb->size, m->b_gate.size, m->b_moe_out.size };
        vk_dset_bind(vk, m->ds_slab_down[s], 4, bd, NULL, rd);
    }

    if (hdr.engram_layer != 0xFFFFFFFFu) {
        derive_sibling_path(backbone_path, "qwen4_engram.bin", sib_path, sizeof(sib_path));
        if (engram_stream_open(&m->engram, sib_path) == 0) {
            m->has_engram = true;
        }
    }

    /* 5. Parse backbone file & load global weights */
    const VkDeviceSize align = vk->min_storage_buf_align ? vk->min_storage_buf_align : 64ULL;
    uint64_t foff = 4096ULL;
    size_t embed_bytes = (size_t)vocab * (size_t)dim * sizeof(uint16_t);
    if (foff + embed_bytes > m->mmap_size) goto fail;
    m->embed_f16 = (const uint16_t *)(m->mmap_base + foff);
    foff = align4k(foff + embed_bytes);

    PSlice lm_ps, eg_ps = {0};
    lm_ps.q_len = q4_q_bytes(vocab, dim);
    lm_ps.s_len = q4_s_bytes(vocab, dim);
    uint64_t lm_q_f = foff; foff = align4k(foff + lm_ps.q_len);
    uint64_t lm_s_f = foff; foff = align4k(foff + lm_ps.s_len);

    VkDeviceSize fnorm_len = (VkDeviceSize)dim * 4u;
    VkDeviceSize hcg_len   = 24u * 4u;
    uint64_t fnorm_f = foff;
    uint64_t hcg_f   = foff + fnorm_len;
    foff = align4k(foff + fnorm_len + hcg_len);

    uint64_t eg_q_f = 0, eg_s_f = 0;
    if (hdr.engram_layer != 0xFFFFFFFFu && hdr.engram_dim > 0) {
        m->has_engram_proj = true;
        eg_ps.q_len = q4_q_bytes(dim, hdr.engram_dim);
        eg_ps.s_len = q4_s_bytes(dim, hdr.engram_dim);
        eg_q_f = foff; foff = align4k(foff + eg_ps.q_len);
        eg_s_f = foff; foff = align4k(foff + eg_ps.s_len);
    }

    VkDeviceSize go = 0;
    lm_ps.q_off = go; go = vk_align_up(go + lm_ps.q_len, align);
    lm_ps.s_off = go; go = vk_align_up(go + lm_ps.s_len, align);
    VkDeviceSize fnorm_off = go; go = vk_align_up(go + fnorm_len, align);
    VkDeviceSize hcg_off   = go; go = vk_align_up(go + hcg_len, align);
    if (m->has_engram_proj) {
        eg_ps.q_off = go; go = vk_align_up(go + eg_ps.q_len, align);
        eg_ps.s_off = go; go = vk_align_up(go + eg_ps.s_len, align);
    }

    if (vk_buf_create(vk, &m->b_global_w, go) != 0) goto fail;
    uint8_t *gp = (uint8_t *)m->b_global_w.ptr;
    if (ufs_pread(&ufs, gp + lm_ps.q_off, (size_t)lm_ps.q_len, lm_q_f) != 0) goto fail;
    if (ufs_pread(&ufs, gp + lm_ps.s_off, (size_t)lm_ps.s_len, lm_s_f) != 0) goto fail;
    if (ufs_pread(&ufs, gp + fnorm_off,   (size_t)fnorm_len,   fnorm_f) != 0) goto fail;
    if (ufs_pread(&ufs, gp + hcg_off,     (size_t)hcg_len,     hcg_f)   != 0) goto fail;
    if (m->has_engram_proj) {
        if (ufs_pread(&ufs, gp + eg_ps.q_off, (size_t)eg_ps.q_len, eg_q_f) != 0) goto fail;
        if (ufs_pread(&ufs, gp + eg_ps.s_off, (size_t)eg_ps.s_len, eg_s_f) != 0) goto fail;
    }

    /* Bind shared descriptor sets */
    if (bind_hc(vk, &m->pipe_hc, &m->ds_hc_expand, &m->b_hc_h, &m->b_x,
                m->b_global_w.buf, fnorm_off, fnorm_len,
                m->b_global_w.buf, hcg_off, hcg_len, &m->b_xb) != 0) goto fail;
    if (bind_hc(vk, &m->pipe_hc, &m->ds_hc_collapse, &m->b_hc_h, &m->b_x,
                m->b_global_w.buf, fnorm_off, fnorm_len,
                m->b_global_w.buf, hcg_off, hcg_len, &m->b_xb) != 0) goto fail;
    if (bind_mv(vk, &m->pipe_matvec, &m->ds_lm_head,
                m->b_global_w.buf, &lm_ps, &m->b_xb, &m->b_logits) != 0) goto fail;

    m->ds_moe_route = vk_dset_alloc(vk, &m->pipe_moe_route);
    m->ds_swiglu    = vk_dset_alloc(vk, &m->pipe_swiglu);
    if (!m->ds_moe_route || !m->ds_swiglu) goto fail;
    {
        VkBuffer rb[3] = { m->b_router_log.buf, m->b_route_ids.buf, m->b_route_w.buf };
        VkDeviceSize rr[3] = { m->b_router_log.size, m->b_route_ids.size, m->b_route_w.size };
        vk_dset_bind(vk, m->ds_moe_route, 3, rb, NULL, rr);

        VkBuffer swb[2] = { m->b_gate.buf, m->b_up.buf };
        VkDeviceSize swr[2] = { m->b_gate.size, m->b_up.size };
        vk_dset_bind(vk, m->ds_swiglu, 2, swb, NULL, swr);
    }
    if (m->has_engram_proj) {
        if (bind_mv(vk, &m->pipe_matvec, &m->ds_engram_proj,
                    m->b_global_w.buf, &eg_ps, &m->b_engram, &m->b_xb) != 0) goto fail;
        m->ds_engram_add = vk_dset_alloc(vk, &m->pipe_swiglu);
        if (!m->ds_engram_add) goto fail;
        /* Inject projected Engram vector into residual branch 0 (b_hc_h[0..dim-1]) */
        VkBuffer eb[2] = { m->b_hc_h.buf, m->b_xb.buf };
        VkDeviceSize er[2] = { (VkDeviceSize)dim * 4u, m->b_xb.size };
        vk_dset_bind(vk, m->ds_engram_add, 2, eb, NULL, er);
    }

    /* 6. Load per-layer backbone weights + allocate per-layer DeltaNet/QSA state buffers */
    m->layers = (Qwen4Layer *)calloc(n_layers, sizeof(Qwen4Layer));
    if (!m->layers) goto fail;

    const VkDeviceSize ln_len      = (VkDeviceSize)dim * 4u;
    const VkDeviceSize hc_g_len    = 24u * 4u;
    const VkDeviceSize router_len  = (VkDeviceSize)hdr.moe_num_experts * dim * 4u;
    const VkDeviceSize dn_ab_w_len = (VkDeviceSize)hdr.dn_v_heads * dim * 4u;
    const VkDeviceSize dn_ab_b_len = (VkDeviceSize)hdr.dn_v_heads * 4u;
    const VkDeviceSize qkn_len     = (VkDeviceSize)hdr.qsa_head_dim * 4u;

    const VkDeviceSize dn_state_bytes = (VkDeviceSize)hdr.dn_v_heads * hdr.dn_head_dim * hdr.dn_head_dim * 4u;
    const VkDeviceSize qsa_kv_half    = (VkDeviceSize)max_seq_len * qsa_kv_d * 2u;
    const VkDeviceSize qsa_idx_k_sz   = (VkDeviceSize)max_seq_len * idx_k_d * 2u;
    const VkDeviceSize qsa_v_off      = vk_align_up(qsa_kv_half, align);
    const VkDeviceSize qsa_idx_off    = vk_align_up(qsa_v_off + qsa_kv_half, align);
    const VkDeviceSize qsa_state_sz   = qsa_idx_off + qsa_idx_k_sz;

    size_t dn_snap_total = 0;

    for (uint32_t l = 0; l < n_layers; l++) {
        Qwen4Layer *ly = &m->layers[l];
        ly->is_qsa = ((l % cyc) == (cyc - 1u));

        /* Compute per-layer GPU buffer layout */
        VkDeviceSize lo = 0;
        VkDeviceSize o_aln   = lo; lo = vk_align_up(lo + ln_len, align);
        VkDeviceSize o_mln   = lo; lo = vk_align_up(lo + ln_len, align);
        VkDeviceSize o_hca   = lo; lo = vk_align_up(lo + hc_g_len, align);
        VkDeviceSize o_hcm   = lo; lo = vk_align_up(lo + hc_g_len, align);

        VkDeviceSize o_ex0 = 0, o_ex1 = 0;
        VkDeviceSize o_wa = 0, o_wb = 0;
        PSlice mix_ps[6];
        int n_mix = 0;

        if (!ly->is_qsa) {
            o_ex0 = lo; lo = vk_align_up(lo + dn_ab_b_len, align); /* a_bias */
            o_ex1 = lo; lo = vk_align_up(lo + dn_ab_b_len, align); /* b_bias */
            o_wa  = lo; lo = vk_align_up(lo + dn_ab_w_len, align); /* W_a */
            o_wb  = lo; lo = vk_align_up(lo + dn_ab_w_len, align); /* W_b */
            uint32_t dims[5][2] = {
                { dn_qk_d, dim }, { dn_qk_d, dim }, { dn_v_d, dim },
                { dn_v_d, dim },  { dim, dn_v_d }
            };
            n_mix = 5;
            for (int p = 0; p < n_mix; p++) {
                mix_ps[p].q_len = q4_q_bytes(dims[p][0], dims[p][1]);
                mix_ps[p].s_len = q4_s_bytes(dims[p][0], dims[p][1]);
                mix_ps[p].q_off = lo; lo = vk_align_up(lo + mix_ps[p].q_len, align);
                mix_ps[p].s_off = lo; lo = vk_align_up(lo + mix_ps[p].s_len, align);
            }
        } else {
            o_ex0 = lo; lo = vk_align_up(lo + qkn_len, align); /* q_norm */
            o_ex1 = lo; lo = vk_align_up(lo + qkn_len, align); /* k_norm */
            uint32_t dims[6][2] = {
                { qsa_q_d, dim }, { qsa_kv_d, dim }, { qsa_kv_d, dim },
                { dim, qsa_q_d }, { idx_q_d, dim },  { idx_k_d, dim }
            };
            n_mix = 6;
            for (int p = 0; p < n_mix; p++) {
                mix_ps[p].q_len = q4_q_bytes(dims[p][0], dims[p][1]);
                mix_ps[p].s_len = q4_s_bytes(dims[p][0], dims[p][1]);
                mix_ps[p].q_off = lo; lo = vk_align_up(lo + mix_ps[p].q_len, align);
                mix_ps[p].s_off = lo; lo = vk_align_up(lo + mix_ps[p].s_len, align);
            }
        }

        VkDeviceSize o_router = lo; lo = vk_align_up(lo + router_len, align);
        PSlice sh_ps[3];
        uint32_t sh_dims[3][2] = { { sh_int, dim }, { sh_int, dim }, { dim, sh_int } };
        for (int p = 0; p < 3; p++) {
            sh_ps[p].q_len = q4_q_bytes(sh_dims[p][0], sh_dims[p][1]);
            sh_ps[p].s_len = q4_s_bytes(sh_dims[p][0], sh_dims[p][1]);
            sh_ps[p].q_off = lo; lo = vk_align_up(lo + sh_ps[p].q_len, align);
            sh_ps[p].s_off = lo; lo = vk_align_up(lo + sh_ps[p].s_len, align);
        }

        if (vk_buf_create(vk, &ly->w_buf, lo) != 0) goto fail;
        uint8_t *wp = (uint8_t *)ly->w_buf.ptr;

        /* Read layer norms + HC gates + extra biases/norms (packed + 1 pad4k) */
        uint64_t nf = foff;
        if (ufs_pread(&ufs, wp + o_aln, (size_t)ln_len, nf) != 0) goto fail;   nf += ln_len;
        if (ufs_pread(&ufs, wp + o_mln, (size_t)ln_len, nf) != 0) goto fail;   nf += ln_len;
        if (ufs_pread(&ufs, wp + o_hca, (size_t)hc_g_len, nf) != 0) goto fail; nf += hc_g_len;
        if (ufs_pread(&ufs, wp + o_hcm, (size_t)hc_g_len, nf) != 0) goto fail; nf += hc_g_len;
        if (!ly->is_qsa) {
            if (ufs_pread(&ufs, wp + o_ex0, (size_t)dn_ab_b_len, nf) != 0) goto fail; nf += dn_ab_b_len;
            if (ufs_pread(&ufs, wp + o_ex1, (size_t)dn_ab_b_len, nf) != 0) goto fail; nf += dn_ab_b_len;
        } else {
            if (ufs_pread(&ufs, wp + o_ex0, (size_t)qkn_len, nf) != 0) goto fail; nf += qkn_len;
            if (ufs_pread(&ufs, wp + o_ex1, (size_t)qkn_len, nf) != 0) goto fail; nf += qkn_len;
        }
        foff = align4k(nf);

        if (!ly->is_qsa) {
            if (ufs_pread(&ufs, wp + o_wa, (size_t)dn_ab_w_len, foff) != 0) goto fail;
            foff = align4k(foff + dn_ab_w_len);
            if (ufs_pread(&ufs, wp + o_wb, (size_t)dn_ab_w_len, foff) != 0) goto fail;
            foff = align4k(foff + dn_ab_w_len);
        }

        for (int p = 0; p < n_mix; p++) {
            if (ufs_pread(&ufs, wp + mix_ps[p].q_off, (size_t)mix_ps[p].q_len, foff) != 0) goto fail;
            foff = align4k(foff + mix_ps[p].q_len);
            if (ufs_pread(&ufs, wp + mix_ps[p].s_off, (size_t)mix_ps[p].s_len, foff) != 0) goto fail;
            foff = align4k(foff + mix_ps[p].s_len);
        }

        if (ufs_pread(&ufs, wp + o_router, (size_t)router_len, foff) != 0) goto fail;
        foff = align4k(foff + router_len);

        for (int p = 0; p < 3; p++) {
            if (ufs_pread(&ufs, wp + sh_ps[p].q_off, (size_t)sh_ps[p].q_len, foff) != 0) goto fail;
            foff = align4k(foff + sh_ps[p].q_len);
            if (ufs_pread(&ufs, wp + sh_ps[p].s_off, (size_t)sh_ps[p].s_len, foff) != 0) goto fail;
            foff = align4k(foff + sh_ps[p].s_len);
        }

        /* Allocate per-layer recurrent state / QSA KV cache */
        if (!ly->is_qsa) {
            if (vk_buf_create(vk, &ly->state_buf, dn_state_bytes) != 0) goto fail;
            memset(ly->state_buf.ptr, 0, (size_t)dn_state_bytes);
            dn_snap_total += (size_t)dn_state_bytes;
        } else {
            if (vk_buf_create(vk, &ly->state_buf, qsa_state_sz) != 0) goto fail;
            memset(ly->state_buf.ptr, 0, (size_t)qsa_state_sz);
        }

        /* Bind per-layer descriptor sets */
        if (bind_hc(vk, &m->pipe_hc, &ly->ds_hc_attn_pre, &m->b_hc_h, &m->b_seq_out,
                    ly->w_buf.buf, o_aln, ln_len, ly->w_buf.buf, o_hca, hc_g_len, &m->b_xb) != 0) goto fail;
        if (bind_hc(vk, &m->pipe_hc, &ly->ds_hc_attn_post, &m->b_hc_h, &m->b_seq_out,
                    ly->w_buf.buf, o_aln, ln_len, ly->w_buf.buf, o_hca, hc_g_len, &m->b_xb) != 0) goto fail;
        if (bind_hc(vk, &m->pipe_hc, &ly->ds_hc_moe_pre, &m->b_hc_h, &m->b_moe_out,
                    ly->w_buf.buf, o_mln, ln_len, ly->w_buf.buf, o_hcm, hc_g_len, &m->b_xb) != 0) goto fail;
        if (bind_hc(vk, &m->pipe_hc, &ly->ds_hc_moe_post, &m->b_hc_h, &m->b_moe_out,
                    ly->w_buf.buf, o_mln, ln_len, ly->w_buf.buf, o_hcm, hc_g_len, &m->b_xb) != 0) goto fail;

        if (!ly->is_qsa) {
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_dn_q, ly->w_buf.buf, &mix_ps[0], &m->b_xb, &m->b_q) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_dn_k, ly->w_buf.buf, &mix_ps[1], &m->b_xb, &m->b_k) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_dn_v, ly->w_buf.buf, &mix_ps[2], &m->b_xb, &m->b_v) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_dn_z, ly->w_buf.buf, &mix_ps[3], &m->b_xb, &m->b_z) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_dn_o, ly->w_buf.buf, &mix_ps[4], &m->b_attn_out, &m->b_seq_out) != 0) goto fail;

            if (bind_dense(vk, &m->pipe_dense_mv, &ly->ds_dn_a,
                           ly->w_buf.buf, o_wa, dn_ab_w_len,
                           ly->w_buf.buf, o_ex0, dn_ab_b_len, &m->b_xb, &m->b_dn_decay) != 0) goto fail;
            if (bind_dense(vk, &m->pipe_dense_mv, &ly->ds_dn_b,
                           ly->w_buf.buf, o_wb, dn_ab_w_len,
                           ly->w_buf.buf, o_ex1, dn_ab_b_len, &m->b_xb, &m->b_dn_beta) != 0) goto fail;

            ly->ds_dn_step = vk_dset_alloc(vk, &m->pipe_deltanet);
            if (!ly->ds_dn_step) goto fail;
            VkBuffer db[8] = {
                m->b_q.buf, m->b_k.buf, m->b_v.buf,
                m->b_dn_decay.buf, m->b_dn_beta.buf, m->b_z.buf,
                ly->state_buf.buf, m->b_attn_out.buf
            };
            VkDeviceSize dr[8] = {
                m->b_q.size, m->b_k.size, m->b_v.size,
                m->b_dn_decay.size, m->b_dn_beta.size, m->b_z.size,
                ly->state_buf.size, m->b_attn_out.size
            };
            vk_dset_bind(vk, ly->ds_dn_step, 8, db, NULL, dr);
        } else {
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_q, ly->w_buf.buf, &mix_ps[0], &m->b_xb, &m->b_q) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_k, ly->w_buf.buf, &mix_ps[1], &m->b_xb, &m->b_k) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_v, ly->w_buf.buf, &mix_ps[2], &m->b_xb, &m->b_v) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_o, ly->w_buf.buf, &mix_ps[3], &m->b_attn_out, &m->b_seq_out) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_idx_q, ly->w_buf.buf, &mix_ps[4], &m->b_xb, &m->b_idx_q) != 0) goto fail;
            if (bind_mv(vk, &m->pipe_matvec, &ly->ds_qsa_idx_k, ly->w_buf.buf, &mix_ps[5], &m->b_xb, &m->b_idx_k) != 0) goto fail;

            ly->ds_qsa_rope = vk_dset_alloc(vk, &m->pipe_qsa_rope);
            ly->ds_qsa_index = vk_dset_alloc(vk, &m->pipe_qsa_index);
            ly->ds_qsa_attn = vk_dset_alloc(vk, &m->pipe_qsa_attn);
            if (!ly->ds_qsa_rope || !ly->ds_qsa_index || !ly->ds_qsa_attn) goto fail;

            VkBuffer rb[7] = { m->b_q.buf, m->b_k.buf, m->b_v.buf,
                               ly->w_buf.buf, ly->w_buf.buf,
                               ly->state_buf.buf, ly->state_buf.buf };
            VkDeviceSize ro[7] = { 0, 0, 0, o_ex0, o_ex1, 0, qsa_v_off };
            VkDeviceSize rr[7] = { m->b_q.size, m->b_k.size, m->b_v.size,
                                   qkn_len, qkn_len, qsa_kv_half, qsa_kv_half };
            vk_dset_bind(vk, ly->ds_qsa_rope, 7, rb, ro, rr);

            VkBuffer ib[5] = { m->b_idx_q.buf, m->b_idx_k.buf, ly->state_buf.buf,
                               m->b_idx_scores.buf, m->b_idx_sel.buf };
            VkDeviceSize io[5] = { 0, 0, qsa_idx_off, 0, 0 };
            VkDeviceSize ir[5] = { m->b_idx_q.size, m->b_idx_k.size, qsa_idx_k_sz,
                                   m->b_idx_scores.size, m->b_idx_sel.size };
            vk_dset_bind(vk, ly->ds_qsa_index, 5, ib, io, ir);

            VkBuffer ab[5] = { m->b_q.buf, ly->state_buf.buf, ly->state_buf.buf,
                               m->b_idx_sel.buf, m->b_attn_out.buf };
            VkDeviceSize ao[5] = { 0, 0, qsa_v_off, 0, 0 };
            VkDeviceSize ar[5] = { m->b_q.size, qsa_kv_half, qsa_kv_half,
                                   m->b_idx_sel.size, m->b_attn_out.size };
            vk_dset_bind(vk, ly->ds_qsa_attn, 5, ab, ao, ar);
        }

        if (bind_dense(vk, &m->pipe_dense_mv, &ly->ds_router,
                       ly->w_buf.buf, o_router, router_len,
                       ly->w_buf.buf, o_aln, ln_len, &m->b_xb, &m->b_router_log) != 0) goto fail;
        if (bind_mv(vk, &m->pipe_matvec, &ly->ds_sh_gate, ly->w_buf.buf, &sh_ps[0], &m->b_xb, &m->b_gate) != 0) goto fail;
        if (bind_mv(vk, &m->pipe_matvec, &ly->ds_sh_up,   ly->w_buf.buf, &sh_ps[1], &m->b_xb, &m->b_up)   != 0) goto fail;
        if (bind_mv(vk, &m->pipe_matvec, &ly->ds_sh_down, ly->w_buf.buf, &sh_ps[2], &m->b_gate, &m->b_moe_out) != 0) goto fail;
    }

    /* Allocate DeltaNet turn-boundary snapshot buffer (only ~63 MB for full 35B, ~20 KB synthetic) */
    if (dn_snap_total > 0 && dn_snap_total <= 128ULL * 1024ULL * 1024ULL) {
        m->dn_snapshot = (float *)malloc(dn_snap_total);
        if (m->dn_snapshot) m->dn_snapshot_bytes = dn_snap_total;
    }
    m->snap_tokens = (uint32_t *)calloc(max_seq_len, sizeof(uint32_t));

    ufs_stream_close(&ufs);
    return 0;

fail:
    ufs_stream_close(&ufs);
    qwen4_free(m);
    return -1;
}

void qwen4_free(Qwen4Model *m) {
    if (!m) return;
    if (m->has_engram) engram_stream_close(&m->engram);
    if (m->has_ecache) expert_cache_destroy(&m->ecache);
    if (m->vk && m->vk->dev) {
        vkDeviceWaitIdle(m->vk->dev);
        if (m->layers) {
            for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
                vk_buf_destroy(m->vk, &m->layers[l].w_buf);
                vk_buf_destroy(m->vk, &m->layers[l].state_buf);
            }
            free(m->layers);
        }
        vk_buf_destroy(m->vk, &m->b_global_w);
        vk_buf_destroy(m->vk, &m->b_x);
        vk_buf_destroy(m->vk, &m->b_hc_h);
        vk_buf_destroy(m->vk, &m->b_xb);
        vk_buf_destroy(m->vk, &m->b_seq_out);
        vk_buf_destroy(m->vk, &m->b_moe_out);
        vk_buf_destroy(m->vk, &m->b_q);
        vk_buf_destroy(m->vk, &m->b_k);
        vk_buf_destroy(m->vk, &m->b_v);
        vk_buf_destroy(m->vk, &m->b_z);
        vk_buf_destroy(m->vk, &m->b_dn_decay);
        vk_buf_destroy(m->vk, &m->b_dn_beta);
        vk_buf_destroy(m->vk, &m->b_attn_out);
        vk_buf_destroy(m->vk, &m->b_idx_q);
        vk_buf_destroy(m->vk, &m->b_idx_k);
        vk_buf_destroy(m->vk, &m->b_idx_scores);
        vk_buf_destroy(m->vk, &m->b_idx_sel);
        vk_buf_destroy(m->vk, &m->b_router_log);
        vk_buf_destroy(m->vk, &m->b_route_ids);
        vk_buf_destroy(m->vk, &m->b_route_w);
        vk_buf_destroy(m->vk, &m->b_gate);
        vk_buf_destroy(m->vk, &m->b_up);
        vk_buf_destroy(m->vk, &m->b_engram);
        vk_buf_destroy(m->vk, &m->b_logits);

        vk_pipe_destroy(m->vk, &m->pipe_matvec);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_off);
        vk_pipe_destroy(m->vk, &m->pipe_dense_mv);
        vk_pipe_destroy(m->vk, &m->pipe_hc);
        vk_pipe_destroy(m->vk, &m->pipe_deltanet);
        vk_pipe_destroy(m->vk, &m->pipe_qsa_rope);
        vk_pipe_destroy(m->vk, &m->pipe_qsa_index);
        vk_pipe_destroy(m->vk, &m->pipe_qsa_attn);
        vk_pipe_destroy(m->vk, &m->pipe_moe_route);
        vk_pipe_destroy(m->vk, &m->pipe_swiglu);
    }
    if (m->mmap_base && m->mmap_base != MAP_FAILED) munmap((void *)m->mmap_base, m->mmap_size);
    if (m->mmap_fd >= 0) close(m->mmap_fd);
    free(m->dn_snapshot);
    free(m->snap_tokens);
    memset(m, 0, sizeof(*m));
    m->mmap_fd = -1;
}

void qwen4_reset_state(Qwen4Model *m) {
    if (!m || !m->layers) return;
    for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
        if (m->layers[l].state_buf.ptr) {
            memset(m->layers[l].state_buf.ptr, 0, (size_t)m->layers[l].state_buf.size);
        }
    }
    m->tok_m2 = 0;
    m->tok_m1 = 0;
    m->snap_len = 0;
}

void qwen4_snapshot_state(Qwen4Model *m, const uint32_t *tokens, size_t len) {
    if (!m || !m->dn_snapshot || !m->snap_tokens || len > m->cfg.max_seq_len) return;
    uint8_t *dst = (uint8_t *)m->dn_snapshot;
    for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
        if (!m->layers[l].is_qsa && m->layers[l].state_buf.ptr) {
            size_t sz = (size_t)m->layers[l].state_buf.size;
            memcpy(dst, m->layers[l].state_buf.ptr, sz);
            dst += sz;
        }
    }
    memcpy(m->snap_tokens, tokens, len * sizeof(uint32_t));
    m->snap_len = len;
}

bool qwen4_restore_snapshot(Qwen4Model *m) {
    if (!m || !m->dn_snapshot || m->snap_len == 0) return false;
    const uint8_t *src = (const uint8_t *)m->dn_snapshot;
    for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
        if (!m->layers[l].is_qsa && m->layers[l].state_buf.ptr) {
            size_t sz = (size_t)m->layers[l].state_buf.size;
            memcpy(m->layers[l].state_buf.ptr, src, sz);
            src += sz;
        }
    }
    m->tok_m1 = m->snap_tokens[m->snap_len - 1];
    m->tok_m2 = (m->snap_len >= 2) ? m->snap_tokens[m->snap_len - 2] : 0;
    return true;
}

const float *qwen4_forward(Qwen4Model *m, uint32_t token_id, uint32_t pos,
                           bool compute_logits, Qwen4ProfStats *prof) {
    const MaliV2Header *h = &m->cfg.hdr;
    if (token_id >= h->vocab_size) token_id = 0;
    if (pos >= m->cfg.max_seq_len) return NULL;

    VkCtx *vk = m->vk;
    const uint32_t dim      = h->dim;
    const uint32_t dn_qk_d  = h->dn_qk_heads * h->dn_head_dim;
    const uint32_t dn_v_d   = h->dn_v_heads * h->dn_head_dim;
    const uint32_t qsa_q_d  = h->qsa_heads * h->qsa_head_dim;
    const uint32_t qsa_kv_d = h->qsa_kv_heads * h->qsa_head_dim;
    const uint32_t idx_q_d  = h->qsa_idx_heads * h->qsa_idx_dim;
    const uint32_t idx_k_d  = h->qsa_idx_dim;
    const uint32_t moe_int  = h->moe_inter_dim;
    const uint32_t sh_int   = h->shared_inter_dim;

    double t_wall0 = prof ? q4_now_ms() : 0.0;

    /* 1. CPU FP16 -> FP32 embedding lookup */
    double t0 = prof ? q4_now_ms() : 0.0;
    const uint16_t *emb_row = m->embed_f16 + (size_t)token_id * (size_t)dim;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t i = 0; i < dim; i++) x_dst[i] = q4_fp16_to_fp32(emb_row[i]);
    vk_buf_flush(vk, &m->b_x, 0, (VkDeviceSize)dim * 4u);
    if (prof) prof->embed_ms += (q4_now_ms() - t0);

    /* 2. Launch async UFS 4.1 O_DIRECT Engram lookup BEFORE Layer 0 so I/O overlaps Layers 0-1 */
    if (m->has_engram) {
        engram_prefetch_async(&m->engram, m->tok_m2, m->tok_m1, token_id, (float *)m->b_engram.ptr);
    }
    m->tok_m2 = m->tok_m1;
    m->tok_m1 = token_id;

    /* 3. Expand x -> 4-branch residual stream H[4, dim] */
    {
        double th0 = prof ? q4_now_ms() : 0.0;
        PcHc pc_exp = { dim, h->rms_eps, 0u, h->n_branches };
        if (vk_cmd_begin(vk) != 0) return NULL;
        vk_cmd_dispatch(vk, &m->pipe_hc, m->ds_hc_expand, &pc_exp, sizeof(pc_exp), 1, 1, 1);
        if (vk_cmd_submit_and_wait(vk) != 0) return NULL;
        if (prof) prof->hc_ms += (q4_now_ms() - th0);
    }

    const PcHc      pc_pre    = { dim, h->rms_eps, 1u, h->n_branches };
    const PcHc      pc_post   = { dim, h->rms_eps, 2u, h->n_branches };
    const PcHc      pc_col    = { dim, h->rms_eps, 3u, h->n_branches };
    const PcRoute   pc_route  = { h->moe_num_experts, h->moe_top_k, h->moe_norm_topk };
    const PcDenseMv pc_rt_mv  = { h->moe_num_experts, dim, 0u };
    const PcMv      pc_sh_up  = { sh_int, dim / 32u };
    const PcMv      pc_sh_dn  = { dim, sh_int / 32u };
    const PcSw      pc_sh_sw  = { sh_int, 0u };
    const PcSw      pc_ex_sw  = { moe_int, 0u };

    double eg_ms_before = m->has_engram ? m->engram.ufs_ms : 0.0;
    double ec_ms_before = m->has_ecache ? m->ecache.ufs_ms : 0.0;

    for (uint32_t l = 0; l < h->n_layers; l++) {
        const Qwen4Layer *ly = &m->layers[l];

        /* At Layer 2 (engram_layer): join async Engram O_DIRECT read & inject into branch 0 */
        if (m->has_engram && m->has_engram_proj && l == h->engram_layer) {
            engram_wait(&m->engram);
            vk_buf_flush(vk, &m->b_engram, 0, (VkDeviceSize)h->engram_dim * 4u);
            if (vk_cmd_begin(vk) != 0) return NULL;
            PcMv pc_eg = { dim, h->engram_dim / 32u };
            PcSw pc_ea = { dim, 1u };
            vk_cmd_dispatch(vk, &m->pipe_matvec, m->ds_engram_proj, &pc_eg, sizeof(pc_eg), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_engram_add, &pc_ea, sizeof(pc_ea), (dim + 63u) / 64u, 1, 1);
            if (vk_cmd_submit_and_wait(vk) != 0) return NULL;
        }

        /* ---- Submit A: HC premix + Sequence Mixer (DeltaNet or QSA) + HC postmix + MoE Router ---- */
        double ta0 = prof ? q4_now_ms() : 0.0;
        if (vk_cmd_begin(vk) != 0) return NULL;

        vk_cmd_dispatch(vk, &m->pipe_hc, ly->ds_hc_attn_pre, &pc_pre, sizeof(pc_pre), 1, 1, 1);
        vk_cmd_barrier(vk);

        if (!ly->is_qsa) {
            PcMv pc_qk = { dn_qk_d, dim / 32u };
            PcMv pc_vz = { dn_v_d,  dim / 32u };
            PcMv pc_o  = { dim,     dn_v_d / 32u };
            PcDenseMv pc_a = { h->dn_v_heads, dim, 1u };
            PcDenseMv pc_b = { h->dn_v_heads, dim, 2u };
            PcDelta   pc_d = { h->dn_v_heads, h->dn_qk_heads, h->dn_head_dim, h->dn_gate_mode };

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_dn_q, &pc_qk, sizeof(pc_qk), 1, (dn_qk_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_dn_k, &pc_qk, sizeof(pc_qk), 1, (dn_qk_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_dn_v, &pc_vz, sizeof(pc_vz), 1, (dn_v_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_dn_z, &pc_vz, sizeof(pc_vz), 1, (dn_v_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_dense_mv, ly->ds_dn_a, &pc_a, sizeof(pc_a), h->dn_v_heads, 1, 1);
            vk_cmd_dispatch(vk, &m->pipe_dense_mv, ly->ds_dn_b, &pc_b, sizeof(pc_b), h->dn_v_heads, 1, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_deltanet, ly->ds_dn_step, &pc_d, sizeof(pc_d),
                            h->dn_head_dim / 16u, h->dn_v_heads, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_dn_o, &pc_o, sizeof(pc_o), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
        } else {
            PcMv pc_q  = { qsa_q_d,  dim / 32u };
            PcMv pc_kv = { qsa_kv_d, dim / 32u };
            PcMv pc_o  = { dim,      qsa_q_d / 32u };
            PcMv pc_iq = { idx_q_d,  dim / 32u };
            PcMv pc_ik = { idx_k_d,  dim / 32u };
            PcQsaRope pc_rp = { h->qsa_heads, h->qsa_kv_heads, h->qsa_head_dim,
                                h->qsa_rope_dim, pos, h->rope_theta, h->rms_eps };
            uint32_t n_blks = (pos + 1u + h->qsa_block_size - 1u) / h->qsa_block_size;
            PcQsaIdx pc_i0 = { h->qsa_idx_heads, h->qsa_idx_dim, h->qsa_block_size,
                               pos, h->qsa_max_blocks, 0u, 1.0f / sqrtf((float)h->qsa_idx_dim) };
            PcQsaIdx pc_i1 = { h->qsa_idx_heads, h->qsa_idx_dim, h->qsa_block_size,
                               pos, h->qsa_max_blocks, 1u, 1.0f / sqrtf((float)h->qsa_idx_dim) };
            PcQsaAttn pc_at = { h->qsa_heads, h->qsa_kv_heads, h->qsa_head_dim,
                                h->qsa_block_size, pos, 1.0f / sqrtf((float)h->qsa_head_dim) };

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_q, &pc_q, sizeof(pc_q), 1, (qsa_q_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_k, &pc_kv, sizeof(pc_kv), 1, (qsa_kv_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_v, &pc_kv, sizeof(pc_kv), 1, (qsa_kv_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_idx_q, &pc_iq, sizeof(pc_iq), 1, (idx_q_d + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_idx_k, &pc_ik, sizeof(pc_ik), 1, (idx_k_d + 3u) / 4u, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_qsa_rope, ly->ds_qsa_rope, &pc_rp, sizeof(pc_rp),
                            h->qsa_heads + h->qsa_kv_heads, 1, 1);
            vk_cmd_dispatch(vk, &m->pipe_qsa_index, ly->ds_qsa_index, &pc_i0, sizeof(pc_i0), n_blks, 1, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_qsa_index, ly->ds_qsa_index, &pc_i1, sizeof(pc_i1), 1, 1, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_qsa_attn, ly->ds_qsa_attn, &pc_at, sizeof(pc_at), h->qsa_heads, 1, 1);
            vk_cmd_barrier(vk);

            vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_qsa_o, &pc_o, sizeof(pc_o), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
        }

        /* HC post-mix (inject seq_out) -> HC MoE pre-mix + RMSNorm -> Router logits -> Top-K */
        vk_cmd_dispatch(vk, &m->pipe_hc, ly->ds_hc_attn_post, &pc_post, sizeof(pc_post), 1, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_hc, ly->ds_hc_moe_pre, &pc_pre, sizeof(pc_pre), 1, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_dense_mv, ly->ds_router, &pc_rt_mv, sizeof(pc_rt_mv), h->moe_num_experts, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_moe_route, m->ds_moe_route, &pc_route, sizeof(pc_route), 1, 1, 1);
        if (vk_cmd_submit_and_wait(vk) != 0) return NULL;

        if (prof) {
            double dt = q4_now_ms() - ta0;
            if (!ly->is_qsa) prof->deltanet_ms += dt;
            else             prof->qsa_ms      += dt;
        }

        /* ---- CPU LRU Expert Cache Lookup + Parallel UFS 4.1 O_DIRECT Miss Fetch ---- */
        double tr0 = prof ? q4_now_ms() : 0.0;
        vk_buf_invalidate(vk, &m->b_route_ids, 0, m->b_route_ids.size);
        vk_buf_invalidate(vk, &m->b_route_w,   0, m->b_route_w.size);
        const uint32_t *top_ids = (const uint32_t *)m->b_route_ids.ptr;
        const float    *top_w   = (const float *)m->b_route_w.ptr;

        ExpertLoc locs[16];
        if (expert_cache_fetch_batch(&m->ecache, l, top_ids, h->moe_top_k, locs) != 0) return NULL;
        if (prof) prof->moe_route_ms += (q4_now_ms() - tr0);

        /* ---- Submit B: Shared Expert + Top-K Routed Experts (from GPU slabs) + HC Post-Mix ---- */
        double tf0 = prof ? q4_now_ms() : 0.0;
        if (vk_cmd_begin(vk) != 0) return NULL;

        /* 1. Shared expert initializes b_moe_out */
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_sh_gate, &pc_sh_up, sizeof(pc_sh_up), 1, (sh_int + 3u) / 4u, 1);
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_sh_up,   &pc_sh_up, sizeof(pc_sh_up), 1, (sh_int + 3u) / 4u, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu, &pc_sh_sw, sizeof(pc_sh_sw), (sh_int + 63u) / 64u, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matvec, ly->ds_sh_down, &pc_sh_dn, sizeof(pc_sh_dn), 1, (dim + 3u) / 4u, 1);
        vk_cmd_barrier(vk);

        /* 2. Accumulate top_k weighted routed experts directly from slab VkBufs via push-constant offsets */
        for (uint32_t k = 0; k < h->moe_top_k; k++) {
            uint32_t sid = locs[k].slab_id;
            uint32_t base_u4  = (uint32_t)(locs[k].byte_offset / 16ULL);
            uint32_t base_f16 = (uint32_t)(locs[k].byte_offset / 2ULL);

            PcMvOff pc_g = { moe_int, dim / 32u,     base_u4 + m->exp_gate_q_u4, base_f16 + m->exp_gate_s_f16, 1.0f, 0u };
            PcMvOff pc_u = { moe_int, dim / 32u,     base_u4 + m->exp_up_q_u4,   base_f16 + m->exp_up_s_f16,   1.0f, 0u };
            PcMvOff pc_d = { dim,     moe_int / 32u, base_u4 + m->exp_dn_q_u4,   base_f16 + m->exp_dn_s_f16,   top_w[k], 1u };

            vk_cmd_dispatch(vk, &m->pipe_matvec_off, m->ds_slab_gate[sid], &pc_g, sizeof(pc_g), 1, (moe_int + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, &m->pipe_matvec_off, m->ds_slab_up[sid],   &pc_u, sizeof(pc_u), 1, (moe_int + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu, &pc_ex_sw, sizeof(pc_ex_sw), (moe_int + 63u) / 64u, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_matvec_off, m->ds_slab_down[sid], &pc_d, sizeof(pc_d), 1, (dim + 3u) / 4u, 1);
            vk_cmd_barrier(vk);
        }

        /* 3. HC post-mix (inject b_moe_out into 4-branch residual streams) */
        vk_cmd_dispatch(vk, &m->pipe_hc, ly->ds_hc_moe_post, &pc_post, sizeof(pc_post), 1, 1, 1);
        if (vk_cmd_submit_and_wait(vk) != 0) return NULL;
        if (prof) prof->moe_ffn_ms += (q4_now_ms() - tf0);
    }

    /* 4. Final collapse + RMSNorm + untied LM head */
    if (compute_logits) {
        double tl0 = prof ? q4_now_ms() : 0.0;
        PcMv pc_lm = { h->vocab_size, dim / 32u };
        if (vk_cmd_begin(vk) != 0) return NULL;
        vk_cmd_dispatch(vk, &m->pipe_hc, m->ds_hc_collapse, &pc_col, sizeof(pc_col), 1, 1, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, &m->pipe_matvec, m->ds_lm_head, &pc_lm, sizeof(pc_lm), 1, (h->vocab_size + 3u) / 4u, 1);
        if (vk_cmd_submit_and_wait(vk) != 0) return NULL;
        vk_buf_invalidate(vk, &m->b_logits, 0, m->b_logits.size);
        if (prof) prof->final_lm_ms += (q4_now_ms() - tl0);
    }

    if (prof) {
        prof->engram_ufs_ms  += (m->has_engram ? (m->engram.ufs_ms - eg_ms_before) : 0.0);
        prof->expert_ufs_ms  += (m->has_ecache ? (m->ecache.ufs_ms - ec_ms_before) : 0.0);
        prof->expert_hit_rate = m->has_ecache ? expert_cache_hit_rate(&m->ecache) : 0.0;
        prof->cache_mb        = m->has_ecache ? m->ecache.cache_mb : 0.0;
        prof->wall_ms        += (q4_now_ms() - t_wall0);
        prof->tokens         += 1u;
    }

    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

void qwen4_prof_print(const char *label, const Qwen4ProfStats *p) {
    if (!p || p->tokens == 0) return;
    double inv = 1.0 / (double)p->tokens;
    fprintf(stderr, "\n[profile:qwen4:%s] tokens=%u | wall=%.2f ms/tok | expert_hit=%.1f%% | cache=%.1f MB\n",
            label, p->tokens, p->wall_ms * inv, p->expert_hit_rate * 100.0, p->cache_mb);
    fprintf(stderr, "  embed_ms       : %8.3f ms/tok\n", p->embed_ms * inv);
    fprintf(stderr, "  hc_ms          : %8.3f ms/tok\n", p->hc_ms * inv);
    fprintf(stderr, "  deltanet_ms    : %8.3f ms/tok\n", p->deltanet_ms * inv);
    fprintf(stderr, "  qsa_ms         : %8.3f ms/tok\n", p->qsa_ms * inv);
    fprintf(stderr, "  moe_route_ms   : %8.3f ms/tok (incl. expert_ufs_ms=%.3f)\n",
            p->moe_route_ms * inv, p->expert_ufs_ms * inv);
    fprintf(stderr, "  moe_ffn_ms     : %8.3f ms/tok\n", p->moe_ffn_ms * inv);
    fprintf(stderr, "  final_lm_ms    : %8.3f ms/tok\n", p->final_lm_ms * inv);
    fprintf(stderr, "  engram_ufs_ms  : %8.3f ms/tok (async overlapped)\n", p->engram_ufs_ms * inv);
    fprintf(stderr, "  sample_ms      : %8.3f ms/tok\n", p->sample_ms * inv);
}
