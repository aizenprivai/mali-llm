#define _POSIX_C_SOURCE 200809L
#include "model_minicpm5.h"
#include "ufs_stream.h"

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

_Static_assert(sizeof(MaliV3Header) == 140, "MaliV3Header must be exactly 140 bytes");

static double mc5_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t align4k(uint64_t off) {
    return (off + 4095ULL) & ~4095ULL;
}

uint16_t fp32_to_fp16(float v) {
    uint32_t f;
    memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        if ((f & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static VkDeviceSize q_quants_bytes(uint32_t M, uint32_t K, uint32_t qtype) {
    VkDeviceSize blk_bytes = (qtype == MALI_QUANT_Q8_0) ? 32ULL : 16ULL;
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * blk_bytes;
}

static VkDeviceSize q_scales_bytes(uint32_t M, uint32_t K) {
    return (VkDeviceSize)M * (VkDeviceSize)(K / 32u) * 2ULL;
}

/* ==================== Multi-Threaded CPU Reference Backend ==================== */

static void cpu_matvec_rows(const uint32_t *q_ptr, const uint16_t *s_ptr,
                            const float *x, float *y,
                            uint32_t r0, uint32_t r1, uint32_t K, uint32_t qtype) {
    const uint32_t nb = K / 32u;
    if (qtype == MALI_QUANT_Q4_0) {
        for (uint32_t r = r0; r < r1; r++) {
            const uint32_t *rq = q_ptr + (size_t)r * (size_t)nb * 4u;
            const uint16_t *rs = s_ptr + (size_t)r * (size_t)nb;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                float sc = fp16_to_fp32(rs[b]);
                const float *xb = x + (size_t)b * 32u;
                const uint32_t *qw = rq + (size_t)b * 4u;
                float bsum = 0.0f;
                for (uint32_t w = 0; w < 4u; w++) {
                    uint32_t p = qw[w];
                    const float *xw = xb + w * 8u;
                    bsum += (float)((int)((p >>  0u) & 0xFu) - 8) * xw[0]
                          + (float)((int)((p >>  4u) & 0xFu) - 8) * xw[1]
                          + (float)((int)((p >>  8u) & 0xFu) - 8) * xw[2]
                          + (float)((int)((p >> 12u) & 0xFu) - 8) * xw[3]
                          + (float)((int)((p >> 16u) & 0xFu) - 8) * xw[4]
                          + (float)((int)((p >> 20u) & 0xFu) - 8) * xw[5]
                          + (float)((int)((p >> 24u) & 0xFu) - 8) * xw[6]
                          + (float)((int)((p >> 28u) & 0xFu) - 8) * xw[7];
                }
                acc += bsum * sc;
            }
            y[r] = acc;
        }
    } else {
        /* Q8_0 even/odd int8x4 layout: word 2g+0 = [0,2,4,6], word 2g+1 = [1,3,5,7] */
        for (uint32_t r = r0; r < r1; r++) {
            const uint32_t *rq = q_ptr + (size_t)r * (size_t)nb * 8u;
            const uint16_t *rs = s_ptr + (size_t)r * (size_t)nb;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                float sc = fp16_to_fp32(rs[b]);
                const float *xb = x + (size_t)b * 32u;
                const int8_t *qw = (const int8_t *)(rq + (size_t)b * 8u);
                float bsum = 0.0f;
                for (uint32_t g = 0; g < 4u; g++) {
                    const int8_t *ev = qw + g * 8u;
                    const int8_t *od = qw + g * 8u + 4u;
                    const float  *xg = xb + g * 8u;
                    bsum += (float)ev[0] * xg[0] + (float)od[0] * xg[1]
                          + (float)ev[1] * xg[2] + (float)od[1] * xg[3]
                          + (float)ev[2] * xg[4] + (float)od[2] * xg[5]
                          + (float)ev[3] * xg[6] + (float)od[3] * xg[7];
                }
                acc += bsum * sc;
            }
            y[r] = acc;
        }
    }
}

typedef struct {
    CpuThreadPool *pool;
    uint32_t       tid;
} CpuWorkerArg;

static void *cpu_worker_main(void *arg) {
    CpuWorkerArg *wa = (CpuWorkerArg *)arg;
    CpuThreadPool *p = wa->pool;
    uint32_t tid = wa->tid;
    free(wa);

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->job_gen == seen_gen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->job_gen;
        const uint32_t *q_ptr = p->q_ptr;
        const uint16_t *s_ptr = p->s_ptr;
        const float    *x_ptr = p->x_ptr;
        float          *y_ptr = p->y_ptr;
        uint32_t M = p->M, K = p->K, qtype = p->qtype, nt = p->n_threads;
        pthread_mutex_unlock(&p->mu);

        uint32_t chunk = (M + nt - 1u) / nt;
        uint32_t r0 = tid * chunk;
        uint32_t r1 = r0 + chunk;
        if (r1 > M) r1 = M;
        if (r0 < r1) {
            cpu_matvec_rows(q_ptr, s_ptr, x_ptr, y_ptr, r0, r1, K, qtype);
        }

        pthread_mutex_lock(&p->mu);
        p->active_workers--;
        if (p->active_workers == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int cpu_pool_init(CpuThreadPool *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1u) n_threads = 1u;
    p->n_threads = n_threads;
    if (n_threads == 1u) return 0;

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->threads = (pthread_t *)calloc(n_threads - 1u, sizeof(pthread_t));
    if (!p->threads) return -1;

    for (uint32_t t = 1u; t < n_threads; t++) {
        CpuWorkerArg *wa = (CpuWorkerArg *)malloc(sizeof(CpuWorkerArg));
        if (!wa) return -1;
        wa->pool = p;
        wa->tid  = t;
        if (pthread_create(&p->threads[t - 1u], NULL, cpu_worker_main, wa) != 0) {
            free(wa);
            return -1;
        }
    }
    return 0;
}

static void cpu_pool_destroy(CpuThreadPool *p) {
    if (!p || p->n_threads <= 1u || !p->threads) return;
    pthread_mutex_lock(&p->mu);
    p->stop = true;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t t = 1u; t < p->n_threads; t++) {
        pthread_join(p->threads[t - 1u], NULL);
    }
    free(p->threads);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
    memset(p, 0, sizeof(*p));
}

static void cpu_matvec(MiniCPM5Model *m, const uint32_t *q_ptr, const uint16_t *s_ptr,
                       const float *x, float *y, uint32_t M, uint32_t K, uint32_t qtype) {
    CpuThreadPool *p = &m->cpu_pool;
    if (p->n_threads <= 1u || M < 64u) {
        cpu_matvec_rows(q_ptr, s_ptr, x, y, 0, M, K, qtype);
        return;
    }

    pthread_mutex_lock(&p->mu);
    p->q_ptr = q_ptr;
    p->s_ptr = s_ptr;
    p->x_ptr = x;
    p->y_ptr = y;
    p->M = M;
    p->K = K;
    p->qtype = qtype;
    p->active_workers = p->n_threads - 1u;
    p->job_gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    uint32_t chunk = (M + p->n_threads - 1u) / p->n_threads;
    uint32_t r1 = (chunk < M) ? chunk : M;
    cpu_matvec_rows(q_ptr, s_ptr, x, y, 0, r1, K, qtype);

    pthread_mutex_lock(&p->mu);
    while (p->active_workers > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static void cpu_rmsnorm(float *out, const float *x, const float *w, uint32_t dim, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; i++) ss += (double)x[i] * (double)x[i];
    float inv_rms = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
    for (uint32_t i = 0; i < dim; i++) out[i] = x[i] * inv_rms * w[i];
}

static void cpu_rope_inplace(float *vec, uint32_t n_heads, uint32_t head_dim,
                             uint32_t pos, float theta) {
    uint32_t half = head_dim / 2u;
    for (uint32_t h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * head_dim;
        for (uint32_t i = 0; i < half; i++) {
            float freq = 1.0f / powf(theta, (float)(2u * i) / (float)head_dim);
            float ang  = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }
}

static const float *minicpm5_forward_cpu(MiniCPM5Model *m, uint32_t token_id,
                                         uint32_t pos, bool compute_logits,
                                         ProfStats *prof) {
    const MaliV3Header *h = &m->cfg.hdr;
    if (token_id >= h->vocab_size) token_id = 0;
    if (pos >= m->cfg.max_seq_len) {
        fprintf(stderr, "[minicpm5:cpu] pos %u >= max_seq_len %u\n", pos, m->cfg.max_seq_len);
        return NULL;
    }

    const uint32_t dim      = h->dim;
    const uint32_t ffn_dim  = h->ffn_dim;
    const uint32_t n_heads  = h->n_heads;
    const uint32_t n_kv     = h->n_kv_heads;
    const uint32_t head_dim = h->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t gqa_rat  = n_heads / n_kv;
    const float    scale    = 1.0f / sqrtf((float)head_dim);

    double t_wall0 = prof ? mc5_now_ms() : 0.0;
    double t0 = prof ? mc5_now_ms() : 0.0;

    /* 1. Embedding lookup */
    const uint16_t *emb_row = m->embed_f16 + (size_t)token_id * dim;
    for (uint32_t i = 0; i < dim; i++) m->cpu_x[i] = fp16_to_fp32(emb_row[i]);
    if (prof) { prof->ms[PROF_EMBED] += (mc5_now_ms() - t0); prof->gpu_timestamps = false; }

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < h->n_layers; l++) {
        MiniCPM5CpuLayer *ly = &m->cpu_layers[l];

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_rmsnorm(m->cpu_xb, m->cpu_x, ly->in_ln, dim, h->rms_eps);
        if (prof) prof->ms[PROF_RMSNORM_RES] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_matvec(m, ly->proj_q[0], ly->proj_s[0], m->cpu_xb, m->cpu_q, q_dim,  dim, h->quant_type);
        cpu_matvec(m, ly->proj_q[1], ly->proj_s[1], m->cpu_xb, m->cpu_k, kv_dim, dim, h->quant_type);
        cpu_matvec(m, ly->proj_q[2], ly->proj_s[2], m->cpu_xb, m->cpu_v, kv_dim, dim, h->quant_type);
        if (prof) prof->ms[PROF_QKV_PROJ] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_rope_inplace(m->cpu_q, n_heads, head_dim, pos, h->rope_theta);
        cpu_rope_inplace(m->cpu_k, n_kv,    head_dim, pos, h->rope_theta);

        uint16_t *kc_dst = ly->k_cache + (size_t)pos * kv_dim;
        uint16_t *vc_dst = ly->v_cache + (size_t)pos * kv_dim;
        for (uint32_t i = 0; i < kv_dim; i++) {
            kc_dst[i] = fp32_to_fp16(m->cpu_k[i]);
            vc_dst[i] = fp32_to_fp16(m->cpu_v[i]);
        }
        if (prof) prof->ms[PROF_QKNORM_ROPE] += (mc5_now_ms() - t0);

        /* Online-softmax GQA attention */
        t0 = prof ? mc5_now_ms() : 0.0;
        for (uint32_t qh = 0; qh < n_heads; qh++) {
            uint32_t kvh = qh / gqa_rat;
            const float *qh_ptr = m->cpu_q + (size_t)qh * head_dim;
            float *oh_ptr = m->cpu_attn_out + (size_t)qh * head_dim;
            memset(oh_ptr, 0, head_dim * sizeof(float));

            float m_i = -1e38f;
            float l_i = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) {
                const uint16_t *kt = ly->k_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; d++) dot += qh_ptr[d] * fp16_to_fp32(kt[d]);
                float score = dot * scale;
                float m_new = (score > m_i) ? score : m_i;
                float alpha = expf(m_i - m_new);
                float p     = expf(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                const uint16_t *vt = ly->v_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                for (uint32_t d = 0; d < head_dim; d++) {
                    oh_ptr[d] = oh_ptr[d] * alpha + p * fp16_to_fp32(vt[d]);
                }
            }
            float inv_l = 1.0f / l_i;
            for (uint32_t d = 0; d < head_dim; d++) oh_ptr[d] *= inv_l;
        }
        if (prof) prof->ms[PROF_ATTN] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_matvec(m, ly->proj_q[3], ly->proj_s[3], m->cpu_attn_out, m->cpu_xb, dim, q_dim, h->quant_type);
        if (prof) prof->ms[PROF_O_PROJ] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        for (uint32_t i = 0; i < dim; i++) m->cpu_x[i] += m->cpu_xb[i];
        cpu_rmsnorm(m->cpu_xb, m->cpu_x, ly->post_ln, dim, h->rms_eps);
        if (prof) prof->ms[PROF_RMSNORM_RES] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_matvec(m, ly->proj_q[4], ly->proj_s[4], m->cpu_xb, m->cpu_gate, ffn_dim, dim, h->quant_type);
        cpu_matvec(m, ly->proj_q[5], ly->proj_s[5], m->cpu_xb, m->cpu_up,   ffn_dim, dim, h->quant_type);
        if (prof) prof->ms[PROF_GATE_UP] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        for (uint32_t i = 0; i < ffn_dim; i++) {
            float g = m->cpu_gate[i];
            m->cpu_gate[i] = (g / (1.0f + expf(-g))) * m->cpu_up[i];
        }
        if (prof) prof->ms[PROF_SWIGLU] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_matvec(m, ly->proj_q[6], ly->proj_s[6], m->cpu_gate, m->cpu_xb, dim, ffn_dim, h->quant_type);
        if (prof) prof->ms[PROF_DOWN_PROJ] += (mc5_now_ms() - t0);

        t0 = prof ? mc5_now_ms() : 0.0;
        for (uint32_t i = 0; i < dim; i++) m->cpu_x[i] += m->cpu_xb[i];
        if (prof) prof->ms[PROF_RMSNORM_RES] += (mc5_now_ms() - t0);
    }

    if (compute_logits) {
        t0 = prof ? mc5_now_ms() : 0.0;
        cpu_rmsnorm(m->cpu_xb, m->cpu_x, m->cpu_final_norm, dim, h->rms_eps);
        cpu_matvec(m, m->cpu_lm_q, m->cpu_lm_s, m->cpu_xb, m->cpu_logits,
                   h->vocab_size, dim, h->lm_head_quant);
        if (prof) prof->ms[PROF_FINAL_LM_HEAD] += (mc5_now_ms() - t0);
    }

    if (prof) {
        prof->wall_ms += (mc5_now_ms() - t_wall0);
        prof->tokens  += 1u;
        prof->calls   += 1u;
    }
    return compute_logits ? m->cpu_logits : NULL;
}

/* ==================== Vulkan GPU Push Constants & Bind Helpers ==================== */

typedef struct { uint32_t M; uint32_t num_blocks; } PcMatvec;
typedef struct { uint32_t M; uint32_t num_blocks; uint32_t T; } PcMatmul;
typedef struct { uint32_t num_blocks; uint32_t T; } PcQuantQ8;
typedef struct { uint32_t dim; float eps; uint32_t mode; uint32_t tok_off; } PcAddRmsNorm;
typedef struct { uint32_t dim; float eps; uint32_t mode; uint32_t tok_off; uint32_t T; } PcAddRmsNormQ8;
typedef struct { uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t pos; float rope_theta; } PcRopeKv;
typedef struct { uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t pos; float scale; } PcAttn;
typedef struct { uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t pos; float scale; uint32_t num_splits; } PcAttnSplit;
typedef struct { uint32_t n_heads; uint32_t num_splits; } PcAttnReduce;
typedef struct { uint32_t n; uint32_t mode; } PcSwiglu;

typedef struct {
    VkDeviceSize q_off;
    VkDeviceSize q_len;
    VkDeviceSize s_off;
    VkDeviceSize s_len;
} ProjSlice;

static int bind_mv4(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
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

static int bind_mv5_sdot(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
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

static int bind_q4_swiglu(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                          VkBuffer w_buf, const ProjSlice *ps_g, const ProjSlice *ps_u,
                          const VkBuf *in_buf, const VkBuf *out_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[6]     = { w_buf, w_buf, w_buf, w_buf, in_buf->buf, out_buf->buf };
    VkDeviceSize offs[6] = { ps_g->q_off, ps_g->s_off, ps_u->q_off, ps_u->s_off, 0, 0 };
    VkDeviceSize rngs[6] = { ps_g->q_len, ps_g->s_len, ps_u->q_len, ps_u->s_len, in_buf->size, out_buf->size };
    vk_dset_bind(vk, *out_ds, 6, bufs, offs, rngs);
    return 0;
}

static int bind_q8_swiglu(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                          VkBuffer w_buf, const ProjSlice *ps_g, const ProjSlice *ps_u,
                          const VkBuf *xq8_buf, const VkBuf *xsc_buf, const VkBuf *out_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[7]     = { w_buf, w_buf, w_buf, w_buf, xq8_buf->buf, xsc_buf->buf, out_buf->buf };
    VkDeviceSize offs[7] = { ps_g->q_off, ps_g->s_off, ps_u->q_off, ps_u->s_off, 0, 0, 0 };
    VkDeviceSize rngs[7] = { ps_g->q_len, ps_g->s_len, ps_u->q_len, ps_u->s_len,
                             xq8_buf->size, xsc_buf->size, out_buf->size };
    vk_dset_bind(vk, *out_ds, 7, bufs, offs, rngs);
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

static int bind_add_rmsnorm_q8(VkCtx *vk, const VkPipe *pipe, VkDescriptorSet *out_ds,
                               const VkBuf *x_buf, const VkBuf *r_buf,
                               VkBuffer w_buf, VkDeviceSize w_off, VkDeviceSize w_len,
                               const VkBuf *xq8_buf, const VkBuf *xsc_buf) {
    *out_ds = vk_dset_alloc(vk, pipe);
    if (*out_ds == VK_NULL_HANDLE) return -1;
    VkBuffer bufs[5]     = { x_buf->buf, r_buf->buf, w_buf, xq8_buf->buf, xsc_buf->buf };
    VkDeviceSize offs[5] = { 0, 0, w_off, 0, 0 };
    VkDeviceSize rngs[5] = { x_buf->size, r_buf->size, w_len, xq8_buf->size, xsc_buf->size };
    vk_dset_bind(vk, *out_ds, 5, bufs, offs, rngs);
    return 0;
}

/* ==================== Model Load & Lifecycle ==================== */

int minicpm5_load(MiniCPM5Model *m, VkCtx *vk, const char *model_path,
                  const char *shader_dir, uint32_t max_seq_len, bool use_cpu) {
    memset(m, 0, sizeof(*m));
    m->vk = vk;
    m->use_cpu = use_cpu;
    m->mmap_fd = -1;

    if (!shader_dir || !shader_dir[0]) shader_dir = "shaders";
    if (max_seq_len == 0) max_seq_len = 4096;

    /* 1. Open and mmap entire MALI v3 binary read-only */
    m->mmap_fd = open(model_path, O_RDONLY);
    if (m->mmap_fd < 0) {
        fprintf(stderr, "[minicpm5] open('%s') failed: %s\n", model_path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(m->mmap_fd, &st) != 0 || st.st_size < 4096) {
        fprintf(stderr, "[minicpm5] invalid/truncated file '%s'\n", model_path);
        minicpm5_free(m);
        return -1;
    }
    m->mmap_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, m->mmap_fd, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "[minicpm5] mmap('%s') failed: %s\n", model_path, strerror(errno));
        minicpm5_free(m);
        return -1;
    }
    m->mmap_base = (const uint8_t *)mapped;

    /* 2. Parse and validate MaliV3Header */
    MaliV3Header hdr;
    memcpy(&hdr, m->mmap_base, sizeof(hdr));
    if (memcmp(hdr.magic, "MALI", 4) != 0 || hdr.version != 3u) {
        fprintf(stderr, "[minicpm5] invalid MALI v3 magic/version in '%s'\n", model_path);
        minicpm5_free(m);
        return -1;
    }
    if (hdr.total_file_bytes != (uint64_t)m->mmap_size) {
        fprintf(stderr, "[minicpm5] incomplete/corrupt model file: actual=%zu expected=%llu\n",
                m->mmap_size, (unsigned long long)hdr.total_file_bytes);
        minicpm5_free(m);
        return -1;
    }
    if (hdr.quant_type > MALI_QUANT_Q8_0 || hdr.lm_head_quant > MALI_QUANT_Q8_0) {
        fprintf(stderr, "[minicpm5] unsupported quant_type=%u lm_head_quant=%u\n",
                hdr.quant_type, hdr.lm_head_quant);
        minicpm5_free(m);
        return -1;
    }
    if (hdr.flags & MALI_V3_FLAG_QK_NORM) {
        fprintf(stderr, "[minicpm5] QK-Norm models should use MALI v1 (Qwen3) backend\n");
        minicpm5_free(m);
        return -1;
    }

    m->cfg.hdr = hdr;
    if (max_seq_len > hdr.max_pos_embed) max_seq_len = hdr.max_pos_embed;
    m->cfg.max_seq_len = max_seq_len;

    const uint32_t dim      = hdr.dim;
    const uint32_t ffn_dim  = hdr.ffn_dim;
    const uint32_t n_heads  = hdr.n_heads;
    const uint32_t n_kv     = hdr.n_kv_heads;
    const uint32_t head_dim = hdr.head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = hdr.vocab_size;

    if ((dim % 32u) != 0 || (ffn_dim % 32u) != 0 || (q_dim % 32u) != 0 ||
        (head_dim % 16u) != 0 || head_dim > 256u || (n_heads % n_kv) != 0) {
        fprintf(stderr, "[minicpm5] unsupported dimensions D=%u FFN=%u Q=%u HD=%u\n",
                dim, ffn_dim, q_dim, head_dim);
        minicpm5_free(m);
        return -1;
    }

    /* Default optimization toggles (empirically tuned in Phase 7) */
    m->opt_fused_swiglu   = true;
    m->opt_sdot_decode    = (hdr.quant_type == MALI_QUANT_Q8_0) || (!use_cpu && vk && vk->has_int_dot);
    m->opt_flash_dec      = true;
    m->opt_wide_o_proj    = true;
    m->opt_wide_down_proj = true;
    m->opt_wide_all       = true;
    m->opt_fast_matmul    = true;

    /* Locate global file offsets */
    uint64_t foff = 4096ULL;
    size_t embed_bytes = (size_t)vocab * (size_t)dim * sizeof(uint16_t);
    m->embed_f16 = (const uint16_t *)(m->mmap_base + foff);
#ifdef MADV_RANDOM
    /* Avoid 128 KB Linux sequential readahead on random 4 KB embedding row lookups */
    madvise((void *)(m->mmap_base + foff), embed_bytes, MADV_RANDOM);
#endif
    foff = align4k(foff + embed_bytes);

    VkDeviceSize lm_q_len = q_quants_bytes(vocab, dim, hdr.lm_head_quant);
    VkDeviceSize lm_s_len = q_scales_bytes(vocab, dim);
    VkDeviceSize fnorm_len = (VkDeviceSize)dim * sizeof(float);

    uint64_t lm_q_foff  = foff; foff = align4k(foff + lm_q_len);
    uint64_t lm_s_foff  = foff; foff = align4k(foff + lm_s_len);
    uint64_t fnorm_foff = foff; foff = align4k(foff + fnorm_len);

    const uint32_t proj_dims[7][2] = {
        { q_dim,   dim     }, /* 0: q_proj */
        { kv_dim,  dim     }, /* 1: k_proj */
        { kv_dim,  dim     }, /* 2: v_proj */
        { dim,     q_dim   }, /* 3: o_proj */
        { ffn_dim, dim     }, /* 4: gate_proj */
        { ffn_dim, dim     }, /* 5: up_proj */
        { dim,     ffn_dim }  /* 6: down_proj */
    };
    const VkDeviceSize ln_bytes = (VkDeviceSize)dim * sizeof(float);

    /* ==================== CPU Backend Initialization ==================== */
    if (use_cpu) {
        m->cpu_lm_q       = (const uint32_t *)(m->mmap_base + lm_q_foff);
        m->cpu_lm_s       = (const uint16_t *)(m->mmap_base + lm_s_foff);
        m->cpu_final_norm = (const float    *)(m->mmap_base + fnorm_foff);

        m->cpu_layers = (MiniCPM5CpuLayer *)calloc(hdr.n_layers, sizeof(MiniCPM5CpuLayer));
        m->cpu_x        = (float *)calloc(dim,     sizeof(float));
        m->cpu_xb       = (float *)calloc(dim,     sizeof(float));
        m->cpu_q        = (float *)calloc(q_dim,   sizeof(float));
        m->cpu_k        = (float *)calloc(kv_dim,  sizeof(float));
        m->cpu_v        = (float *)calloc(kv_dim,  sizeof(float));
        m->cpu_attn_out = (float *)calloc(q_dim,   sizeof(float));
        m->cpu_gate     = (float *)calloc(ffn_dim, sizeof(float));
        m->cpu_up       = (float *)calloc(ffn_dim, sizeof(float));
        m->cpu_logits   = (float *)calloc(vocab,   sizeof(float));

        if (!m->cpu_layers || !m->cpu_x || !m->cpu_xb || !m->cpu_q || !m->cpu_k ||
            !m->cpu_v || !m->cpu_attn_out || !m->cpu_gate || !m->cpu_up || !m->cpu_logits) {
            fprintf(stderr, "[minicpm5:cpu] OOM allocating scratch buffers\n");
            minicpm5_free(m);
            return -1;
        }

        size_t kv_elems = (size_t)max_seq_len * (size_t)kv_dim;
        for (uint32_t l = 0; l < hdr.n_layers; l++) {
            MiniCPM5CpuLayer *ly = &m->cpu_layers[l];
            ly->in_ln   = (const float *)(m->mmap_base + foff);
            ly->post_ln = (const float *)(m->mmap_base + foff + ln_bytes);
            foff = align4k(foff + 2ULL * ln_bytes);

            for (int p = 0; p < 7; p++) {
                VkDeviceSize ql = q_quants_bytes(proj_dims[p][0], proj_dims[p][1], hdr.quant_type);
                VkDeviceSize sl = q_scales_bytes(proj_dims[p][0], proj_dims[p][1]);
                ly->proj_q[p] = (const uint32_t *)(m->mmap_base + foff);
                foff = align4k(foff + ql);
                ly->proj_s[p] = (const uint16_t *)(m->mmap_base + foff);
                foff = align4k(foff + sl);
            }

            ly->k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            ly->v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            if (!ly->k_cache || !ly->v_cache) {
                fprintf(stderr, "[minicpm5:cpu] OOM allocating KV cache at layer %u\n", l);
                minicpm5_free(m);
                return -1;
            }
        }

        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        m->cpu_threads = (ncpu > 0 && ncpu <= 16) ? (uint32_t)ncpu : 4u;
        if (cpu_pool_init(&m->cpu_pool, m->cpu_threads) != 0) {
            fprintf(stderr, "[minicpm5:cpu] failed to init thread pool\n");
            minicpm5_free(m);
            return -1;
        }
        return 0;
    }

    /* ==================== Vulkan GPU Backend Initialization ==================== */
    if (!vk) {
        fprintf(stderr, "[minicpm5] VkCtx is NULL in GPU mode\n");
        minicpm5_free(m);
        return -1;
    }
    if ((hdr.quant_type == MALI_QUANT_Q8_0 || hdr.lm_head_quant == MALI_QUANT_Q8_0) &&
        !vk->has_int_dot) {
        fprintf(stderr, "[minicpm5] Q8_0 requires VK_KHR_shader_integer_dot_product (SDOT)\n");
        minicpm5_free(m);
        return -1;
    }

    /* 3. Load Vulkan 1.3 compute pipelines */
    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/add_rmsnorm.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_add_rmsnorm, spv_path, 4, sizeof(PcAddRmsNorm)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/add_rmsnorm_q8.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_add_rmsnorm_q8, spv_path, 5, sizeof(PcAddRmsNormQ8)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/rope_kv.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_rope_kv, spv_path, 5, sizeof(PcRopeKv)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn, spv_path, 4, sizeof(PcAttn)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa_split8.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn_split8, spv_path, 5, sizeof(PcAttnSplit)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/attn_gqa_reduce.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_attn_reduce, spv_path, 3, sizeof(PcAttnReduce)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/swiglu.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_swiglu, spv_path, 2, sizeof(PcSwiglu)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/swiglu_q8.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_swiglu_q8, spv_path, 4, sizeof(PcQuantQ8)) != 0) goto fail;

    snprintf(spv_path, sizeof(spv_path), "%s/quantize_q8.spv", shader_dir);
    if (vk_pipe_create(vk, &m->pipe_quantize_q8, spv_path, 3, sizeof(PcQuantQ8)) != 0) goto fail;

    if (hdr.quant_type == MALI_QUANT_Q4_0 || hdr.lm_head_quant == MALI_QUANT_Q4_0) {
        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q4, spv_path, 4, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_wide.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q4_wide, spv_path, 4, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_swiglu.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q4_swiglu, spv_path, 6, sizeof(PcMatvec)) != 0) goto fail;

        if (vk->has_int_dot) {
            snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_sdot.spv", shader_dir);
            if (vk_pipe_create(vk, &m->pipe_matvec_q4_sdot, spv_path, 5, sizeof(PcMatvec)) != 0) goto fail;

            snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_sdot_wide.spv", shader_dir);
            if (vk_pipe_create(vk, &m->pipe_matvec_q4_sdot_wide, spv_path, 5, sizeof(PcMatvec)) != 0) goto fail;

            snprintf(spv_path, sizeof(spv_path), "%s/matvec_q4_sdot_swiglu_wide.spv", shader_dir);
            if (vk_pipe_create(vk, &m->pipe_matvec_q4_sdot_swiglu_wide, spv_path, 7, sizeof(PcMatvec)) != 0) goto fail;

            snprintf(spv_path, sizeof(spv_path), "%s/matmul_q4.spv", shader_dir);
            if (vk_pipe_create(vk, &m->pipe_matmul_q4, spv_path, 5, sizeof(PcMatmul)) != 0) goto fail;

            snprintf(spv_path, sizeof(spv_path), "%s/matmul_q4_fast.spv", shader_dir);
            if (vk_pipe_create(vk, &m->pipe_matmul_q4_fast, spv_path, 5, sizeof(PcMatmul)) != 0) goto fail;
        }
    }
    if (hdr.quant_type == MALI_QUANT_Q8_0 || hdr.lm_head_quant == MALI_QUANT_Q8_0) {
        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q8.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q8, spv_path, 5, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q8_wide.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q8_wide, spv_path, 5, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q8_swiglu.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q8_swiglu, spv_path, 7, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matvec_q8_swiglu_wide.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matvec_q8_swiglu_wide, spv_path, 7, sizeof(PcMatvec)) != 0) goto fail;

        snprintf(spv_path, sizeof(spv_path), "%s/matmul_q8.spv", shader_dir);
        if (vk_pipe_create(vk, &m->pipe_matmul_q8, spv_path, 5, sizeof(PcMatmul)) != 0) goto fail;
    }

    /* 4. Allocate activation buffers sized for MINICPM5_MAX_PREFILL_BATCH */
    const VkDeviceSize B = (VkDeviceSize)MINICPM5_MAX_PREFILL_BATCH;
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
    if (vk_buf_create(vk, &m->b_attn_part_o,  (VkDeviceSize)MINICPM5_ATTN_MAX_SPLITS * q_dim * sizeof(float)) != 0) goto fail;
    if (vk_buf_create(vk, &m->b_attn_part_ml, (VkDeviceSize)MINICPM5_ATTN_MAX_SPLITS * n_heads * 2u * sizeof(float)) != 0) goto fail;

    /* 5. Load global GPU weights (lm_head + final_norm) via aligned UFS pread */
    UfsStream ufs;
    if (ufs_stream_open(&ufs, model_path, false) != 0) goto fail;

    const VkDeviceSize align = vk->min_storage_buf_align ? vk->min_storage_buf_align : 64ULL;
    ProjSlice lm_slice = { 0, lm_q_len, 0, lm_s_len };
    VkDeviceSize g_off = 0;
    lm_slice.q_off = g_off; g_off = vk_align_up(g_off + lm_slice.q_len, align);
    lm_slice.s_off = g_off; g_off = vk_align_up(g_off + lm_slice.s_len, align);
    VkDeviceSize fnorm_off = g_off; g_off = vk_align_up(g_off + fnorm_len, align);

    if (vk_buf_create(vk, &m->b_global_w, g_off) != 0) { ufs_stream_close(&ufs); goto fail; }
    uint8_t *gp = (uint8_t *)m->b_global_w.ptr;
    if (ufs_pread(&ufs, gp + lm_slice.q_off, (size_t)lm_slice.q_len, lm_q_foff) != 0 ||
        ufs_pread(&ufs, gp + lm_slice.s_off, (size_t)lm_slice.s_len, lm_s_foff) != 0 ||
        ufs_pread(&ufs, gp + fnorm_off,      (size_t)fnorm_len,      fnorm_foff) != 0) {
        ufs_stream_close(&ufs);
        goto fail;
    }

    /* Bind shared descriptor sets */
    if (bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_xb,   &m->b_xb,       &m->b_xq8, &m->b_xscales) != 0 ||
        bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_attn, &m->b_attn_out, &m->b_xq8, &m->b_xscales) != 0 ||
        bind_quant_q8(vk, &m->pipe_quantize_q8, &m->ds_q8_gate, &m->b_gate,     &m->b_xq8, &m->b_xscales) != 0) {
        ufs_stream_close(&ufs);
        goto fail;
    }

    m->ds_attn_reduce = vk_dset_alloc(vk, &m->pipe_attn_reduce);
    if (!m->ds_attn_reduce) { ufs_stream_close(&ufs); goto fail; }
    {
        VkBuffer rb[3]     = { m->b_attn_part_o.buf, m->b_attn_part_ml.buf, m->b_attn_out.buf };
        VkDeviceSize rr[3] = { m->b_attn_part_o.size, m->b_attn_part_ml.size, m->b_attn_out.size };
        vk_dset_bind(vk, m->ds_attn_reduce, 3, rb, NULL, rr);
    }

    m->ds_swiglu = vk_dset_alloc(vk, &m->pipe_swiglu);
    if (!m->ds_swiglu) { ufs_stream_close(&ufs); goto fail; }
    {
        VkBuffer sb[2]     = { m->b_gate.buf, m->b_up.buf };
        VkDeviceSize sr[2] = { m->b_gate.size, m->b_up.size };
        vk_dset_bind(vk, m->ds_swiglu, 2, sb, NULL, sr);
    }

    m->ds_swiglu_q8 = vk_dset_alloc(vk, &m->pipe_swiglu_q8);
    if (!m->ds_swiglu_q8) { ufs_stream_close(&ufs); goto fail; }
    {
        VkBuffer sb[4]     = { m->b_gate.buf, m->b_up.buf, m->b_xq8.buf, m->b_xscales.buf };
        VkDeviceSize sr[4] = { m->b_gate.size, m->b_up.size, m->b_xq8.size, m->b_xscales.size };
        vk_dset_bind(vk, m->ds_swiglu_q8, 4, sb, NULL, sr);
    }

    if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &m->ds_final_add_ln,
                         &m->b_x, &m->b_xb, m->b_global_w.buf, fnorm_off, fnorm_len, &m->b_xb) != 0 ||
        bind_add_rmsnorm_q8(vk, &m->pipe_add_rmsnorm_q8, &m->ds_final_add_ln_q8,
                            &m->b_x, &m->b_xb, m->b_global_w.buf, fnorm_off, fnorm_len,
                            &m->b_xq8, &m->b_xscales) != 0) {
        ufs_stream_close(&ufs);
        goto fail;
    }
    if (hdr.lm_head_quant == MALI_QUANT_Q8_0) {
        if (bind_mv5_sdot(vk, &m->pipe_matvec_q8, &m->ds_lm_head,
                          m->b_global_w.buf, &lm_slice, &m->b_xq8, &m->b_xscales, &m->b_logits) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
    } else {
        if (bind_mv4(vk, &m->pipe_matvec_q4, &m->ds_lm_head,
                     m->b_global_w.buf, &lm_slice, &m->b_xb, &m->b_logits) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
        if (vk->has_int_dot) {
            if (bind_mv5_sdot(vk, &m->pipe_matvec_q4_sdot, &m->ds_lm_head_sdot,
                              m->b_global_w.buf, &lm_slice, &m->b_xq8, &m->b_xscales, &m->b_logits) != 0) {
                ufs_stream_close(&ufs);
                goto fail;
            }
        }
    }

    /* 6. Load per-layer GPU weights + allocate per-layer FP16 KV caches */
    m->layers = (MiniCPM5GpuLayer *)calloc(hdr.n_layers, sizeof(MiniCPM5GpuLayer));
    if (!m->layers) { ufs_stream_close(&ufs); goto fail; }

    VkDeviceSize l_off = 0;
    VkDeviceSize off_in_ln   = l_off; l_off = vk_align_up(l_off + ln_bytes, align);
    VkDeviceSize off_post_ln = l_off; l_off = vk_align_up(l_off + ln_bytes, align);

    ProjSlice ps[7];
    for (int p = 0; p < 7; p++) {
        ps[p].q_len = q_quants_bytes(proj_dims[p][0], proj_dims[p][1], hdr.quant_type);
        ps[p].s_len = q_scales_bytes(proj_dims[p][0], proj_dims[p][1]);
        ps[p].q_off = l_off; l_off = vk_align_up(l_off + ps[p].q_len, align);
        ps[p].s_off = l_off; l_off = vk_align_up(l_off + ps[p].s_len, align);
    }
    const VkDeviceSize layer_w_total = l_off;
    const VkDeviceSize kv_half_bytes = (VkDeviceSize)max_seq_len * (VkDeviceSize)kv_dim * sizeof(uint16_t);
    const VkDeviceSize kv_v_off      = vk_align_up(kv_half_bytes, align);
    const VkDeviceSize kv_total      = kv_v_off + kv_half_bytes;

    const bool is_q8 = (hdr.quant_type == MALI_QUANT_Q8_0);
    const VkPipe *pipe_mm = is_q8 ? &m->pipe_matmul_q8 : &m->pipe_matmul_q4;

    for (uint32_t l = 0; l < hdr.n_layers; l++) {
        MiniCPM5GpuLayer *ly = &m->layers[l];
        if (vk_buf_create(vk, &ly->w_buf, layer_w_total) != 0 ||
            vk_buf_create(vk, &ly->kv_buf, kv_total) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
        memset(ly->kv_buf.ptr, 0, (size_t)kv_total);

        uint8_t *wp = (uint8_t *)ly->w_buf.ptr;
        if (ufs_pread(&ufs, wp + off_in_ln,   (size_t)ln_bytes, foff) != 0 ||
            ufs_pread(&ufs, wp + off_post_ln, (size_t)ln_bytes, foff + ln_bytes) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
        foff = align4k(foff + 2ULL * ln_bytes);

        for (int p = 0; p < 7; p++) {
            if (ufs_pread(&ufs, wp + ps[p].q_off, (size_t)ps[p].q_len, foff) != 0) {
                ufs_stream_close(&ufs);
                goto fail;
            }
            foff = align4k(foff + ps[p].q_len);
            if (ufs_pread(&ufs, wp + ps[p].s_off, (size_t)ps[p].s_len, foff) != 0) {
                ufs_stream_close(&ufs);
                goto fail;
            }
            foff = align4k(foff + ps[p].s_len);
        }

        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &ly->ds_in_ln,
                             &m->b_x, &m->b_xb, ly->w_buf.buf, off_in_ln, ln_bytes, &m->b_xb) != 0 ||
            bind_add_rmsnorm_q8(vk, &m->pipe_add_rmsnorm_q8, &ly->ds_in_ln_q8,
                                &m->b_x, &m->b_xb, ly->w_buf.buf, off_in_ln, ln_bytes,
                                &m->b_xq8, &m->b_xscales) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }

        if (is_q8) {
            if (bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_q_proj, ly->w_buf.buf, &ps[0], &m->b_xq8, &m->b_xscales, &m->b_q) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_k_proj, ly->w_buf.buf, &ps[1], &m->b_xq8, &m->b_xscales, &m->b_k) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_v_proj, ly->w_buf.buf, &ps[2], &m->b_xq8, &m->b_xscales, &m->b_v) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_o_proj, ly->w_buf.buf, &ps[3], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_gate_proj, ly->w_buf.buf, &ps[4], &m->b_xq8, &m->b_xscales, &m->b_gate) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_up_proj,   ly->w_buf.buf, &ps[5], &m->b_xq8, &m->b_xscales, &m->b_up) != 0 ||
                bind_mv5_sdot(vk, &m->pipe_matvec_q8, &ly->ds_down_proj, ly->w_buf.buf, &ps[6], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0 ||
                bind_q8_swiglu(vk, &m->pipe_matvec_q8_swiglu, &ly->ds_gate_up_swiglu,
                               ly->w_buf.buf, &ps[4], &ps[5], &m->b_xq8, &m->b_xscales, &m->b_gate) != 0) {
                ufs_stream_close(&ufs);
                goto fail;
            }
            /* Note: ds_*_mm shares identical 5-binding layout as pipe_matvec_q8! */
            ly->ds_q_mm    = ly->ds_q_proj;
            ly->ds_k_mm    = ly->ds_k_proj;
            ly->ds_v_mm    = ly->ds_v_proj;
            ly->ds_o_mm    = ly->ds_o_proj;
            ly->ds_gate_mm = ly->ds_gate_proj;
            ly->ds_up_mm   = ly->ds_up_proj;
            ly->ds_down_mm = ly->ds_down_proj;
        } else {
            if (bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_q_proj,    ly->w_buf.buf, &ps[0], &m->b_xb,       &m->b_q) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_k_proj,    ly->w_buf.buf, &ps[1], &m->b_xb,       &m->b_k) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_v_proj,    ly->w_buf.buf, &ps[2], &m->b_xb,       &m->b_v) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_o_proj,    ly->w_buf.buf, &ps[3], &m->b_attn_out, &m->b_xb) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_gate_proj, ly->w_buf.buf, &ps[4], &m->b_xb,       &m->b_gate) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_up_proj,   ly->w_buf.buf, &ps[5], &m->b_xb,       &m->b_up) != 0 ||
                bind_mv4(vk, &m->pipe_matvec_q4, &ly->ds_down_proj, ly->w_buf.buf, &ps[6], &m->b_gate,     &m->b_xb) != 0 ||
                bind_q4_swiglu(vk, &m->pipe_matvec_q4_swiglu, &ly->ds_gate_up_swiglu,
                               ly->w_buf.buf, &ps[4], &ps[5], &m->b_xb, &m->b_gate) != 0) {
                ufs_stream_close(&ufs);
                goto fail;
            }
            if (vk->has_int_dot) {
                if (bind_mv5_sdot(vk, pipe_mm, &ly->ds_q_mm,    ly->w_buf.buf, &ps[0], &m->b_xq8, &m->b_xscales, &m->b_q) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_k_mm,    ly->w_buf.buf, &ps[1], &m->b_xq8, &m->b_xscales, &m->b_k) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_v_mm,    ly->w_buf.buf, &ps[2], &m->b_xq8, &m->b_xscales, &m->b_v) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_o_mm,    ly->w_buf.buf, &ps[3], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_gate_mm, ly->w_buf.buf, &ps[4], &m->b_xq8, &m->b_xscales, &m->b_gate) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_up_mm,   ly->w_buf.buf, &ps[5], &m->b_xq8, &m->b_xscales, &m->b_up) != 0 ||
                    bind_mv5_sdot(vk, pipe_mm, &ly->ds_down_mm, ly->w_buf.buf, &ps[6], &m->b_xq8, &m->b_xscales, &m->b_xb) != 0 ||
                    bind_q8_swiglu(vk, &m->pipe_matvec_q4_sdot_swiglu_wide, &ly->ds_gate_up_swiglu_sdot,
                                   ly->w_buf.buf, &ps[4], &ps[5], &m->b_xq8, &m->b_xscales, &m->b_gate) != 0) {
                    ufs_stream_close(&ufs);
                    goto fail;
                }
            }
        }

        ly->ds_rope_kv = vk_dset_alloc(vk, &m->pipe_rope_kv);
        if (!ly->ds_rope_kv) { ufs_stream_close(&ufs); goto fail; }
        {
            VkBuffer rb[5]     = { m->b_q.buf, m->b_k.buf, m->b_v.buf, ly->kv_buf.buf, ly->kv_buf.buf };
            VkDeviceSize ro[5] = { 0, 0, 0, 0, kv_v_off };
            VkDeviceSize rr[5] = { m->b_q.size, m->b_k.size, m->b_v.size, kv_half_bytes, kv_half_bytes };
            vk_dset_bind(vk, ly->ds_rope_kv, 5, rb, ro, rr);
        }

        ly->ds_attn = vk_dset_alloc(vk, &m->pipe_attn);
        if (!ly->ds_attn) { ufs_stream_close(&ufs); goto fail; }
        {
            VkBuffer ab[4]     = { m->b_q.buf, ly->kv_buf.buf, ly->kv_buf.buf, m->b_attn_out.buf };
            VkDeviceSize ao[4] = { 0, 0, kv_v_off, 0 };
            VkDeviceSize ar[4] = { m->b_q.size, kv_half_bytes, kv_half_bytes, m->b_attn_out.size };
            vk_dset_bind(vk, ly->ds_attn, 4, ab, ao, ar);
        }

        ly->ds_attn_split8 = vk_dset_alloc(vk, &m->pipe_attn_split8);
        if (!ly->ds_attn_split8) { ufs_stream_close(&ufs); goto fail; }
        {
            VkBuffer sb[5]     = { m->b_q.buf, ly->kv_buf.buf, ly->kv_buf.buf,
                                   m->b_attn_part_o.buf, m->b_attn_part_ml.buf };
            VkDeviceSize so[5] = { 0, 0, kv_v_off, 0, 0 };
            VkDeviceSize sr[5] = { m->b_q.size, kv_half_bytes, kv_half_bytes,
                                   m->b_attn_part_o.size, m->b_attn_part_ml.size };
            vk_dset_bind(vk, ly->ds_attn_split8, 5, sb, so, sr);
        }

        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &ly->ds_post_add_ln,
                             &m->b_x, &m->b_xb, ly->w_buf.buf, off_post_ln, ln_bytes, &m->b_xb) != 0 ||
            bind_add_rmsnorm_q8(vk, &m->pipe_add_rmsnorm_q8, &ly->ds_post_add_ln_q8,
                                &m->b_x, &m->b_xb, ly->w_buf.buf, off_post_ln, ln_bytes,
                                &m->b_xq8, &m->b_xscales) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
    }

    for (uint32_t l = 0; l + 1 < hdr.n_layers; l++) {
        if (bind_add_rmsnorm(vk, &m->pipe_add_rmsnorm, &m->layers[l].ds_next_add_ln,
                             &m->b_x, &m->b_xb, m->layers[l + 1].w_buf.buf,
                             off_in_ln, ln_bytes, &m->b_xb) != 0 ||
            bind_add_rmsnorm_q8(vk, &m->pipe_add_rmsnorm_q8, &m->layers[l].ds_next_add_ln_q8,
                                &m->b_x, &m->b_xb, m->layers[l + 1].w_buf.buf,
                                off_in_ln, ln_bytes, &m->b_xq8, &m->b_xscales) != 0) {
            ufs_stream_close(&ufs);
            goto fail;
        }
    }

    ufs_stream_close(&ufs);
    return 0;

fail:
    minicpm5_free(m);
    return -1;
}

void minicpm5_free(MiniCPM5Model *m) {
    if (!m) return;

    cpu_pool_destroy(&m->cpu_pool);
    if (m->cpu_layers) {
        for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
            free(m->cpu_layers[l].k_cache);
            free(m->cpu_layers[l].v_cache);
        }
        free(m->cpu_layers);
    }
    free(m->cpu_x);
    free(m->cpu_xb);
    free(m->cpu_q);
    free(m->cpu_k);
    free(m->cpu_v);
    free(m->cpu_attn_out);
    free(m->cpu_gate);
    free(m->cpu_up);
    free(m->cpu_logits);

    if (m->vk && m->vk->dev) {
        vkDeviceWaitIdle(m->vk->dev);
        if (m->layers) {
            for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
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

        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4_wide);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4_sdot);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4_sdot_wide);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4_sdot_swiglu_wide);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q4_swiglu);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q8);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q8_wide);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q8_swiglu);
        vk_pipe_destroy(m->vk, &m->pipe_matvec_q8_swiglu_wide);
        vk_pipe_destroy(m->vk, &m->pipe_quantize_q8);
        vk_pipe_destroy(m->vk, &m->pipe_matmul_q4);
        vk_pipe_destroy(m->vk, &m->pipe_matmul_q4_fast);
        vk_pipe_destroy(m->vk, &m->pipe_matmul_q8);
        vk_pipe_destroy(m->vk, &m->pipe_add_rmsnorm);
        vk_pipe_destroy(m->vk, &m->pipe_add_rmsnorm_q8);
        vk_pipe_destroy(m->vk, &m->pipe_rope_kv);
        vk_pipe_destroy(m->vk, &m->pipe_attn);
        vk_pipe_destroy(m->vk, &m->pipe_attn_split8);
        vk_pipe_destroy(m->vk, &m->pipe_attn_reduce);
        vk_pipe_destroy(m->vk, &m->pipe_swiglu);
        vk_pipe_destroy(m->vk, &m->pipe_swiglu_q8);
    }

    if (m->mmap_base && m->mmap_base != MAP_FAILED) {
        munmap((void *)m->mmap_base, m->mmap_size);
    }
    if (m->mmap_fd >= 0) close(m->mmap_fd);
    memset(m, 0, sizeof(*m));
    m->mmap_fd = -1;
}

void minicpm5_reset_kv(MiniCPM5Model *m) {
    if (!m) return;
    if (m->use_cpu && m->cpu_layers) {
        size_t kv_bytes = (size_t)m->cfg.max_seq_len *
                          (size_t)(m->cfg.hdr.n_kv_heads * m->cfg.hdr.head_dim) * sizeof(uint16_t);
        for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
            if (m->cpu_layers[l].k_cache) memset(m->cpu_layers[l].k_cache, 0, kv_bytes);
            if (m->cpu_layers[l].v_cache) memset(m->cpu_layers[l].v_cache, 0, kv_bytes);
        }
        return;
    }
    if (m->layers) {
        for (uint32_t l = 0; l < m->cfg.hdr.n_layers; l++) {
            if (m->layers[l].kv_buf.ptr) {
                memset(m->layers[l].kv_buf.ptr, 0, (size_t)m->layers[l].kv_buf.size);
            }
        }
    }
}

/* ==================== Vulkan GPU Decode Forward ==================== */

const float *minicpm5_forward(MiniCPM5Model *m, uint32_t token_id, uint32_t pos,
                              bool compute_logits, ProfStats *prof) {
    if (m->use_cpu) {
        return minicpm5_forward_cpu(m, token_id, pos, compute_logits, prof);
    }

    const MaliV3Header *h = &m->cfg.hdr;
    if (token_id >= h->vocab_size) token_id = 0;
    if (pos >= m->cfg.max_seq_len) {
        fprintf(stderr, "[minicpm5] pos %u >= max_seq_len %u\n", pos, m->cfg.max_seq_len);
        return NULL;
    }

    VkCtx *vk = m->vk;
    const uint32_t dim      = h->dim;
    const uint32_t ffn_dim  = h->ffn_dim;
    const uint32_t n_heads  = h->n_heads;
    const uint32_t n_kv     = h->n_kv_heads;
    const uint32_t head_dim = h->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = h->vocab_size;
    const uint32_t gqa_rat  = n_heads / n_kv;

    const bool is_q8      = (h->quant_type == MALI_QUANT_Q8_0);
    const bool use_sdot   = is_q8 || (m->opt_sdot_decode && vk->has_int_dot);
    const bool use_fused  = m->opt_fused_swiglu;
    const bool lm_is_q8   = (h->lm_head_quant == MALI_QUANT_Q8_0);

    const uint32_t max_q = 2u + h->n_layers * 9u + 2u;
    bool use_gpu_ts = (prof != NULL) && (vk_ctx_enable_timestamps(vk, max_q) == 0);
    if (prof) prof->gpu_timestamps = use_gpu_ts;

    double t_wall0 = prof ? mc5_now_ms() : 0.0;

    /* 1. Direct CPU FP16 -> FP32 embedding lookup into HOST_CACHED unified buffer */
    double t_emb0 = prof ? mc5_now_ms() : 0.0;
    const uint16_t *emb_row = m->embed_f16 + (size_t)token_id * dim;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t i = 0; i < dim; i++) x_dst[i] = fp16_to_fp32(emb_row[i]);
    vk_buf_flush(vk, &m->b_x, 0, (VkDeviceSize)dim * sizeof(float));
    if (prof) prof->ms[PROF_EMBED] += (mc5_now_ms() - t_emb0);

    /* 2. Record all 42 fused layers into a single Vulkan command buffer */
    if (vk_cmd_begin(vk) != 0) return NULL;
    if (use_gpu_ts) vk_cmd_reset_queries(vk, 0, max_q);

    uint32_t qidx = 0;
    ProfBucket seg_bucket[512];
    uint32_t n_seg = 0;
    if (use_gpu_ts) vk_cmd_write_timestamp(vk, qidx++);

    const PcAddRmsNorm   pc_ln_only    = { dim, h->rms_eps, 0u, 0u };
    const PcAddRmsNorm   pc_add_ln     = { dim, h->rms_eps, 1u, 0u };
    const PcAddRmsNorm   pc_add_end    = { dim, h->rms_eps, 2u, 0u };
    const PcAddRmsNormQ8 pc_ln_only_q8 = { dim, h->rms_eps, 0u, 0u, 1u };
    const PcAddRmsNormQ8 pc_add_ln_q8  = { dim, h->rms_eps, 1u, 0u, 1u };
    const PcQuantQ8      pc_q8_qdim    = { q_dim / 32u,   1u };
    const PcQuantQ8      pc_q8_ffn     = { ffn_dim / 32u, 1u };
    const PcMatvec     pc_q_proj  = { q_dim,    dim / 32u };
    const PcMatvec     pc_kv_proj = { kv_dim,   dim / 32u };
    const PcMatvec     pc_o_proj  = { dim,      q_dim / 32u };
    const PcMatvec     pc_up_proj = { ffn_dim,  dim / 32u };
    const PcMatvec     pc_dn_proj = { dim,      ffn_dim / 32u };
    const PcMatvec     pc_lm_head = { vocab,    dim / 32u };
    const PcRopeKv     pc_rkv     = { n_heads, n_kv, head_dim, pos, h->rope_theta };
    const PcAttn       pc_attn    = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim) };
    const PcSwiglu     pc_sw      = { ffn_dim, 0u };

    const uint32_t q8_q_gx = (q_dim / 32u + 15u) / 16u;
    const uint32_t q8_f_gx = (ffn_dim / 32u + 15u) / 16u;
    const uint32_t sw_gx   = (ffn_dim + 63u) / 64u;

    const bool use_flash_dec = m->opt_flash_dec && (head_dim == 128u && pos >= 64u);
    uint32_t num_splits = (pos + 1u + 31u) / 32u;
    if (num_splits > MINICPM5_ATTN_MAX_SPLITS) num_splits = MINICPM5_ATTN_MAX_SPLITS;
    const uint32_t split_gx = n_kv * ((gqa_rat + 7u) / 8u);
    const PcAttnSplit  pc_attn_sp = { n_heads, n_kv, head_dim, pos, 1.0f / sqrtf((float)head_dim), num_splits };
    const PcAttnReduce pc_attn_rd = { n_heads, num_splits };

    const VkPipe *p_mv      = is_q8 ? &m->pipe_matvec_q8
                                    : (use_sdot ? &m->pipe_matvec_q4_sdot : &m->pipe_matvec_q4);
    const VkPipe *p_mv_wide = is_q8 ? &m->pipe_matvec_q8_wide
                                    : (use_sdot ? &m->pipe_matvec_q4_sdot_wide : &m->pipe_matvec_q4_wide);
    const VkPipe *p_qkv     = m->opt_wide_all       ? p_mv_wide : p_mv;
    const VkPipe *p_gup     = m->opt_wide_all       ? p_mv_wide : p_mv;
    const VkPipe *p_o       = m->opt_wide_o_proj    ? p_mv_wide : p_mv;
    const VkPipe *p_dn      = m->opt_wide_down_proj ? p_mv_wide : p_mv;

    /* Initial Layer 0 input RMSNorm (fused directly to Q8_0 when SDOT active!) */
    if (use_sdot) {
        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->layers[0].ds_in_ln_q8,
                        &pc_ln_only_q8, sizeof(pc_ln_only_q8), 1, 1, 1);
    } else {
        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->layers[0].ds_in_ln,
                        &pc_ln_only, sizeof(pc_ln_only), 1, 1, 1);
    }
    vk_cmd_barrier(vk);
    if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

    for (uint32_t l = 0; l < h->n_layers; l++) {
        const MiniCPM5GpuLayer *ly = &m->layers[l];

        /* Q, K, V projections in parallel (xq8 already produced by fused add_rmsnorm_q8!) */
        if (use_sdot) {
            vk_cmd_dispatch(vk, p_qkv, ly->ds_q_mm, &pc_q_proj,  sizeof(pc_q_proj),  1, (q_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, p_qkv, ly->ds_k_mm, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, p_qkv, ly->ds_v_mm, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
        } else {
            vk_cmd_dispatch(vk, p_qkv, ly->ds_q_proj, &pc_q_proj,  sizeof(pc_q_proj),  1, (q_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, p_qkv, ly->ds_k_proj, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
            vk_cmd_dispatch(vk, p_qkv, ly->ds_v_proj, &pc_kv_proj, sizeof(pc_kv_proj), 1, (kv_dim + 3u) / 4u, 1);
        }
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKV_PROJ; }

        /* Fused split-half RoPE + FP16 KV cache append (NO QK-Norm) */
        vk_cmd_dispatch(vk, &m->pipe_rope_kv, ly->ds_rope_kv,
                        &pc_rkv, sizeof(pc_rkv), n_heads + n_kv, 1, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKNORM_ROPE; }

        /* GQA-8 Attention (GQA-8 FlashDecoding at pos >= 64) */
        if (use_flash_dec) {
            vk_cmd_dispatch(vk, &m->pipe_attn_split8, ly->ds_attn_split8,
                            &pc_attn_sp, sizeof(pc_attn_sp), split_gx, num_splits, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, &m->pipe_attn_reduce, m->ds_attn_reduce,
                            &pc_attn_rd, sizeof(pc_attn_rd), n_heads, 1, 1);
        } else {
            vk_cmd_dispatch(vk, &m->pipe_attn, ly->ds_attn,
                            &pc_attn, sizeof(pc_attn), n_heads, 1, 1);
        }
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_ATTN; }

        /* Output projection */
        if (use_sdot) {
            vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_attn, &pc_q8_qdim, sizeof(pc_q8_qdim), q8_q_gx, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, p_o, ly->ds_o_mm, &pc_o_proj, sizeof(pc_o_proj), 1, (dim + 3u) / 4u, 1);
        } else {
            vk_cmd_dispatch(vk, p_o, ly->ds_o_proj, &pc_o_proj, sizeof(pc_o_proj), 1, (dim + 3u) / 4u, 1);
        }
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_O_PROJ; }

        /* Fused residual add + post-attention RMSNorm (+ direct Q8_0 quantization!) */
        if (use_sdot) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, ly->ds_post_add_ln_q8,
                            &pc_add_ln_q8, sizeof(pc_add_ln_q8), 1, 1, 1);
        } else {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_post_add_ln,
                            &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
        }
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

        /* Fused Gate + Up + SwiGLU (xq8 already produced by add_rmsnorm_q8!) */
        if (use_fused) {
            if (is_q8) {
                const VkPipe *p_sw8 = m->opt_wide_all ? &m->pipe_matvec_q8_swiglu_wide : &m->pipe_matvec_q8_swiglu;
                vk_cmd_dispatch(vk, p_sw8, ly->ds_gate_up_swiglu,
                                &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 1u) / 2u, 1);
            } else if (use_sdot) {
                vk_cmd_dispatch(vk, &m->pipe_matvec_q4_sdot_swiglu_wide, ly->ds_gate_up_swiglu_sdot,
                                &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 1u) / 2u, 1);
            } else {
                vk_cmd_dispatch(vk, &m->pipe_matvec_q4_swiglu, ly->ds_gate_up_swiglu,
                                &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 1u) / 2u, 1);
            }
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_GATE_UP; }
        } else {
            if (use_sdot) {
                vk_cmd_dispatch(vk, p_gup, ly->ds_gate_mm, &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
                vk_cmd_dispatch(vk, p_gup, ly->ds_up_mm,   &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
            } else {
                vk_cmd_dispatch(vk, p_gup, ly->ds_gate_proj, &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
                vk_cmd_dispatch(vk, p_gup, ly->ds_up_proj,   &pc_up_proj, sizeof(pc_up_proj), 1, (ffn_dim + 3u) / 4u, 1);
            }
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_GATE_UP; }

            vk_cmd_dispatch(vk, &m->pipe_swiglu, m->ds_swiglu, &pc_sw, sizeof(pc_sw), sw_gx, 1, 1);
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_SWIGLU; }
        }

        /* Down projection */
        if (use_sdot) {
            vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_gate, &pc_q8_ffn, sizeof(pc_q8_ffn), q8_f_gx, 1, 1);
            vk_cmd_barrier(vk);
            vk_cmd_dispatch(vk, p_dn, ly->ds_down_mm, &pc_dn_proj, sizeof(pc_dn_proj), 1, (dim + 3u) / 4u, 1);
        } else {
            vk_cmd_dispatch(vk, p_dn, ly->ds_down_proj, &pc_dn_proj, sizeof(pc_dn_proj), 1, (dim + 3u) / 4u, 1);
        }
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_DOWN_PROJ; }

        /* Fused residual add + next input_ln / final_norm + lm_head */
        if (l + 1u < h->n_layers) {
            if (use_sdot) {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, ly->ds_next_add_ln_q8,
                                &pc_add_ln_q8, sizeof(pc_add_ln_q8), 1, 1, 1);
            } else {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, ly->ds_next_add_ln,
                                &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
            }
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }
        } else if (compute_logits) {
            if (lm_is_q8) {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->ds_final_add_ln_q8,
                                &pc_add_ln_q8, sizeof(pc_add_ln_q8), 1, 1, 1);
                vk_cmd_barrier(vk);
                const VkPipe *p_lm8 = m->opt_wide_all ? &m->pipe_matvec_q8_wide : &m->pipe_matvec_q8;
                vk_cmd_dispatch(vk, p_lm8, m->ds_lm_head,
                                &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            } else if (use_sdot && m->ds_lm_head_sdot) {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->ds_final_add_ln_q8,
                                &pc_add_ln_q8, sizeof(pc_add_ln_q8), 1, 1, 1);
                vk_cmd_barrier(vk);
                const VkPipe *p_lm4 = m->opt_wide_all ? &m->pipe_matvec_q4_sdot_wide : &m->pipe_matvec_q4_sdot;
                vk_cmd_dispatch(vk, p_lm4, m->ds_lm_head_sdot,
                                &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            } else {
                vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                                &pc_add_ln, sizeof(pc_add_ln), 1, 1, 1);
                vk_cmd_barrier(vk);
                const VkPipe *p_lm4 = m->opt_wide_all ? &m->pipe_matvec_q4_wide : &m->pipe_matvec_q4;
                vk_cmd_dispatch(vk, p_lm4, m->ds_lm_head,
                                &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            }
            if (use_gpu_ts) {
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++);
                seg_bucket[n_seg++] = PROF_FINAL_LM_HEAD;
            }
        } else {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm, m->ds_final_add_ln,
                            &pc_add_end, sizeof(pc_add_end), 1, 1, 1);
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
        prof->wall_ms += (mc5_now_ms() - t_wall0);
        prof->tokens  += 1u;
        prof->calls   += 1u;
    }
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

/* ==================== Vulkan GPU Batched SDOT Prefill ==================== */

const float *minicpm5_forward_batch(MiniCPM5Model *m, const uint32_t *token_ids,
                                    uint32_t n_tokens, uint32_t pos_start,
                                    bool compute_logits, ProfStats *prof) {
    if (!m || !token_ids || n_tokens == 0) return NULL;
    if (n_tokens > MINICPM5_MAX_PREFILL_BATCH) {
        fprintf(stderr, "[minicpm5] batch %u > MAX_PREFILL_BATCH %u\n",
                n_tokens, MINICPM5_MAX_PREFILL_BATCH);
        return NULL;
    }

    if (m->use_cpu || n_tokens < 2u || !m->vk->has_int_dot) {
        const float *logits = NULL;
        for (uint32_t i = 0; i < n_tokens; i++) {
            bool is_last = compute_logits && (i + 1u == n_tokens);
            logits = minicpm5_forward(m, token_ids[i], pos_start + i, is_last, prof);
            if (is_last && !logits) return NULL;
        }
        return logits;
    }

    const MaliV3Header *h = &m->cfg.hdr;
    if (pos_start + n_tokens > m->cfg.max_seq_len) {
        fprintf(stderr, "[minicpm5] batch [%u..%u) exceeds max_seq_len %u\n",
                pos_start, pos_start + n_tokens, m->cfg.max_seq_len);
        return NULL;
    }

    VkCtx *vk = m->vk;
    const uint32_t dim      = h->dim;
    const uint32_t ffn_dim  = h->ffn_dim;
    const uint32_t n_heads  = h->n_heads;
    const uint32_t n_kv     = h->n_kv_heads;
    const uint32_t head_dim = h->head_dim;
    const uint32_t q_dim    = n_heads * head_dim;
    const uint32_t kv_dim   = n_kv * head_dim;
    const uint32_t vocab    = h->vocab_size;
    const uint32_t T        = n_tokens;
    const bool is_q8        = (h->quant_type == MALI_QUANT_Q8_0);
    const bool lm_is_q8     = (h->lm_head_quant == MALI_QUANT_Q8_0);
    const VkPipe *pipe_mm   = is_q8 ? &m->pipe_matmul_q8
                                    : (m->opt_fast_matmul ? &m->pipe_matmul_q4_fast : &m->pipe_matmul_q4);

    const uint32_t max_q = 2u + h->n_layers * 9u + 2u;
    bool use_gpu_ts = (prof != NULL) && (vk_ctx_enable_timestamps(vk, max_q) == 0);
    if (prof) prof->gpu_timestamps = use_gpu_ts;

    double t_wall0 = prof ? mc5_now_ms() : 0.0;

    /* 1. Direct CPU FP16 -> FP32 embedding lookup for T tokens */
    double t_emb0 = prof ? mc5_now_ms() : 0.0;
    float *x_dst = (float *)m->b_x.ptr;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t tid = token_ids[t];
        if (tid >= vocab) tid = 0;
        const uint16_t *emb_row = m->embed_f16 + (size_t)tid * dim;
        float *row_dst = x_dst + (size_t)t * dim;
        for (uint32_t i = 0; i < dim; i++) row_dst[i] = fp16_to_fp32(emb_row[i]);
    }
    vk_buf_flush(vk, &m->b_x, 0, (VkDeviceSize)T * dim * sizeof(float));
    if (prof) prof->ms[PROF_EMBED] += (mc5_now_ms() - t_emb0);

    /* 2. Record all 42 batched SDOT layers */
    if (vk_cmd_begin(vk) != 0) return NULL;
    if (use_gpu_ts) vk_cmd_reset_queries(vk, 0, max_q);

    uint32_t qidx = 0;
    ProfBucket seg_bucket[512];
    uint32_t n_seg = 0;
    if (use_gpu_ts) vk_cmd_write_timestamp(vk, qidx++);

    const PcAddRmsNormQ8 pc_ln_only_q8  = { dim, h->rms_eps, 0u, 0u, T };
    const PcAddRmsNormQ8 pc_add_ln_q8   = { dim, h->rms_eps, 1u, 0u, T };
    const PcAddRmsNormQ8 pc_add_end_q8  = { dim, h->rms_eps, 2u, 0u, T };
    const PcAddRmsNormQ8 pc_final_ln_q8 = { dim, h->rms_eps, 3u, T - 1u, T };
    const PcQuantQ8      pc_q8_qdim     = { q_dim / 32u,   T };
    const PcQuantQ8      pc_q8_ffn      = { ffn_dim / 32u, T };
    const PcMatmul       pc_q_mm        = { q_dim,    dim / 32u,     T };
    const PcMatmul       pc_kv_mm       = { kv_dim,   dim / 32u,     T };
    const PcMatmul       pc_o_mm        = { dim,      q_dim / 32u,   T };
    const PcMatmul       pc_up_mm       = { ffn_dim,  dim / 32u,     T };
    const PcMatmul       pc_dn_mm       = { dim,      ffn_dim / 32u, T };
    const PcMatvec       pc_lm_head     = { vocab,    dim / 32u };
    const PcRopeKv       pc_rkv         = { n_heads, n_kv, head_dim, pos_start, h->rope_theta };
    const PcAttn         pc_attn        = { n_heads, n_kv, head_dim, pos_start, 1.0f / sqrtf((float)head_dim) };

    const uint32_t mm_gx   = (T + 31u) / 32u;
    const uint32_t q8_q_gx = (q_dim / 32u + 15u) / 16u;
    const uint32_t q8_f_gx = (ffn_dim / 32u + 15u) / 16u;

    /* Fused Layer 0 RMSNorm -> block-major Q8_0 across all T tokens */
    vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->layers[0].ds_in_ln_q8,
                    &pc_ln_only_q8, sizeof(pc_ln_only_q8), T, 1, 1);
    vk_cmd_barrier(vk);
    if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

    for (uint32_t l = 0; l < h->n_layers; l++) {
        const MiniCPM5GpuLayer *ly = &m->layers[l];

        vk_cmd_dispatch(vk, pipe_mm, ly->ds_q_mm, &pc_q_mm,  sizeof(pc_q_mm),  mm_gx, (q_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, pipe_mm, ly->ds_k_mm, &pc_kv_mm, sizeof(pc_kv_mm), mm_gx, (kv_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, pipe_mm, ly->ds_v_mm, &pc_kv_mm, sizeof(pc_kv_mm), mm_gx, (kv_dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKV_PROJ; }

        vk_cmd_dispatch(vk, &m->pipe_rope_kv, ly->ds_rope_kv, &pc_rkv, sizeof(pc_rkv), n_heads + n_kv, T, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_QKNORM_ROPE; }

        vk_cmd_dispatch(vk, &m->pipe_attn, ly->ds_attn, &pc_attn, sizeof(pc_attn), n_heads, T, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_ATTN; }

        vk_cmd_dispatch(vk, &m->pipe_quantize_q8, m->ds_q8_attn, &pc_q8_qdim, sizeof(pc_q8_qdim), q8_q_gx, T, 1);
        vk_cmd_barrier(vk);
        vk_cmd_dispatch(vk, pipe_mm, ly->ds_o_mm, &pc_o_mm, sizeof(pc_o_mm), mm_gx, (dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_O_PROJ; }

        /* Fused residual add + post-attention RMSNorm + direct block-major Q8_0! */
        vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, ly->ds_post_add_ln_q8,
                        &pc_add_ln_q8, sizeof(pc_add_ln_q8), T, 1, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }

        vk_cmd_dispatch(vk, pipe_mm, ly->ds_gate_mm, &pc_up_mm, sizeof(pc_up_mm), mm_gx, (ffn_dim + 7u) / 8u, 1);
        vk_cmd_dispatch(vk, pipe_mm, ly->ds_up_mm,   &pc_up_mm, sizeof(pc_up_mm), mm_gx, (ffn_dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_GATE_UP; }

        /* Fused SwiGLU + direct block-major Q8_0 quantization (eliminates 42 dispatches & barriers!) */
        vk_cmd_dispatch(vk, &m->pipe_swiglu_q8, m->ds_swiglu_q8, &pc_q8_ffn, sizeof(pc_q8_ffn), q8_f_gx, T, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_SWIGLU; }

        vk_cmd_dispatch(vk, pipe_mm, ly->ds_down_mm, &pc_dn_mm, sizeof(pc_dn_mm), mm_gx, (dim + 7u) / 8u, 1);
        vk_cmd_barrier(vk);
        if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_DOWN_PROJ; }

        if (l + 1u < h->n_layers) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, ly->ds_next_add_ln_q8,
                            &pc_add_ln_q8, sizeof(pc_add_ln_q8), T, 1, 1);
            vk_cmd_barrier(vk);
            if (use_gpu_ts) { vk_cmd_write_timestamp(vk, qidx++); seg_bucket[n_seg++] = PROF_RMSNORM_RES; }
        } else if (compute_logits) {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->ds_final_add_ln_q8,
                            &pc_final_ln_q8, sizeof(pc_final_ln_q8), 1, 1, 1);
            vk_cmd_barrier(vk);
            if (lm_is_q8) {
                const VkPipe *p_lm8 = m->opt_wide_all ? &m->pipe_matvec_q8_wide : &m->pipe_matvec_q8;
                vk_cmd_dispatch(vk, p_lm8, m->ds_lm_head, &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            } else {
                const VkPipe *p_lm4 = m->opt_wide_all ? &m->pipe_matvec_q4_sdot_wide : &m->pipe_matvec_q4_sdot;
                vk_cmd_dispatch(vk, p_lm4, m->ds_lm_head_sdot, &pc_lm_head, sizeof(pc_lm_head), 1, (vocab + 3u) / 4u, 1);
            }
            if (use_gpu_ts) {
                vk_cmd_barrier(vk);
                vk_cmd_write_timestamp(vk, qidx++);
                seg_bucket[n_seg++] = PROF_FINAL_LM_HEAD;
            }
        } else {
            vk_cmd_dispatch(vk, &m->pipe_add_rmsnorm_q8, m->ds_final_add_ln_q8,
                            &pc_add_end_q8, sizeof(pc_add_end_q8), T, 1, 1);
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
        prof->wall_ms += (mc5_now_ms() - t_wall0);
        prof->tokens  += T;
        prof->calls   += 1u;
    }
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}
