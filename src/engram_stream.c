#define _GNU_SOURCE
#include "engram_stream.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct __attribute__((packed)) {
    char     magic[4];      /* "MENG" */
    uint32_t version;       /* 1 */
    uint32_t n_tables;
    uint32_t n_rows;
    uint32_t row_dim;
    uint32_t row_bytes;
    uint32_t quant_type;
    uint32_t ngram_order;
    uint64_t hash_seed;
} MengHeader;

/* Standard GGML IQ4_NL non-linear 4-bit lookup table */
static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static double eg_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static float eg_fp16_to_fp32(uint16_t h) {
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

uint32_t engram_hash_row(uint32_t table_idx, uint32_t tok_m2, uint32_t tok_m1,
                         uint32_t tok_cur, uint32_t n_rows, uint64_t seed) {
    if (n_rows == 0) return 0;
    uint64_t h = seed ^ ((uint64_t)table_idx * 0x9E3779B97F4A7C15ULL);
    h ^= (uint64_t)tok_cur * 0xBF58476D1CE4E5B9ULL;
    h ^= (uint64_t)tok_m1  * 0x94D049BB133111EBULL;
    h ^= (uint64_t)tok_m2  * 0xD6E8FEB86659FD93ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (uint32_t)(h % (uint64_t)n_rows);
}

void engram_dequant_iq4_nl(const uint8_t *src, float *dst, uint32_t n_elems) {
    uint32_t nb = n_elems / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 18u;
        uint16_t d16;
        memcpy(&d16, blk, sizeof(d16));
        float scale = eg_fp16_to_fp32(d16);
        const uint8_t *qs = blk + 2;
        float *out = dst + (size_t)b * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            uint8_t byte = qs[j];
            out[j * 2u + 0u] = scale * (float)KVALUES_IQ4NL[byte & 0x0Fu];
            out[j * 2u + 1u] = scale * (float)KVALUES_IQ4NL[(byte >> 4u) & 0x0Fu];
        }
    }
}

typedef struct {
    EngramStream *es;
    uint32_t      wid;
    uint32_t      t_start;
    uint32_t      t_end;
} EngramJob;

static EngramJob g_eg_jobs[ENGRAM_WORKERS];

static void *engram_worker_fn(void *arg) {
    EngramJob *j = (EngramJob *)arg;
    EngramStream *es = j->es;
    uint8_t *bounce = (uint8_t *)es->bounce[j->wid];
    const uint32_t rb = es->cfg.row_bytes;
    const uint32_t rd = es->cfg.row_dim;

    for (uint32_t t = j->t_start; t < j->t_end; t++) {
        uint64_t row_idx = es->req_rows[t];
        uint64_t foff = es->data_offset +
                        ((uint64_t)t * (uint64_t)es->cfg.n_rows + row_idx) * (uint64_t)rb;
        uint64_t aligned_off = foff & ~(uint64_t)(UFS_BLOCK_ALIGN - 1u);
        size_t   skip        = (size_t)(foff - aligned_off);
        size_t   read_len    = (skip + rb + UFS_BLOCK_ALIGN - 1u) & ~(size_t)(UFS_BLOCK_ALIGN - 1u);
        if (aligned_off + read_len > es->ufs.file_size) {
            read_len = (size_t)(es->ufs.file_size - aligned_off);
        }

        if (ufs_pread(&es->ufs, bounce, read_len, aligned_off) != 0) {
            memset(es->req_dst + (size_t)t * rd, 0, (size_t)rd * sizeof(float));
            continue;
        }

        const uint8_t *row_ptr = bounce + skip;
        float *dst = es->req_dst + (size_t)t * rd;
        if (es->cfg.quant_type == ENGRAM_QUANT_IQ4_NL) {
            engram_dequant_iq4_nl(row_ptr, dst, rd);
        } else if (es->cfg.quant_type == ENGRAM_QUANT_FP16) {
            const uint16_t *h16 = (const uint16_t *)row_ptr;
            for (uint32_t i = 0; i < rd; i++) dst[i] = eg_fp16_to_fp32(h16[i]);
        } else {
            memcpy(dst, row_ptr, (size_t)rd * sizeof(float));
        }
    }
    return NULL;
}

int engram_stream_open(EngramStream *es, const char *path) {
    memset(es, 0, sizeof(*es));
    if (ufs_stream_open(&es->ufs, path, true) != 0) return -1;

    MengHeader hdr;
    if (ufs_pread(&es->ufs, &hdr, sizeof(hdr), 0) != 0 ||
        memcmp(hdr.magic, "MENG", 4) != 0 || hdr.version != 1) {
        fprintf(stderr, "[engram] invalid MENG header in '%s'\n", path);
        ufs_stream_close(&es->ufs);
        return -1;
    }

    if (hdr.n_tables == 0 || hdr.n_tables > 64u || hdr.row_dim == 0 || hdr.row_bytes == 0) {
        fprintf(stderr, "[engram] invalid MENG dims (tables=%u dim=%u bytes=%u)\n",
                hdr.n_tables, hdr.row_dim, hdr.row_bytes);
        ufs_stream_close(&es->ufs);
        return -1;
    }

    es->cfg.n_tables    = hdr.n_tables;
    es->cfg.n_rows      = hdr.n_rows;
    es->cfg.row_dim     = hdr.row_dim;
    es->cfg.row_bytes   = hdr.row_bytes;
    es->cfg.quant_type  = hdr.quant_type;
    es->cfg.ngram_order = hdr.ngram_order;
    es->cfg.hash_seed   = hdr.hash_seed;
    es->data_offset     = 4096ULL;

    es->bounce_sz = ((size_t)hdr.row_bytes + 2u * UFS_BLOCK_ALIGN);
    for (uint32_t w = 0; w < ENGRAM_WORKERS; w++) {
        es->bounce[w] = ufs_alloc_aligned(es->bounce_sz);
        if (!es->bounce[w]) {
            engram_stream_close(es);
            return -1;
        }
    }

    es->active = true;
    return 0;
}

void engram_stream_close(EngramStream *es) {
    if (!es) return;
    if (es->inflight) engram_wait(es);
    for (uint32_t w = 0; w < ENGRAM_WORKERS; w++) {
        ufs_free_aligned(es->bounce[w]);
        es->bounce[w] = NULL;
    }
    ufs_stream_close(&es->ufs);
    es->active = false;
}

int engram_prefetch_async(EngramStream *es, uint32_t tok_m2, uint32_t tok_m1,
                          uint32_t tok_cur, float *dst_f32) {
    if (!es || !es->active || !dst_f32) return -1;
    if (es->inflight) engram_wait(es);

    es->req_t0_ms = eg_now_ms();
    es->req_dst   = dst_f32;
    for (uint32_t t = 0; t < es->cfg.n_tables; t++) {
        uint32_t m2 = (es->cfg.ngram_order >= 3u) ? tok_m2 : 0u;
        es->req_rows[t] = engram_hash_row(t, m2, tok_m1, tok_cur,
                                          es->cfg.n_rows, es->cfg.hash_seed);
    }

    uint32_t nw = ENGRAM_WORKERS;
    if (nw > es->cfg.n_tables) nw = es->cfg.n_tables;
    for (uint32_t w = 0; w < nw; w++) {
        g_eg_jobs[w].es      = es;
        g_eg_jobs[w].wid     = w;
        g_eg_jobs[w].t_start = (es->cfg.n_tables * w) / nw;
        g_eg_jobs[w].t_end   = (es->cfg.n_tables * (w + 1u)) / nw;
        pthread_create(&es->workers[w], NULL, engram_worker_fn, &g_eg_jobs[w]);
    }
    es->inflight = true;
    return 0;
}

int engram_wait(EngramStream *es) {
    if (!es || !es->inflight) return 0;
    uint32_t nw = ENGRAM_WORKERS;
    if (nw > es->cfg.n_tables) nw = es->cfg.n_tables;
    for (uint32_t w = 0; w < nw; w++) {
        pthread_join(es->workers[w], NULL);
    }
    es->inflight = false;
    es->ufs_ms += (eg_now_ms() - es->req_t0_ms);
    es->lookups++;
    es->bytes_read += (uint64_t)es->cfg.n_tables * (uint64_t)es->cfg.row_bytes;
    return 0;
}
