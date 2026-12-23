#ifndef MALI_ENGRAM_STREAM_H
#define MALI_ENGRAM_STREAM_H

#include "ufs_stream.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ENGRAM_QUANT_IQ4_NL 0u
#define ENGRAM_QUANT_FP16   1u
#define ENGRAM_QUANT_FP32   2u

#define ENGRAM_WORKERS 4u

typedef struct {
    uint32_t n_tables;      /* e.g. 16 */
    uint32_t n_rows;        /* rows per table */
    uint32_t row_dim;       /* values per row (e.g. 128 -> 16*128 = 2048) */
    uint32_t row_bytes;     /* stride per row on disk (4 KB-aligned or exact block) */
    uint32_t quant_type;    /* ENGRAM_QUANT_* */
    uint32_t ngram_order;   /* 2 = bigram, 3 = trigram */
    uint64_t hash_seed;
} EngramConfig;

typedef struct EngramStream {
    UfsStream    ufs;
    EngramConfig cfg;
    uint64_t     data_offset; /* 4096 */
    bool         active;

    /* Async background prefetch state (overlaps behind Layers 0-1 GPU compute) */
    pthread_t    workers[ENGRAM_WORKERS];
    void        *bounce[ENGRAM_WORKERS];
    size_t       bounce_sz;

    uint32_t     req_rows[64];
    float       *req_dst;
    bool         inflight;
    double       req_t0_ms;

    /* Telemetry */
    uint64_t     lookups;
    double       ufs_ms;
    uint64_t     bytes_read;
} EngramStream;

/* Deterministic splitmix64 n-gram row hash (shared by packer & CPU reference). */
uint32_t engram_hash_row(uint32_t table_idx, uint32_t tok_m2, uint32_t tok_m1,
                         uint32_t tok_cur, uint32_t n_rows, uint64_t seed);

/* Dequantize one IQ4_NL row (blocks of 32: 2B fp16 scale + 16B nibbles = 18B/block). */
void engram_dequant_iq4_nl(const uint8_t *src, float *dst, uint32_t n_elems);

int  engram_stream_open(EngramStream *es, const char *path);
void engram_stream_close(EngramStream *es);

/* Launch async O_DIRECT lookup of all n_tables rows into dst_f32[n_tables * row_dim]. */
int  engram_prefetch_async(EngramStream *es, uint32_t tok_m2, uint32_t tok_m1,
                           uint32_t tok_cur, float *dst_f32);

/* Wait for in-flight async lookup to finish before Layer 2 consumes dst_f32. */
int  engram_wait(EngramStream *es);

#endif /* MALI_ENGRAM_STREAM_H */
