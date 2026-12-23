#ifndef MALI_EXPERT_CACHE_H
#define MALI_EXPERT_CACHE_H

#include "ufs_stream.h"
#include "vk_ctx.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define EXPERT_MAX_SLABS   8u
#define EXPERT_MAX_WORKERS 4u
/* Strict per-slab cap <= 1.7 GB (safely under Mali-G720 maxStorageBufferRange = 2 GB) */
#define EXPERT_MAX_SLAB_BYTES (1700ULL * 1024ULL * 1024ULL)

typedef struct {
    VkBuf    buf;
    uint32_t num_slots;
    uint32_t base_slot_idx;
} ExpertSlab;

typedef struct {
    int32_t  key;       /* layer * n_experts + expert_id, or -1 if empty */
    uint32_t slab_id;
    uint32_t local_idx; /* slot index within slab */
    int32_t  prev;      /* LRU doubly-linked list */
    int32_t  next;
    bool     pinned;    /* optional hot-expert pin */
    bool     locked;    /* active during current layer dispatch (never evict) */
} ExpertSlot;

typedef struct {
    uint32_t slab_id;
    uint64_t byte_offset;
    uint32_t slot_idx;
} ExpertLoc;

typedef struct {
    VkCtx     *vk;
    UfsStream  ufs;
    uint64_t   data_offset;   /* file offset to expert 0 (4096 if header, or 0 for raw flat file) */

    uint32_t   n_layers;
    uint32_t   n_experts;     /* experts per layer (e.g. 256) */
    uint32_t   total_experts; /* n_layers * n_experts (e.g. 10240) */
    uint64_t   expert_bytes;  /* exact 4 KB-aligned size of 1 routed expert (e.g. 1,769,472 B) */

    ExpertSlab slabs[EXPERT_MAX_SLABS];
    uint32_t   n_slabs;
    uint32_t   total_slots;

    ExpertSlot *slots;        /* [total_slots] */
    int32_t    *key_to_slot;  /* [total_experts], -1 = not cached */
    uint64_t   *access_count; /* [total_experts] frequency counter for warm-start */
    int32_t     lru_head;     /* most recently used */
    int32_t     lru_tail;     /* least recently used (eviction candidate) */

    void       *bounce[EXPERT_MAX_WORKERS];
    uint32_t    n_workers;

    /* Telemetry */
    uint64_t    hits;
    uint64_t    misses;
    uint64_t    evictions;
    uint64_t    bytes_read;
    double      ufs_ms;
    double      cache_mb;
} ExpertCache;

/* Initialize slab-allocated unified-memory LRU expert cache backed by O_DIRECT file. */
int  expert_cache_init(ExpertCache *ec, VkCtx *vk, const char *experts_path,
                       uint64_t data_offset, uint32_t n_layers, uint32_t n_experts,
                       uint64_t expert_bytes, uint32_t budget_mb, uint32_t n_workers);
void expert_cache_destroy(ExpertCache *ec);

/* Fetch a batch of k experts for `layer` (e.g. top-8 routed experts):
 * - Hits return O(1) immediately and move to LRU head.
 * - Misses evict LRU victims and load in parallel via O_DIRECT pread() workers.
 * - All k returned slots are locked against mutual eviction during this batch. */
int  expert_cache_fetch_batch(ExpertCache *ec, uint32_t layer,
                              const uint32_t *expert_ids, uint32_t k,
                              ExpertLoc *out_locs);

/* Pin an expert slot if cached (optional hot-expert pinning). */
void expert_cache_pin(ExpertCache *ec, uint32_t layer, uint32_t expert_id, bool pin);

/* Warm-start persistence: save/load top frequent experts (qwen4_hot_experts.bin). */
int  expert_cache_save_hot(const ExpertCache *ec, const char *path);
int  expert_cache_load_hot(ExpertCache *ec, const char *path);

static inline double expert_cache_hit_rate(const ExpertCache *ec) {
    uint64_t tot = ec->hits + ec->misses;
    return (tot > 0) ? ((double)ec->hits / (double)tot) : 0.0;
}

#endif /* MALI_EXPERT_CACHE_H */
