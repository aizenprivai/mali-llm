#define _GNU_SOURCE
#include "expert_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double ec_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void lru_detach(ExpertCache *ec, int32_t s) {
    int32_t p = ec->slots[s].prev;
    int32_t n = ec->slots[s].next;
    if (p >= 0) ec->slots[p].next = n;
    else        ec->lru_head = n;
    if (n >= 0) ec->slots[n].prev = p;
    else        ec->lru_tail = p;
    ec->slots[s].prev = -1;
    ec->slots[s].next = -1;
}

static void lru_push_front(ExpertCache *ec, int32_t s) {
    ec->slots[s].prev = -1;
    ec->slots[s].next = ec->lru_head;
    if (ec->lru_head >= 0) ec->slots[ec->lru_head].prev = s;
    else                   ec->lru_tail = s;
    ec->lru_head = s;
}

static int32_t lru_pick_victim(ExpertCache *ec) {
    /* First prefer any unlocked, unpinned slot from tail */
    for (int32_t s = ec->lru_tail; s >= 0; s = ec->slots[s].prev) {
        if (!ec->slots[s].locked && !ec->slots[s].pinned) return s;
    }
    /* Fallback: allow evicting a pinned (but unlocked) slot if user over-pinned */
    for (int32_t s = ec->lru_tail; s >= 0; s = ec->slots[s].prev) {
        if (!ec->slots[s].locked) return s;
    }
    return -1;
}

int expert_cache_init(ExpertCache *ec, VkCtx *vk, const char *experts_path,
                      uint64_t data_offset, uint32_t n_layers, uint32_t n_experts,
                      uint64_t expert_bytes, uint32_t budget_mb, uint32_t n_workers) {
    memset(ec, 0, sizeof(*ec));
    ec->vk = vk;
    ec->data_offset   = data_offset;
    ec->n_layers      = n_layers;
    ec->n_experts     = n_experts;
    ec->total_experts = n_layers * n_experts;
    ec->expert_bytes  = expert_bytes;
    ec->lru_head      = -1;
    ec->lru_tail      = -1;

    if (n_workers == 0) n_workers = 4;
    if (n_workers > EXPERT_MAX_WORKERS) n_workers = EXPERT_MAX_WORKERS;
    ec->n_workers = n_workers;

    if ((expert_bytes % UFS_BLOCK_ALIGN) != 0) {
        fprintf(stderr, "[expert_cache] expert_bytes %llu not 4KB-aligned\n",
                (unsigned long long)expert_bytes);
        return -1;
    }

    if (ufs_stream_open(&ec->ufs, experts_path, true) != 0) {
        return -1;
    }

    uint64_t expected_end = data_offset + (uint64_t)ec->total_experts * expert_bytes;
    if (ec->ufs.file_size < expected_end) {
        fprintf(stderr, "[expert_cache] '%s' too small (%llu < %llu)\n",
                experts_path, (unsigned long long)ec->ufs.file_size,
                (unsigned long long)expected_end);
        ufs_stream_close(&ec->ufs);
        return -1;
    }

    /* Compute total slots from budget_mb (at least 16 slots, capped at total_experts) */
    uint64_t budget_bytes = (uint64_t)budget_mb * 1024ULL * 1024ULL;
    uint32_t want_slots = (uint32_t)(budget_bytes / expert_bytes);
    if (want_slots < 16u) want_slots = 16u;
    if (want_slots > ec->total_experts) want_slots = ec->total_experts;

    /* Respect Mali-G720 maxStorageBufferRange = 2 GB: split into slabs <= 1.7 GB */
    uint64_t max_slab = EXPERT_MAX_SLAB_BYTES;
    if (vk && vk->max_storage_buf_range > 0 && max_slab > vk->max_storage_buf_range) {
        max_slab = vk->max_storage_buf_range;
    }
    uint32_t max_slots_per_slab = (uint32_t)(max_slab / expert_bytes);
    if (max_slots_per_slab == 0) max_slots_per_slab = 1;

    uint32_t rem = want_slots;
    uint32_t base_idx = 0;
    size_t total_gpu_bytes = 0;

    while (rem > 0 && ec->n_slabs < EXPERT_MAX_SLABS) {
        uint32_t take = (rem > max_slots_per_slab) ? max_slots_per_slab : rem;
        VkDeviceSize slab_bytes = (VkDeviceSize)take * (VkDeviceSize)expert_bytes;

        ExpertSlab *sl = &ec->slabs[ec->n_slabs];
        if (vk_buf_create(vk, &sl->buf, slab_bytes) != 0) {
            fprintf(stderr, "[expert_cache] failed to allocate slab %u (%llu MB)\n",
                    ec->n_slabs, (unsigned long long)(slab_bytes / (1024ULL * 1024ULL)));
            expert_cache_destroy(ec);
            return -1;
        }
        sl->num_slots     = take;
        sl->base_slot_idx = base_idx;
        ec->n_slabs++;
        base_idx += take;
        rem -= take;
        total_gpu_bytes += (size_t)slab_bytes;
    }

    ec->total_slots = base_idx;
    ec->cache_mb    = (double)total_gpu_bytes / (1024.0 * 1024.0);

    ec->slots        = (ExpertSlot *)calloc(ec->total_slots, sizeof(ExpertSlot));
    ec->key_to_slot  = (int32_t *)malloc((size_t)ec->total_experts * sizeof(int32_t));
    ec->access_count = (uint64_t *)calloc(ec->total_experts, sizeof(uint64_t));
    if (!ec->slots || !ec->key_to_slot || !ec->access_count) {
        expert_cache_destroy(ec);
        return -1;
    }

    for (uint32_t i = 0; i < ec->total_experts; i++) ec->key_to_slot[i] = -1;

    /* Populate slot metadata and build initial empty LRU list */
    for (uint32_t s = 0; s < ec->n_slabs; s++) {
        for (uint32_t j = 0; j < ec->slabs[s].num_slots; j++) {
            uint32_t idx = ec->slabs[s].base_slot_idx + j;
            ec->slots[idx].key       = -1;
            ec->slots[idx].slab_id   = s;
            ec->slots[idx].local_idx = j;
            ec->slots[idx].prev      = -1;
            ec->slots[idx].next      = -1;
            lru_push_front(ec, (int32_t)idx);
        }
    }

    for (uint32_t w = 0; w < ec->n_workers; w++) {
        ec->bounce[w] = ufs_alloc_aligned((size_t)expert_bytes);
        if (!ec->bounce[w]) {
            expert_cache_destroy(ec);
            return -1;
        }
    }

    return 0;
}

void expert_cache_destroy(ExpertCache *ec) {
    if (!ec) return;
    for (uint32_t w = 0; w < EXPERT_MAX_WORKERS; w++) {
        ufs_free_aligned(ec->bounce[w]);
        ec->bounce[w] = NULL;
    }
    if (ec->vk) {
        for (uint32_t s = 0; s < ec->n_slabs; s++) {
            vk_buf_destroy(ec->vk, &ec->slabs[s].buf);
        }
    }
    ufs_stream_close(&ec->ufs);
    free(ec->slots);
    free(ec->key_to_slot);
    free(ec->access_count);
    memset(ec, 0, sizeof(*ec));
}

typedef struct {
    ExpertCache *ec;
    uint32_t     wid;
    uint32_t     miss_indices[16];
    uint32_t     miss_keys[16];
    uint32_t     miss_slots[16];
    uint32_t     n_items;
    int          rc;
} MissWorkerJob;

static void *miss_worker_fn(void *arg) {
    MissWorkerJob *j = (MissWorkerJob *)arg;
    ExpertCache *ec = j->ec;
    uint8_t *bounce = (uint8_t *)ec->bounce[j->wid];
    j->rc = 0;

    for (uint32_t i = 0; i < j->n_items; i++) {
        uint32_t key  = j->miss_keys[i];
        uint32_t slot = j->miss_slots[i];
        uint64_t foff = ec->data_offset + (uint64_t)key * ec->expert_bytes;

        /* Read via O_DIRECT into 4 KB-aligned bounce buffer, then copy into mapped unified VkBuf */
        if (ufs_pread(&ec->ufs, bounce, (size_t)ec->expert_bytes, foff) != 0) {
            j->rc = -1;
            return NULL;
        }
        ExpertSlot *es = &ec->slots[slot];
        uint8_t *dst = (uint8_t *)ec->slabs[es->slab_id].buf.ptr +
                       (size_t)es->local_idx * (size_t)ec->expert_bytes;
        memcpy(dst, bounce, (size_t)ec->expert_bytes);
    }
    return NULL;
}

int expert_cache_fetch_batch(ExpertCache *ec, uint32_t layer,
                             const uint32_t *expert_ids, uint32_t k,
                             ExpertLoc *out_locs) {
    if (!ec || !expert_ids || !out_locs || k == 0 || k > 16u || layer >= ec->n_layers) {
        return -1;
    }

    uint32_t locked_slots[16];
    uint32_t n_locked = 0;

    uint32_t miss_k[16];
    uint32_t miss_keys[16];
    uint32_t miss_slots[16];
    uint32_t n_miss = 0;

    /* Phase 1: resolve all hits first and lock them so misses cannot evict them */
    for (uint32_t i = 0; i < k; i++) {
        uint32_t eid = expert_ids[i];
        if (eid >= ec->n_experts) return -1;
        uint32_t key = layer * ec->n_experts + eid;
        ec->access_count[key]++;

        int32_t slot = ec->key_to_slot[key];
        if (slot >= 0) {
            ec->hits++;
            lru_detach(ec, slot);
            lru_push_front(ec, slot);
            if (!ec->slots[slot].locked) {
                ec->slots[slot].locked = true;
                locked_slots[n_locked++] = (uint32_t)slot;
            }
            out_locs[i].slab_id     = ec->slots[slot].slab_id;
            out_locs[i].byte_offset = (uint64_t)ec->slots[slot].local_idx * ec->expert_bytes;
            out_locs[i].slot_idx    = (uint32_t)slot;
        } else {
            miss_k[n_miss]    = i;
            miss_keys[n_miss] = key;
            n_miss++;
        }
    }

    /* Phase 2: assign LRU victims for misses and lock them too */
    for (uint32_t m = 0; m < n_miss; m++) {
        uint32_t key = miss_keys[m];
        /* Guard against duplicate expert IDs within the same batch */
        int32_t existing = ec->key_to_slot[key];
        if (existing >= 0) {
            uint32_t i = miss_k[m];
            out_locs[i].slab_id     = ec->slots[existing].slab_id;
            out_locs[i].byte_offset = (uint64_t)ec->slots[existing].local_idx * ec->expert_bytes;
            out_locs[i].slot_idx    = (uint32_t)existing;
            miss_slots[m] = UINT32_MAX;
            continue;
        }

        int32_t victim = lru_pick_victim(ec);
        if (victim < 0) {
            for (uint32_t u = 0; u < n_locked; u++) ec->slots[locked_slots[u]].locked = false;
            return -1;
        }
        if (ec->slots[victim].key >= 0) {
            ec->key_to_slot[ec->slots[victim].key] = -1;
            ec->evictions++;
        }
        ec->slots[victim].key    = (int32_t)key;
        ec->slots[victim].pinned = false;
        ec->slots[victim].locked = true;
        locked_slots[n_locked++] = (uint32_t)victim;
        ec->key_to_slot[key]     = victim;
        lru_detach(ec, victim);
        lru_push_front(ec, victim);

        uint32_t i = miss_k[m];
        out_locs[i].slab_id     = ec->slots[victim].slab_id;
        out_locs[i].byte_offset = (uint64_t)ec->slots[victim].local_idx * ec->expert_bytes;
        out_locs[i].slot_idx    = (uint32_t)victim;
        miss_slots[m]           = (uint32_t)victim;
        ec->misses++;
    }

    /* Phase 3: load all cold misses in parallel across O_DIRECT worker threads */
    int rc = 0;
    uint32_t real_misses = 0;
    for (uint32_t m = 0; m < n_miss; m++) {
        if (miss_slots[m] != UINT32_MAX) real_misses++;
    }

    if (real_misses > 0) {
        double t0 = ec_now_ms();
        uint32_t nw = ec->n_workers;
        if (nw > real_misses) nw = real_misses;

        MissWorkerJob jobs[EXPERT_MAX_WORKERS];
        memset(jobs, 0, sizeof(jobs));
        for (uint32_t w = 0; w < nw; w++) {
            jobs[w].ec  = ec;
            jobs[w].wid = w;
        }
        uint32_t rr = 0;
        for (uint32_t m = 0; m < n_miss; m++) {
            if (miss_slots[m] == UINT32_MAX) continue;
            uint32_t w = rr % nw;
            uint32_t idx = jobs[w].n_items++;
            jobs[w].miss_keys[idx]  = miss_keys[m];
            jobs[w].miss_slots[idx] = miss_slots[m];
            rr++;
        }

        if (nw == 1u) {
            miss_worker_fn(&jobs[0]);
            rc = jobs[0].rc;
        } else {
            pthread_t th[EXPERT_MAX_WORKERS];
            for (uint32_t w = 0; w < nw; w++) pthread_create(&th[w], NULL, miss_worker_fn, &jobs[w]);
            for (uint32_t w = 0; w < nw; w++) {
                pthread_join(th[w], NULL);
                if (jobs[w].rc != 0) rc = -1;
            }
        }

        ec->ufs_ms     += (ec_now_ms() - t0);
        ec->bytes_read += (uint64_t)real_misses * ec->expert_bytes;
    }

    for (uint32_t u = 0; u < n_locked; u++) ec->slots[locked_slots[u]].locked = false;
    return rc;
}

void expert_cache_pin(ExpertCache *ec, uint32_t layer, uint32_t expert_id, bool pin) {
    if (!ec || layer >= ec->n_layers || expert_id >= ec->n_experts) return;
    int32_t slot = ec->key_to_slot[layer * ec->n_experts + expert_id];
    if (slot >= 0) ec->slots[slot].pinned = pin;
}

typedef struct {
    uint32_t key;
    uint64_t count;
} HotPair;

static int cmp_hot_desc(const void *a, const void *b) {
    uint64_t ca = ((const HotPair *)a)->count;
    uint64_t cb = ((const HotPair *)b)->count;
    if (cb > ca) return 1;
    if (cb < ca) return -1;
    return 0;
}

int expert_cache_save_hot(const ExpertCache *ec, const char *path) {
    if (!ec || !path) return -1;
    HotPair *arr = (HotPair *)malloc((size_t)ec->total_experts * sizeof(HotPair));
    if (!arr) return -1;
    uint32_t n = 0;
    for (uint32_t i = 0; i < ec->total_experts; i++) {
        if (ec->access_count[i] > 0) {
            arr[n].key = i;
            arr[n].count = ec->access_count[i];
            n++;
        }
    }
    qsort(arr, n, sizeof(HotPair), cmp_hot_desc);
    if (n > ec->total_slots) n = ec->total_slots;

    FILE *f = fopen(path, "wb");
    if (!f) { free(arr); return -1; }
    uint32_t hdr[4] = { 0x544F484Du /* "MHOT" */, 1u, n, ec->total_experts };
    fwrite(hdr, sizeof(uint32_t), 4, f);
    for (uint32_t i = 0; i < n; i++) {
        fwrite(&arr[i].key, sizeof(uint32_t), 1, f);
    }
    fclose(f);
    free(arr);
    return 0;
}

int expert_cache_load_hot(ExpertCache *ec, const char *path) {
    if (!ec || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 ||
        hdr[0] != 0x544F484Du || hdr[1] != 1u || hdr[3] != ec->total_experts) {
        fclose(f);
        return -1;
    }
    uint32_t n = hdr[2];
    if (n > ec->total_slots) n = ec->total_slots;
    uint32_t *keys = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!keys || fread(keys, sizeof(uint32_t), n, f) != n) {
        free(keys);
        fclose(f);
        return -1;
    }
    fclose(f);

    /* Preload hot experts in batches of 8 via O_DIRECT workers */
    ExpertLoc locs[8];
    uint32_t loaded = 0;
    for (uint32_t i = 0; i < n; ) {
        uint32_t layer = keys[i] / ec->n_experts;
        uint32_t eids[8];
        uint32_t cnt = 0;
        while (i < n && cnt < 8 && (keys[i] / ec->n_experts) == layer) {
            eids[cnt++] = keys[i] % ec->n_experts;
            i++;
        }
        if (expert_cache_fetch_batch(ec, layer, eids, cnt, locs) == 0) {
            loaded += cnt;
        }
    }
    /* Reset hit/miss counters after warm-start preload */
    ec->hits = 0; ec->misses = 0; ec->ufs_ms = 0.0; ec->bytes_read = 0;
    free(keys);
    return (int)loaded;
}
