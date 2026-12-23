#ifndef MALI_UFS_STREAM_H
#define MALI_UFS_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define UFS_BLOCK_ALIGN 4096u

typedef struct {
    int      fd;
    uint64_t file_size;
    bool     o_direct;
    uint64_t bytes_read;
    uint64_t read_ops;
    double   elapsed_ms;
} UfsStream;

/* Open file for aligned pread() streaming; tries O_DIRECT with graceful fallback. */
int  ufs_stream_open(UfsStream *s, const char *path, bool prefer_o_direct);
void ufs_stream_close(UfsStream *s);

/* 4 KB-aligned host buffer allocation required for O_DIRECT DMA reads. */
void *ufs_alloc_aligned(size_t size);
void  ufs_free_aligned(void *ptr);

/* Synchronous pread() handling partial reads.
 * When s->o_direct is true, dst, size, and offset should be 4 KB aligned
 * (unaligned tail reads automatically use an internal bounce page). */
int ufs_pread(UfsStream *s, void *dst, size_t size, uint64_t offset);

/* Phase 2 hook: prefetch advisory / future async Engram & MoE expert streaming. */
int ufs_prefetch_hint(UfsStream *s, uint64_t offset, size_t size);

/* Effective read throughput in GB/s across all ufs_pread calls on this stream. */
double ufs_throughput_gbps(const UfsStream *s);

#endif /* MALI_UFS_STREAM_H */
