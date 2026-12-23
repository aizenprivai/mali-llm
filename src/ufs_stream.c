#define _GNU_SOURCE
#include "ufs_stream.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double ufs_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int ufs_stream_open(UfsStream *s, const char *path, bool prefer_o_direct) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;

    int fd = -1;
    bool used_direct = false;

#ifdef O_DIRECT
    if (prefer_o_direct) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            used_direct = true;
        }
    }
#else
    (void)prefer_o_direct;
#endif

    if (fd < 0) {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[ufs] failed to open '%s': %s\n", path, strerror(errno));
            return -1;
        }
        used_direct = false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "[ufs] fstat('%s') failed: %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }

    s->fd = fd;
    s->file_size = (uint64_t)st.st_size;
    s->o_direct = used_direct;
    return 0;
}

void ufs_stream_close(UfsStream *s) {
    if (!s) return;
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
}

void *ufs_alloc_aligned(size_t size) {
    size_t aligned = (size + UFS_BLOCK_ALIGN - 1u) & ~(size_t)(UFS_BLOCK_ALIGN - 1u);
    if (aligned == 0) aligned = UFS_BLOCK_ALIGN;
    void *ptr = NULL;
    if (posix_memalign(&ptr, UFS_BLOCK_ALIGN, aligned) != 0) {
        return NULL;
    }
    return ptr;
}

void ufs_free_aligned(void *ptr) {
    free(ptr);
}

static int pread_full(int fd, uint8_t *dst, size_t size, uint64_t offset) {
    size_t done = 0;
    while (done < size) {
        ssize_t n = pread(fd, dst + done, size - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            return -1; /* unexpected EOF */
        }
        done += (size_t)n;
    }
    return 0;
}

int ufs_pread(UfsStream *s, void *dst, size_t size, uint64_t offset) {
    if (!s || s->fd < 0 || !dst) return -1;
    if (size == 0) return 0;
    if (offset + size > s->file_size) {
        fprintf(stderr, "[ufs] out-of-bounds read: off=%llu len=%zu file=%llu\n",
                (unsigned long long)offset, size, (unsigned long long)s->file_size);
        return -1;
    }

    double t0 = ufs_now_ms();
    int rc = 0;

    bool aligned_all =
        (((uintptr_t)dst & (UFS_BLOCK_ALIGN - 1u)) == 0) &&
        ((offset & (UFS_BLOCK_ALIGN - 1u)) == 0) &&
        ((size & (UFS_BLOCK_ALIGN - 1u)) == 0);

    if (!s->o_direct || aligned_all) {
        rc = pread_full(s->fd, (uint8_t *)dst, size, offset);
    } else {
        /* Aligned bounce buffer path for O_DIRECT when caller passes unaligned range */
        uint64_t start_blk = offset & ~(uint64_t)(UFS_BLOCK_ALIGN - 1u);
        uint64_t end_blk   = (offset + size + UFS_BLOCK_ALIGN - 1u) & ~(uint64_t)(UFS_BLOCK_ALIGN - 1u);
        if (end_blk > s->file_size) end_blk = s->file_size;
        size_t chunk_sz = 1024u * 1024u; /* 1 MB aligned bounce chunk */
        uint8_t *bounce = (uint8_t *)ufs_alloc_aligned(chunk_sz);
        if (!bounce) return -1;

        uint8_t *out_p = (uint8_t *)dst;
        size_t remaining = size;
        uint64_t cur_off = offset;
        uint64_t blk = start_blk;

        while (remaining > 0 && blk < end_blk) {
            size_t to_read = (size_t)(end_blk - blk);
            if (to_read > chunk_sz) to_read = chunk_sz;
            /* Round up to block boundary unless hitting EOF */
            size_t aligned_read = (to_read + UFS_BLOCK_ALIGN - 1u) & ~(size_t)(UFS_BLOCK_ALIGN - 1u);
            if (blk + aligned_read > s->file_size) aligned_read = (size_t)(s->file_size - blk);

            ssize_t n = pread(s->fd, bounce, aligned_read, (off_t)blk);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                rc = -1;
                break;
            }
            size_t skip = (size_t)(cur_off - blk);
            if ((size_t)n <= skip) {
                rc = -1;
                break;
            }
            size_t avail = (size_t)n - skip;
            size_t take = avail < remaining ? avail : remaining;
            memcpy(out_p, bounce + skip, take);
            out_p += take;
            cur_off += take;
            remaining -= take;
            blk += (uint64_t)n;
        }
        ufs_free_aligned(bounce);
    }

    double dt = ufs_now_ms() - t0;
    if (rc == 0) {
        s->bytes_read += size;
        s->read_ops++;
        s->elapsed_ms += dt;
    }
    return rc;
}

int ufs_prefetch_hint(UfsStream *s, uint64_t offset, size_t size) {
    if (!s || s->fd < 0) return -1;
    if (s->o_direct) {
        /* Phase 2: enqueue async O_DIRECT pread / io_uring SQE for Engram/MoE slices */
        return 0;
    }
#ifdef POSIX_FADV_WILLNEED
    return posix_fadvise(s->fd, (off_t)offset, (off_t)size, POSIX_FADV_WILLNEED) == 0 ? 0 : -1;
#else
    (void)offset;
    (void)size;
    return 0;
#endif
}

double ufs_throughput_gbps(const UfsStream *s) {
    if (!s || s->elapsed_ms <= 0.0) return 0.0;
    return ((double)s->bytes_read / 1e9) / (s->elapsed_ms / 1e3);
}
