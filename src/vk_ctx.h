#ifndef MALI_VK_CTX_H
#define MALI_VK_CTX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *ptr;
    VkDeviceSize size;
    VkDeviceSize alloc_size;
    bool cached;
} VkBuf;

typedef struct {
    VkShaderModule module;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    uint32_t num_bindings;
    uint32_t push_const_size;
} VkPipe;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t queue_family;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkDescriptorPool desc_pool;
    VkQueryPool query_pool;
    uint32_t query_cap;

    char device_name[256];
    uint32_t subgroup_size;
    VkDeviceSize max_storage_buf_range;
    VkDeviceSize min_storage_buf_align;
    VkDeviceSize non_coherent_atom_size;
    uint32_t max_push_const_size;
    float timestamp_period_ns;
    uint32_t timestamp_valid_bits;
    bool has_fp16;
    bool has_8bit_storage;
    bool has_int_dot;

    size_t total_allocated_bytes;
} VkCtx;

/* Lifecycle */
int  vk_ctx_init(VkCtx *ctx, uint32_t max_desc_sets, uint32_t max_storage_descs);
int  vk_ctx_reset_desc_pool(VkCtx *ctx);
void vk_ctx_destroy(VkCtx *ctx);

/* Unified-memory storage buffer allocation (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) */
int  vk_buf_create(VkCtx *ctx, VkBuf *out, VkDeviceSize size);
/* CPU-cached unified buffer (DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED) for fast CPU readback */
int  vk_buf_create_cached(VkCtx *ctx, VkBuf *out, VkDeviceSize size);
void vk_buf_flush(VkCtx *ctx, const VkBuf *buf, VkDeviceSize offset, VkDeviceSize size);
void vk_buf_invalidate(VkCtx *ctx, const VkBuf *buf, VkDeviceSize offset, VkDeviceSize size);
void vk_buf_destroy(VkCtx *ctx, VkBuf *buf);

/* Compute pipelines */
int  vk_pipe_create(VkCtx *ctx, VkPipe *out, const char *spv_path,
                    uint32_t num_bindings, uint32_t push_const_size);
void vk_pipe_destroy(VkCtx *ctx, VkPipe *pipe);

/* Descriptor sets */
VkDescriptorSet vk_dset_alloc(VkCtx *ctx, const VkPipe *pipe);
void vk_dset_bind(VkCtx *ctx, VkDescriptorSet dset, uint32_t count,
                  const VkBuffer *bufs, const VkDeviceSize *offsets,
                  const VkDeviceSize *ranges);

/* Single-command-buffer recording and submission */
int  vk_cmd_begin(VkCtx *ctx);
void vk_cmd_barrier(VkCtx *ctx);
void vk_cmd_dispatch(VkCtx *ctx, const VkPipe *pipe, VkDescriptorSet dset,
                     const void *push_data, uint32_t push_size,
                     uint32_t gx, uint32_t gy, uint32_t gz);
int  vk_cmd_submit_and_wait(VkCtx *ctx);

/* Optional GPU timestamp query support (zero overhead when unused) */
int  vk_ctx_enable_timestamps(VkCtx *ctx, uint32_t max_queries);
void vk_cmd_reset_queries(VkCtx *ctx, uint32_t first, uint32_t count);
void vk_cmd_write_timestamp(VkCtx *ctx, uint32_t query_idx);
int  vk_ctx_read_timestamps_ms(VkCtx *ctx, uint32_t count, double *out_ms);

/* Alignment utility */
static inline VkDeviceSize vk_align_up(VkDeviceSize val, VkDeviceSize align) {
    return (val + align - 1) & ~(align - 1);
}

#endif /* MALI_VK_CTX_H */
