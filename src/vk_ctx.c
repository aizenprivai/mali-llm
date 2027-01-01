#include "vk_ctx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK_TRY(expr)                                                          \
    do {                                                                      \
        VkResult _r = (expr);                                                 \
        if (_r != VK_SUCCESS) {                                               \
            fprintf(stderr, "[vk] error %d at %s:%d (%s)\n",                  \
                    _r, __FILE__, __LINE__, #expr);                           \
            return -1;                                                        \
        }                                                                     \
    } while (0)

static int find_mem_type(VkPhysicalDevice phys, uint32_t filter,
                         VkMemoryPropertyFlags props, uint32_t *out_idx) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((filter & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            *out_idx = i;
            return 0;
        }
    }
    return -1;
}

static uint8_t *read_spv_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[vk] failed to open shader '%s'\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz % 4) != 0) {
        fprintf(stderr, "[vk] invalid SPIR-V size (%ld) in '%s'\n", sz, path);
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

int vk_ctx_init(VkCtx *ctx, uint32_t max_desc_sets, uint32_t max_storage_descs) {
    memset(ctx, 0, sizeof(*ctx));

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "mali-llm",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "mali-llm",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    VK_TRY(vkCreateInstance(&ici, NULL, &ctx->instance));

    uint32_t gpu_count = 0;
    VK_TRY(vkEnumeratePhysicalDevices(ctx->instance, &gpu_count, NULL));
    if (gpu_count == 0) {
        fprintf(stderr, "[vk] no Vulkan physical devices found\n");
        return -1;
    }
    VkPhysicalDevice *gpus = (VkPhysicalDevice *)malloc(sizeof(*gpus) * gpu_count);
    if (!gpus) return -1;
    VK_TRY(vkEnumeratePhysicalDevices(ctx->instance, &gpu_count, gpus));
    ctx->phys = gpus[0];
    free(gpus);

    /* Query properties + subgroup properties */
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props
    };
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);

    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s",
             props2.properties.deviceName);
    ctx->subgroup_size = sg_props.subgroupSize;
    ctx->max_storage_buf_range = props2.properties.limits.maxStorageBufferRange;
    ctx->min_storage_buf_align = props2.properties.limits.minStorageBufferOffsetAlignment;
    ctx->non_coherent_atom_size = props2.properties.limits.nonCoherentAtomSize;
    if (ctx->non_coherent_atom_size == 0) ctx->non_coherent_atom_size = 64;
    ctx->max_push_const_size = props2.properties.limits.maxPushConstantsSize;
    ctx->timestamp_period_ns = props2.properties.limits.timestampPeriod;

    /* Query supported Vulkan 1.1 / 1.2 / 1.3 features */
    VkPhysicalDeviceVulkan13Features sup13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
    };
    VkPhysicalDeviceVulkan12Features sup12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &sup13
    };
    VkPhysicalDeviceVulkan11Features sup11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &sup12
    };
    VkPhysicalDeviceFeatures2 sup2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &sup11
    };
    vkGetPhysicalDeviceFeatures2(ctx->phys, &sup2);

    if (!sup11.storageBuffer16BitAccess || !sup12.shaderFloat16) {
        fprintf(stderr, "[vk] GPU lacks required FP16/16-bit storage support\n");
        return -1;
    }
    ctx->has_fp16 = true;
    ctx->has_8bit_storage = (sup12.storageBuffer8BitAccess == VK_TRUE);
    ctx->has_int_dot = (sup13.shaderIntegerDotProduct == VK_TRUE);

    /* Find compute queue family */
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)malloc(sizeof(*qfs) * qf_count);
    if (!qfs) return -1;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->queue_family = i;
            ctx->timestamp_valid_bits = qfs[i].timestampValidBits;
            break;
        }
    }
    free(qfs);
    if (ctx->queue_family == UINT32_MAX) {
        fprintf(stderr, "[vk] no compute queue family found\n");
        return -1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .shaderIntegerDotProduct = ctx->has_int_dot ? VK_TRUE : VK_FALSE
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &feat13,
        .shaderFloat16 = VK_TRUE,
        .storageBuffer8BitAccess = ctx->has_8bit_storage ? VK_TRUE : VK_FALSE
    };
    VkPhysicalDeviceVulkan11Features feat11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &feat12,
        .storageBuffer16BitAccess = VK_TRUE
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feat11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci
    };
    VK_TRY(vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev));
    vkGetDeviceQueue(ctx->dev, ctx->queue_family, 0, &ctx->queue);

    /* Command pool + reusable primary command buffer + fence */
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->queue_family
    };
    VK_TRY(vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmd_pool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VK_TRY(vkAllocateCommandBuffers(ctx->dev, &cbai, &ctx->cmd));

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    };
    VK_TRY(vkCreateFence(ctx->dev, &fci, NULL, &ctx->fence));

    /* Descriptor pool for storage buffers */
    if (max_desc_sets == 0) max_desc_sets = 2048;
    if (max_storage_descs == 0) max_storage_descs = 8192;
    VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = max_storage_descs
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max_desc_sets,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size
    };
    VK_TRY(vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->desc_pool));

    return 0;
}

int vk_ctx_reset_desc_pool(VkCtx *ctx) {
    if (!ctx || !ctx->dev || !ctx->desc_pool) return 0;
    vkDeviceWaitIdle(ctx->dev);
    VK_TRY(vkResetDescriptorPool(ctx->dev, ctx->desc_pool, 0));
    return 0;
}

void vk_ctx_destroy(VkCtx *ctx) {
    if (!ctx) return;
    if (ctx->dev) {
        vkDeviceWaitIdle(ctx->dev);
        if (ctx->query_pool) vkDestroyQueryPool(ctx->dev, ctx->query_pool, NULL);
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->dev, ctx->desc_pool, NULL);
        if (ctx->fence) vkDestroyFence(ctx->dev, ctx->fence, NULL);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->dev, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->dev, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    memset(ctx, 0, sizeof(*ctx));
}

static int vk_buf_create_internal(VkCtx *ctx, VkBuf *out, VkDeviceSize size, bool prefer_cached) {
    memset(out, 0, sizeof(*out));
    if (size == 0) size = 64;
    if (size > ctx->max_storage_buf_range) {
        fprintf(stderr, "[vk] buffer size %llu exceeds maxStorageBufferRange %llu\n",
                (unsigned long long)size, (unsigned long long)ctx->max_storage_buf_range);
        return -1;
    }

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VK_TRY(vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &req);

    uint32_t mem_idx = 0;
    bool got_cached = false;
    if (prefer_cached) {
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (find_mem_type(ctx->phys, req.memoryTypeBits, want_cached, &mem_idx) == 0) {
            got_cached = true;
        }
    }
    if (!got_cached) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (find_mem_type(ctx->phys, req.memoryTypeBits, want, &mem_idx) != 0) {
            VkMemoryPropertyFlags fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (find_mem_type(ctx->phys, req.memoryTypeBits, fallback, &mem_idx) != 0) {
                fprintf(stderr, "[vk] no suitable unified/host-visible memory type\n");
                vkDestroyBuffer(ctx->dev, out->buf, NULL);
                out->buf = VK_NULL_HANDLE;
                return -1;
            }
        }
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx
    };
    VkResult r = vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[vk] vkAllocateMemory(%llu bytes) failed: %d\n",
                (unsigned long long)req.size, r);
        vkDestroyBuffer(ctx->dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -1;
    }

    VK_TRY(vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0));
    VK_TRY(vkMapMemory(ctx->dev, out->mem, 0, VK_WHOLE_SIZE, 0, &out->ptr));

    out->size = size;
    out->alloc_size = req.size;
    out->cached = got_cached;
    ctx->total_allocated_bytes += (size_t)req.size;
    return 0;
}

int vk_buf_create(VkCtx *ctx, VkBuf *out, VkDeviceSize size) {
    return vk_buf_create_internal(ctx, out, size, false);
}

int vk_buf_create_cached(VkCtx *ctx, VkBuf *out, VkDeviceSize size) {
    return vk_buf_create_internal(ctx, out, size, true);
}

void vk_buf_flush(VkCtx *ctx, const VkBuf *buf, VkDeviceSize offset, VkDeviceSize size) {
    if (!ctx || !buf || !buf->cached || !buf->mem) return;
    VkDeviceSize atom = ctx->non_coherent_atom_size;
    VkDeviceSize aligned_off = offset & ~(atom - 1);
    VkDeviceSize end = (size == VK_WHOLE_SIZE) ? buf->alloc_size : vk_align_up(offset + size, atom);
    if (end > buf->alloc_size) end = buf->alloc_size;
    VkMappedMemoryRange mr = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = buf->mem,
        .offset = aligned_off,
        .size = end - aligned_off
    };
    vkFlushMappedMemoryRanges(ctx->dev, 1, &mr);
}

void vk_buf_invalidate(VkCtx *ctx, const VkBuf *buf, VkDeviceSize offset, VkDeviceSize size) {
    if (!ctx || !buf || !buf->cached || !buf->mem) return;
    VkDeviceSize atom = ctx->non_coherent_atom_size;
    VkDeviceSize aligned_off = offset & ~(atom - 1);
    VkDeviceSize end = (size == VK_WHOLE_SIZE) ? buf->alloc_size : vk_align_up(offset + size, atom);
    if (end > buf->alloc_size) end = buf->alloc_size;
    VkMappedMemoryRange mr = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = buf->mem,
        .offset = aligned_off,
        .size = end - aligned_off
    };
    vkInvalidateMappedMemoryRanges(ctx->dev, 1, &mr);
}

void vk_buf_destroy(VkCtx *ctx, VkBuf *buf) {
    if (!ctx || !buf || !ctx->dev) return;
    if (buf->mem) {
        if (buf->ptr) vkUnmapMemory(ctx->dev, buf->mem);
        vkFreeMemory(ctx->dev, buf->mem, NULL);
        if (ctx->total_allocated_bytes >= (size_t)buf->alloc_size) {
            ctx->total_allocated_bytes -= (size_t)buf->alloc_size;
        }
    }
    if (buf->buf) vkDestroyBuffer(ctx->dev, buf->buf, NULL);
    memset(buf, 0, sizeof(*buf));
}

int vk_pipe_create(VkCtx *ctx, VkPipe *out, const char *spv_path,
                   uint32_t num_bindings, uint32_t push_const_size) {
    memset(out, 0, sizeof(*out));
    out->num_bindings = num_bindings;
    out->push_const_size = push_const_size;

    size_t spv_len = 0;
    uint8_t *spv = read_spv_file(spv_path, &spv_len);
    if (!spv) return -1;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_len,
        .pCode = (const uint32_t *)spv
    };
    VkResult r = vkCreateShaderModule(ctx->dev, &smci, NULL, &out->module);
    free(spv);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[vk] vkCreateShaderModule('%s') failed: %d\n", spv_path, r);
        return -1;
    }

    VkDescriptorSetLayoutBinding *bindings =
        (VkDescriptorSetLayoutBinding *)calloc(num_bindings, sizeof(*bindings));
    if (!bindings) return -1;
    for (uint32_t i = 0; i < num_bindings; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = num_bindings,
        .pBindings = bindings
    };
    r = vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &out->dsl);
    free(bindings);
    if (r != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_const_size
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &out->dsl,
        .pushConstantRangeCount = push_const_size > 0 ? 1 : 0,
        .pPushConstantRanges = push_const_size > 0 ? &pcr : NULL
    };
    VK_TRY(vkCreatePipelineLayout(ctx->dev, &plci, NULL, &out->layout));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = out->module,
            .pName = "main"
        },
        .layout = out->layout
    };
    VK_TRY(vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &out->pipe));
    return 0;
}

void vk_pipe_destroy(VkCtx *ctx, VkPipe *pipe) {
    if (!ctx || !pipe || !ctx->dev) return;
    if (pipe->pipe) vkDestroyPipeline(ctx->dev, pipe->pipe, NULL);
    if (pipe->layout) vkDestroyPipelineLayout(ctx->dev, pipe->layout, NULL);
    if (pipe->dsl) vkDestroyDescriptorSetLayout(ctx->dev, pipe->dsl, NULL);
    if (pipe->module) vkDestroyShaderModule(ctx->dev, pipe->module, NULL);
    memset(pipe, 0, sizeof(*pipe));
}

VkDescriptorSet vk_dset_alloc(VkCtx *ctx, const VkPipe *pipe) {
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &pipe->dsl
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkResult r = vkAllocateDescriptorSets(ctx->dev, &dsai, &dset);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[vk] vkAllocateDescriptorSets failed: %d\n", r);
        return VK_NULL_HANDLE;
    }
    return dset;
}

void vk_dset_bind(VkCtx *ctx, VkDescriptorSet dset, uint32_t count,
                  const VkBuffer *bufs, const VkDeviceSize *offsets,
                  const VkDeviceSize *ranges) {
    VkDescriptorBufferInfo dbis[16];
    VkWriteDescriptorSet writes[16];
    if (count > 16) {
        fprintf(stderr, "[vk] vk_dset_bind count %u > 16\n", count);
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        dbis[i] = (VkDescriptorBufferInfo){
            .buffer = bufs[i],
            .offset = offsets ? offsets[i] : 0,
            .range  = ranges ? ranges[i] : VK_WHOLE_SIZE
        };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i]
        };
    }
    vkUpdateDescriptorSets(ctx->dev, count, writes, 0, NULL);
}

int vk_cmd_begin(VkCtx *ctx) {
    VK_TRY(vkResetCommandBuffer(ctx->cmd, 0));
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    VK_TRY(vkBeginCommandBuffer(ctx->cmd, &cbbi));
    return 0;
}

void vk_cmd_barrier(VkCtx *ctx) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT
    };
    vkCmdPipelineBarrier(
        ctx->cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1, &mb,
        0, NULL,
        0, NULL
    );
}

void vk_cmd_dispatch(VkCtx *ctx, const VkPipe *pipe, VkDescriptorSet dset,
                     const void *push_data, uint32_t push_size,
                     uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipe->layout, 0, 1, &dset, 0, NULL);
    if (push_data && push_size > 0) {
        vkCmdPushConstants(ctx->cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_size, push_data);
    }
    vkCmdDispatch(ctx->cmd, gx, gy, gz);
}

int vk_cmd_submit_and_wait(VkCtx *ctx) {
    VK_TRY(vkEndCommandBuffer(ctx->cmd));
    VK_TRY(vkResetFences(ctx->dev, 1, &ctx->fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd
    };
    VK_TRY(vkQueueSubmit(ctx->queue, 1, &si, ctx->fence));
    VK_TRY(vkWaitForFences(ctx->dev, 1, &ctx->fence, VK_TRUE, UINT64_MAX));
    return 0;
}

int vk_ctx_enable_timestamps(VkCtx *ctx, uint32_t max_queries) {
    if (!ctx || !ctx->dev) return -1;
    if (ctx->timestamp_valid_bits == 0 || ctx->timestamp_period_ns <= 0.0f) {
        return 1; /* Unsupported; caller falls back to CPU wall-clock */
    }
    if (ctx->query_pool && ctx->query_cap >= max_queries) return 0;
    if (ctx->query_pool) {
        vkDestroyQueryPool(ctx->dev, ctx->query_pool, NULL);
        ctx->query_pool = VK_NULL_HANDLE;
        ctx->query_cap = 0;
    }
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = max_queries
    };
    VK_TRY(vkCreateQueryPool(ctx->dev, &qpci, NULL, &ctx->query_pool));
    ctx->query_cap = max_queries;
    return 0;
}

void vk_cmd_reset_queries(VkCtx *ctx, uint32_t first, uint32_t count) {
    if (!ctx->query_pool) return;
    vkCmdResetQueryPool(ctx->cmd, ctx->query_pool, first, count);
}

void vk_cmd_write_timestamp(VkCtx *ctx, uint32_t query_idx) {
    if (!ctx->query_pool || query_idx >= ctx->query_cap) return;
    vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        ctx->query_pool, query_idx);
}

int vk_ctx_read_timestamps_ms(VkCtx *ctx, uint32_t count, double *out_ms) {
    if (!ctx->query_pool || count == 0 || count > ctx->query_cap) return -1;
    uint64_t *raw = (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    if (!raw) return -1;
    VkResult r = vkGetQueryPoolResults(
        ctx->dev, ctx->query_pool, 0, count,
        (size_t)count * sizeof(uint64_t), raw, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
    );
    if (r != VK_SUCCESS) {
        free(raw);
        return -1;
    }
    uint64_t mask = (ctx->timestamp_valid_bits >= 64)
                        ? UINT64_MAX
                        : ((1ULL << ctx->timestamp_valid_bits) - 1ULL);
    double scale = (double)ctx->timestamp_period_ns * 1e-6;
    uint64_t t0 = raw[0] & mask;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t ti = raw[i] & mask;
        uint64_t delta = (ti - t0) & mask;
        out_ms[i] = (double)delta * scale;
    }
    free(raw);
    return 0;
}
