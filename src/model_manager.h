#ifndef MALI_MODEL_MANAGER_H
#define MALI_MODEL_MANAGER_H

#include "model_minicpm5.h"
#include "model_qwen3.h"
#include "model_qwen4.h"
#include "server.h"
#include "tokenizer.h"
#include "vk_ctx.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MALI_MAX_MODELS 32

typedef struct {
    char     id[96];
    char     name[96];
    char     path[512];
    char     tok_path[512];
    char     format[16];      /* "MALI v1", "MALI v2", "MALI v3" */
    char     arch[32];        /* "MiniCPM5-2B", "Qwen3-4B", "Qwen4-35B-A3B" */
    char     quant[32];       /* "Q4_0", "Q4_0+Q8H", "Q8_0" */
    char     backend[64];     /* "Vulkan 1.3 · Mali-G720 SDOT" */
    char     description[192];
    char     perf_hint[96];
    char     unavail_reason[128];

    uint32_t mali_ver;        /* 1, 2, or 3 */
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t max_pos_embed;
    uint64_t size_bytes;
    bool     available;
    bool     supports_cpu;
} ModelEntry;

typedef struct {
    VkCtx      *vk;           /* Shared Vulkan 1.3 context (NULL if started in --cpu-only without GPU) */
    char        shader_dir[512];
    uint32_t    expert_budget_mb;
    char        hot_cache_path[512];
    bool        profile;

    ModelEntry  catalog[MALI_MAX_MODELS];
    size_t      num_models;

    /* Currently loaded model (strictly ONE in memory at a time for mobile RAM safety) */
    int         active_idx;      /* -1 if none */
    uint32_t    active_ver;      /* 0=none, 1=Qwen3, 2=Qwen4, 3=MiniCPM5 */
    uint32_t    active_ctx;
    bool        active_cpu;
    double      last_load_ms;

    Tokenizer     tok;
    bool          tok_loaded;

    Qwen3Model    q3;
    Qwen4Model    q4;
    MiniCPM5Model mc5;

    uint32_t     *kv_tokens;
    size_t        kv_len;
} ModelManager;

/* Initialize manager and dynamically scan workspace / models/ for MALI binaries. */
int  model_mgr_init(ModelManager *mgr, VkCtx *vk, const char *shader_dir,
                    uint32_t expert_budget_mb, const char *hot_cache_path, bool profile);

/* Scan/refresh model catalog (also registers an explicit model_path if provided). */
void model_mgr_scan(ModelManager *mgr, const char *explicit_model_path,
                    const char *explicit_tok_path);

/* Scan an additional directory (e.g. Android app filesDir/models) for MALI binaries. */
void model_mgr_scan_extra_dir(ModelManager *mgr, const char *dir_path);

/* Register a single explicit model file (with optional explicit tokenizer path). */
void model_mgr_register_file(ModelManager *mgr, const char *model_path,
                             const char *explicit_tok_path);

/* Load or switch to model by catalog ID (or exact file path). Frees previous model first! */
int  model_mgr_select(ModelManager *mgr, const char *model_id_or_path,
                      uint32_t ctx_len, bool use_cpu,
                      char *err_buf, size_t err_cap);

/* Unload active model and release all GPU/CPU resources cleanly. */
void model_mgr_unload(ModelManager *mgr);
void model_mgr_destroy(ModelManager *mgr);

/* Populate a ServerEngine vtable backed by this ModelManager. */
void model_mgr_bind_server(ModelManager *mgr, ServerEngine *out_eng);

#endif /* MALI_MODEL_MANAGER_H */
