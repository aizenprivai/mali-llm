#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700
#include "model_manager.h"

#include <ctype.h>
#include <dirent.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double mgr_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static size_t json_esc_buf(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    if (!src) src = "";
    for (const unsigned char *p = (const unsigned char *)src; *p && w + 8 < cap; p++) {
        switch (*p) {
            case '\"': dst[w++] = '\\'; dst[w++] = '\"'; break;
            case '\\': dst[w++] = '\\'; dst[w++] = '\\'; break;
            case '\n': dst[w++] = '\\'; dst[w++] = 'n';  break;
            case '\r': dst[w++] = '\\'; dst[w++] = 'r';  break;
            case '\t': dst[w++] = '\\'; dst[w++] = 't';  break;
            default:
                if (*p < 0x20u) w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", *p);
                else dst[w++] = (char)*p;
                break;
        }
    }
    dst[w] = '\0';
    return w;
}

static void make_slug(const char *in, char *out, size_t cap) {
    size_t w = 0;
    for (const char *p = in; *p && w + 1 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c)) out[w++] = (char)tolower(c);
        else if (c == '-' || c == '_' || c == '.' || c == ' ' || c == '+') {
            if (w > 0 && out[w - 1] != '-') out[w++] = '-';
        }
    }
    while (w > 0 && out[w - 1] == '-') w--;
    out[w] = '\0';
}

static void resolve_tok_for_file(const char *model_path, uint32_t ver,
                                 const char *explicit_tok, char *out, size_t out_sz) {
    if (explicit_tok && explicit_tok[0] && access(explicit_tok, R_OK) == 0) {
        snprintf(out, out_sz, "%s", explicit_tok);
        return;
    }
    const char *pref = (ver == 3u) ? "minicpm5_tok.bin"
                     : (ver == 2u) ? "qwen4_tok.bin"
                                   : "qwen3_tok.bin";
    const char *slash = strrchr(model_path, '/');
    if (slash) {
        size_t dlen = (size_t)(slash - model_path);
        if (dlen + 24 < out_sz) {
            memcpy(out, model_path, dlen);
            snprintf(out + dlen, out_sz - dlen, "/%s", pref);
            if (access(out, R_OK) == 0) return;
        }
    }
    if (access(pref, R_OK) == 0) {
        snprintf(out, out_sz, "%s", pref);
        return;
    }
    char alt[512];
    snprintf(alt, sizeof(alt), "models/%s", pref);
    if (access(alt, R_OK) == 0) {
        snprintf(out, out_sz, "%s", alt);
        return;
    }
    if (ver == 2u && access("qwen3_tok.bin", R_OK) == 0) {
        snprintf(out, out_sz, "qwen3_tok.bin");
        return;
    }
    out[0] = '\0';
}

/* Header definitions matching model_qwen3.c for v1 peek */
typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
} MaliV1HdrPeek;

static bool already_in_catalog(const ModelManager *mgr, const char *path) {
    char r1[PATH_MAX], r2[PATH_MAX];
    const char *p1 = realpath(path, r1) ? r1 : path;
    for (size_t i = 0; i < mgr->num_models; i++) {
        if (!mgr->catalog[i].path[0]) continue;
        const char *p2 = realpath(mgr->catalog[i].path, r2) ? r2 : mgr->catalog[i].path;
        if (strcmp(p1, p2) == 0) return true;
    }
    return false;
}

static void try_register_file(ModelManager *mgr, const char *path, const char *explicit_tok) {
    if (!path || !path[0] || mgr->num_models >= MALI_MAX_MODELS) return;
    if (already_in_catalog(mgr, path)) return;

    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4096) return;

    FILE *f = fopen(path, "rb");
    if (!f) return;
    uint8_t raw[256];
    size_t nr = fread(raw, 1, sizeof(raw), f);
    fclose(f);
    if (nr < 44 || memcmp(raw, "MALI", 4) != 0) return;

    uint32_t ver = 0;
    memcpy(&ver, raw + 4, sizeof(ver));
    if (ver < 1u || ver > 3u) return;

    ModelEntry *e = &mgr->catalog[mgr->num_models];
    memset(e, 0, sizeof(*e));
    e->mali_ver   = ver;
    e->size_bytes = (uint64_t)st.st_size;
    snprintf(e->path, sizeof(e->path), "%s", path);
    snprintf(e->format, sizeof(e->format), "MALI v%u", ver);
    resolve_tok_for_file(path, ver, explicit_tok, e->tok_path, sizeof(e->tok_path));

    const char *vk_desc = (mgr->vk && mgr->vk->has_int_dot)
                              ? "Vulkan 1.3 · Mali-G720 SDOT"
                              : (mgr->vk ? "Vulkan 1.3 · Compute" : "ARM64 CPU");
    snprintf(e->backend, sizeof(e->backend), "%s", vk_desc);

    if (ver == 1u) {
        MaliV1HdrPeek h;
        memcpy(&h, raw, sizeof(h));
        e->n_layers      = h.n_layers;
        e->dim           = h.dim;
        e->ffn_dim       = h.ffn_dim;
        e->n_heads       = h.n_heads;
        e->n_kv_heads    = h.n_kv_heads;
        e->vocab_size    = h.vocab_size;
        e->max_pos_embed = 32768u;
        e->supports_cpu  = false;
        snprintf(e->arch, sizeof(e->arch), "Qwen3-Dense");
        snprintf(e->quant, sizeof(e->quant), "Q4_0");
        snprintf(e->name, sizeof(e->name), "Qwen3-4B Q4_0");
        snprintf(e->id, sizeof(e->id), "qwen3-4b-q4");
        snprintf(e->description, sizeof(e->description),
                 "Dense 4B GQA + QK-Norm model · strong general knowledge & reasoning");
        snprintf(e->perf_hint, sizeof(e->perf_hint), "~15 tok/s decode · ~90 tok/s prefill");
        e->available = (e->tok_path[0] != '\0' && mgr->vk != NULL);
        if (!e->tok_path[0]) snprintf(e->unavail_reason, sizeof(e->unavail_reason), "Tokenizer qwen3_tok.bin missing");
        else if (!mgr->vk) snprintf(e->unavail_reason, sizeof(e->unavail_reason), "Requires Vulkan GPU backend");
    } else if (ver == 2u) {
        if (nr < sizeof(MaliV2Header)) return;
        MaliV2Header h;
        memcpy(&h, raw, sizeof(h));
        e->n_layers      = h.n_layers;
        e->dim           = h.dim;
        e->ffn_dim       = h.moe_inter_dim;
        e->n_heads       = h.qsa_heads;
        e->n_kv_heads    = h.qsa_kv_heads;
        e->vocab_size    = h.vocab_size;
        e->max_pos_embed = 131072u;
        e->supports_cpu  = false;
        snprintf(e->arch, sizeof(e->arch), "Qwen4-MoE");
        snprintf(e->quant, sizeof(e->quant), "Q4_0 MoE");
        snprintf(e->name, sizeof(e->name), "Qwen4-35B-A3B");
        snprintf(e->id, sizeof(e->id), "qwen4-35b-a3b");
        snprintf(e->description, sizeof(e->description),
                 "Hybrid DeltaNet + QSA + 256-expert MoE streamed via UFS 4.1 O_DIRECT");
        snprintf(e->perf_hint, sizeof(e->perf_hint), "UFS 4.1 LRU streaming");
        e->available = (e->tok_path[0] != '\0' && mgr->vk != NULL);
        if (!e->tok_path[0]) snprintf(e->unavail_reason, sizeof(e->unavail_reason), "Tokenizer qwen4_tok.bin missing");
    } else {
        if (nr < sizeof(MaliV3Header)) return;
        MaliV3Header h;
        memcpy(&h, raw, sizeof(h));
        e->n_layers      = h.n_layers;
        e->dim           = h.dim;
        e->ffn_dim       = h.ffn_dim;
        e->n_heads       = h.n_heads;
        e->n_kv_heads    = h.n_kv_heads;
        e->vocab_size    = h.vocab_size;
        e->max_pos_embed = h.max_pos_embed;
        e->supports_cpu  = true;
        snprintf(e->arch, sizeof(e->arch), "MiniCPM5-2B");

        bool q_is_q8  = (h.quant_type == MALI_QUANT_Q8_0);
        bool lh_is_q8 = (h.lm_head_quant == MALI_QUANT_Q8_0);
        if (q_is_q8) {
            snprintf(e->quant, sizeof(e->quant), "Q8_0");
            snprintf(e->name, sizeof(e->name), "MiniCPM5-2B Q8_0");
            snprintf(e->description, sizeof(e->description),
                     "Near-BF16 accuracy (cos 0.9998) · 42L GQA 8:1 · zero-unpack SDOT");
            snprintf(e->perf_hint, sizeof(e->perf_hint), "~16 tok/s decode · ~161 tok/s prefill");
        } else if (lh_is_q8) {
            snprintf(e->quant, sizeof(e->quant), "Q4_0+Q8_head");
            snprintf(e->name, sizeof(e->name), "MiniCPM5-2B Q4_0+Q8_head");
            snprintf(e->description, sizeof(e->description),
                     "Balanced speed & logit precision (Q4 layers + Q8 lm_head, 1.47 GB GPU)");
            snprintf(e->perf_hint, sizeof(e->perf_hint), "~23 tok/s decode · ~150 tok/s prefill");
        } else {
            snprintf(e->quant, sizeof(e->quant), "Q4_0");
            snprintf(e->name, sizeof(e->name), "MiniCPM5-2B Q4_0");
            snprintf(e->description, sizeof(e->description),
                     "Fastest on-device model · 42L GQA 8:1 · 1.35 GB GPU · up to 16K ctx");
            snprintf(e->perf_hint, sizeof(e->perf_hint), "~24 tok/s decode · ~154 tok/s prefill");
        }

        const char *slug_src = h.model_name[0] ? h.model_name : e->name;
        make_slug(slug_src, e->id, sizeof(e->id));

        bool size_ok = (h.total_file_bytes == (uint64_t)st.st_size);
        e->available = (size_ok && e->tok_path[0] != '\0');
        if (!size_ok) snprintf(e->unavail_reason, sizeof(e->unavail_reason), "Truncated/corrupt MALI v3 file");
        else if (!e->tok_path[0]) snprintf(e->unavail_reason, sizeof(e->unavail_reason), "Tokenizer minicpm5_tok.bin missing");
    }

    /* Deduplicate IDs if two files share a slug */
    for (size_t i = 0; i < mgr->num_models; i++) {
        if (strcmp(mgr->catalog[i].id, e->id) == 0) {
            char tmp[96];
            snprintf(tmp, sizeof(tmp), "%.80s-%zu", e->id, mgr->num_models);
            snprintf(e->id, sizeof(e->id), "%s", tmp);
            break;
        }
    }

    mgr->num_models++;
}

static void scan_dir(ModelManager *mgr, const char *dir_path) {
    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        size_t nlen = strlen(name);
        if (nlen < 5 || strcmp(name + nlen - 4, ".bin") != 0) continue;
        if (strstr(name, "_tok.bin") != NULL || strstr(name, "engram") != NULL ||
            strstr(name, "experts") != NULL || strstr(name, "hot_") != NULL) {
            continue;
        }
        char full[512];
        if (strcmp(dir_path, ".") == 0) snprintf(full, sizeof(full), "%s", name);
        else snprintf(full, sizeof(full), "%s/%s", dir_path, name);
        try_register_file(mgr, full, NULL);
    }
    closedir(d);
}

static int cmp_model_entries(const void *a, const void *b) {
    const ModelEntry *ma = (const ModelEntry *)a;
    const ModelEntry *mb = (const ModelEntry *)b;
    if (ma->available != mb->available) return mb->available - ma->available;
    if (ma->mali_ver != mb->mali_ver) return (int)mb->mali_ver - (int)ma->mali_ver;
    return strcmp(ma->id, mb->id);
}

int model_mgr_init(ModelManager *mgr, VkCtx *vk, const char *shader_dir,
                   uint32_t expert_budget_mb, const char *hot_cache_path, bool profile) {
    memset(mgr, 0, sizeof(*mgr));
    mgr->vk = vk;
    mgr->active_idx = -1;
    mgr->expert_budget_mb = expert_budget_mb ? expert_budget_mb : 3200u;
    mgr->profile = profile;
    snprintf(mgr->shader_dir, sizeof(mgr->shader_dir), "%s",
             (shader_dir && shader_dir[0]) ? shader_dir : "shaders");
    if (hot_cache_path && hot_cache_path[0]) {
        snprintf(mgr->hot_cache_path, sizeof(mgr->hot_cache_path), "%s", hot_cache_path);
    }
    return 0;
}

void model_mgr_scan(ModelManager *mgr, const char *explicit_model_path,
                    const char *explicit_tok_path) {
    char saved_active_id[96] = {0};
    if (mgr->active_idx >= 0 && (size_t)mgr->active_idx < mgr->num_models) {
        snprintf(saved_active_id, sizeof(saved_active_id), "%s", mgr->catalog[mgr->active_idx].id);
    }

    mgr->num_models = 0;
    if (explicit_model_path && explicit_model_path[0]) {
        try_register_file(mgr, explicit_model_path, explicit_tok_path);
    }
    scan_dir(mgr, "models");
    scan_dir(mgr, ".");
    scan_dir(mgr, "qwen4_mali");

    /* Add Qwen4 placeholder entry if no MALI v2 checkpoint is on disk yet */
    bool has_q4 = false;
    for (size_t i = 0; i < mgr->num_models; i++) {
        if (mgr->catalog[i].mali_ver == 2u) { has_q4 = true; break; }
    }
    if (!has_q4 && mgr->num_models < MALI_MAX_MODELS) {
        ModelEntry *e = &mgr->catalog[mgr->num_models++];
        memset(e, 0, sizeof(*e));
        snprintf(e->id, sizeof(e->id), "qwen4-35b-a3b");
        snprintf(e->name, sizeof(e->name), "Qwen4-35B-A3B");
        snprintf(e->format, sizeof(e->format), "MALI v2");
        snprintf(e->arch, sizeof(e->arch), "Qwen4-MoE");
        snprintf(e->quant, sizeof(e->quant), "Q4_0 MoE");
        snprintf(e->backend, sizeof(e->backend), "Vulkan 1.3 + UFS 4.1 O_DIRECT");
        snprintf(e->description, sizeof(e->description),
                 "Hybrid DeltaNet + QSA + 256-expert MoE + Layer-2 Engram (engine ready)");
        snprintf(e->perf_hint, sizeof(e->perf_hint), "UFS 4.1 2.35 GB/s verified");
        snprintf(e->unavail_reason, sizeof(e->unavail_reason),
                 "Checkpoint not downloaded yet (pack with packer/pack_qwen4.py)");
        e->mali_ver   = 2u;
        e->n_layers   = 40u;
        e->dim        = 2048u;
        e->vocab_size = 248320u;
        e->available  = false;
    }

    if (mgr->num_models > 1) {
        qsort(mgr->catalog, mgr->num_models, sizeof(ModelEntry), cmp_model_entries);
    }

    mgr->active_idx = -1;
    if (saved_active_id[0]) {
        for (size_t i = 0; i < mgr->num_models; i++) {
            if (strcmp(mgr->catalog[i].id, saved_active_id) == 0) {
                mgr->active_idx = (int)i;
                break;
            }
        }
    }
}

void model_mgr_scan_extra_dir(ModelManager *mgr, const char *dir_path) {
    if (!mgr || !dir_path || !dir_path[0]) return;
    char saved_active_id[96] = {0};
    if (mgr->active_idx >= 0 && (size_t)mgr->active_idx < mgr->num_models) {
        snprintf(saved_active_id, sizeof(saved_active_id), "%s", mgr->catalog[mgr->active_idx].id);
    }
    scan_dir(mgr, dir_path);
    if (mgr->num_models > 1) {
        qsort(mgr->catalog, mgr->num_models, sizeof(ModelEntry), cmp_model_entries);
    }
    if (saved_active_id[0]) {
        mgr->active_idx = -1;
        for (size_t i = 0; i < mgr->num_models; i++) {
            if (strcmp(mgr->catalog[i].id, saved_active_id) == 0) {
                mgr->active_idx = (int)i;
                break;
            }
        }
    }
}

void model_mgr_register_file(ModelManager *mgr, const char *model_path,
                             const char *explicit_tok_path) {
    if (!mgr || !model_path || !model_path[0]) return;
    char saved_active_id[96] = {0};
    if (mgr->active_idx >= 0 && (size_t)mgr->active_idx < mgr->num_models) {
        snprintf(saved_active_id, sizeof(saved_active_id), "%s", mgr->catalog[mgr->active_idx].id);
    }
    try_register_file(mgr, model_path, explicit_tok_path);
    if (mgr->num_models > 1) {
        qsort(mgr->catalog, mgr->num_models, sizeof(ModelEntry), cmp_model_entries);
    }
    if (saved_active_id[0]) {
        mgr->active_idx = -1;
        for (size_t i = 0; i < mgr->num_models; i++) {
            if (strcmp(mgr->catalog[i].id, saved_active_id) == 0) {
                mgr->active_idx = (int)i;
                break;
            }
        }
    }
}

void model_mgr_unload(ModelManager *mgr) {
    if (!mgr) return;
    if (mgr->active_ver == 1u) {
        qwen3_free(&mgr->q3);
    } else if (mgr->active_ver == 2u) {
        if (mgr->hot_cache_path[0] && mgr->q4.has_ecache) {
            expert_cache_save_hot(&mgr->q4.ecache, mgr->hot_cache_path);
        }
        qwen4_free(&mgr->q4);
    } else if (mgr->active_ver == 3u) {
        minicpm5_free(&mgr->mc5);
    }
    if (mgr->tok_loaded) {
        tok_free(&mgr->tok);
        mgr->tok_loaded = false;
    }
    free(mgr->kv_tokens);
    mgr->kv_tokens  = NULL;
    mgr->kv_len     = 0;
    mgr->active_ver = 0;
    mgr->active_idx = -1;
    mgr->active_ctx = 0;
    mgr->active_cpu = false;

    if (mgr->vk) {
        vk_ctx_reset_desc_pool(mgr->vk);
    }
}

void model_mgr_destroy(ModelManager *mgr) {
    model_mgr_unload(mgr);
    memset(mgr, 0, sizeof(*mgr));
}

static int find_model_index(const ModelManager *mgr, const char *id_or_path) {
    if (!id_or_path || !id_or_path[0]) return -1;
    for (size_t i = 0; i < mgr->num_models; i++) {
        if (strcmp(mgr->catalog[i].id, id_or_path) == 0 ||
            strcmp(mgr->catalog[i].path, id_or_path) == 0 ||
            strcmp(mgr->catalog[i].name, id_or_path) == 0) {
            return (int)i;
        }
    }
    return -1;
}

int model_mgr_select(ModelManager *mgr, const char *model_id_or_path,
                     uint32_t ctx_len, bool use_cpu,
                     char *err_buf, size_t err_cap) {
    if (!mgr) return -1;
    if (ctx_len == 0) ctx_len = mgr->active_ctx ? mgr->active_ctx : 4096u;
    if (ctx_len < 512u) ctx_len = 512u;
    if (ctx_len > 32768u) ctx_len = 32768u;

    int idx = find_model_index(mgr, model_id_or_path);
    if (idx < 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Unknown model '%s'", model_id_or_path ? model_id_or_path : "");
        return -1;
    }
    const ModelEntry *e = &mgr->catalog[idx];
    if (e->max_pos_embed > 0 && ctx_len > e->max_pos_embed) {
        ctx_len = e->max_pos_embed;
    }
    if (!e->available) {
        if (err_buf) snprintf(err_buf, err_cap, "Model '%s' is unavailable: %s",
                              e->name, e->unavail_reason[0] ? e->unavail_reason : "missing files");
        return -1;
    }
    if (use_cpu && !e->supports_cpu) {
        use_cpu = false;
    }
    if (!use_cpu && !mgr->vk) {
        if (e->supports_cpu) use_cpu = true;
        else {
            if (err_buf) snprintf(err_buf, err_cap, "Model '%s' requires Vulkan GPU", e->name);
            return -1;
        }
    }

    /* Fast path: already active with identical settings */
    if (mgr->active_idx == idx && mgr->active_ctx == ctx_len && mgr->active_cpu == use_cpu) {
        return 0;
    }

    fprintf(stderr, "[mgr] switching model -> '%s' (%s, ctx=%u, backend=%s)\n",
            e->id, e->path, ctx_len, use_cpu ? "CPU" : "Vulkan GPU");

    /* Strictly free previous model BEFORE allocating next to respect 12 GB mobile RAM */
    model_mgr_unload(mgr);

    double t0 = mgr_now_ms();
    if (tok_load(&mgr->tok, e->tok_path) != 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Failed to load tokenizer '%s'", e->tok_path);
        return -1;
    }
    mgr->tok_loaded = true;

    int rc = -1;
    if (e->mali_ver == 1u) {
        rc = qwen3_load(&mgr->q3, mgr->vk, e->path, mgr->shader_dir, ctx_len);
    } else if (e->mali_ver == 2u) {
        rc = qwen4_load(&mgr->q4, mgr->vk, e->path, mgr->shader_dir, ctx_len,
                        mgr->expert_budget_mb,
                        mgr->hot_cache_path[0] ? mgr->hot_cache_path : NULL);
    } else if (e->mali_ver == 3u) {
        rc = minicpm5_load(&mgr->mc5, use_cpu ? NULL : mgr->vk, e->path,
                           mgr->shader_dir, ctx_len, use_cpu);
    }

    if (rc != 0) {
        model_mgr_unload(mgr);
        if (err_buf) snprintf(err_buf, err_cap, "Failed to load model '%s' (check RAM/Vulkan)", e->name);
        return -1;
    }

    mgr->kv_tokens = (uint32_t *)calloc(ctx_len, sizeof(uint32_t));
    mgr->kv_len     = 0;
    mgr->active_idx = idx;
    mgr->active_ver = e->mali_ver;
    mgr->active_ctx = ctx_len;
    mgr->active_cpu = use_cpu;
    mgr->last_load_ms = mgr_now_ms() - t0;

    fprintf(stderr, "[mgr] loaded '%s' in %.1f ms | ctx=%u | backend=%s | GPU=%.2f GB\n",
            e->name, mgr->last_load_ms, ctx_len, use_cpu ? "CPU" : "GPU",
            mgr->vk ? ((double)mgr->vk->total_allocated_bytes / (1024.0 * 1024.0 * 1024.0)) : 0.0);
    return 0;
}

/* ==================== ServerEngine VTable Implementation ==================== */

static void mgr_fill_info(ModelManager *mgr, EngineInfo *info) {
    memset(info, 0, sizeof(*info));
    if (mgr->active_idx >= 0 && (size_t)mgr->active_idx < mgr->num_models) {
        const ModelEntry *e = &mgr->catalog[mgr->active_idx];
        info->model_id     = e->id;
        info->model_name   = e->name;
        info->quant        = e->quant;
        info->backend_mode = mgr->active_cpu ? "cpu" : "gpu";
        info->supports_cpu = e->supports_cpu;
        info->n_layers     = e->n_layers;
        info->dim          = e->dim;
        info->max_seq_len    = mgr->active_ctx;
        info->is_moe         = (e->mali_ver == 2u);
        info->implicit_think = (e->mali_ver == 3u);
    } else {
        info->model_id     = "";
        info->model_name   = "none";
        info->quant        = "";
        info->backend_mode = "gpu";
    }
    info->device_name   = mgr->active_cpu ? "ARM64 CPU (8 threads)"
                                          : (mgr->vk ? mgr->vk->device_name : "CPU");
    info->gpu_mem_bytes = (mgr->vk && !mgr->active_cpu) ? mgr->vk->total_allocated_bytes : 0u;
    info->has_sdot      = (mgr->vk && !mgr->active_cpu) ? mgr->vk->has_int_dot : false;
}

static void mgr_get_info(void *impl, EngineInfo *out_info) {
    mgr_fill_info((ModelManager *)impl, out_info);
}

static void mgr_reset_cache(void *impl) {
    ModelManager *mgr = (ModelManager *)impl;
    if (!mgr) return;
    mgr->kv_len = 0;
    if (mgr->active_ver == 1u) qwen3_reset_kv(&mgr->q3);
    else if (mgr->active_ver == 2u) qwen4_reset_state(&mgr->q4);
    else if (mgr->active_ver == 3u) minicpm5_reset_kv(&mgr->mc5);
}

static void mgr_get_moe_stats(void *impl, double *out_hit_rate, double *out_cache_mb) {
    ModelManager *mgr = (ModelManager *)impl;
    if (!mgr || mgr->active_ver != 2u || !mgr->q4.has_ecache) {
        if (out_hit_rate) *out_hit_rate = 0.0;
        if (out_cache_mb) *out_cache_mb = 0.0;
        return;
    }
    if (out_hit_rate) *out_hit_rate = expert_cache_hit_rate(&mgr->q4.ecache);
    if (out_cache_mb) *out_cache_mb = mgr->q4.ecache.cache_mb;
}

static int mgr_select_cb(void *impl, const char *model_id, uint32_t ctx_len,
                         bool use_cpu, double *out_load_ms,
                         char *err_buf, size_t err_cap) {
    ModelManager *mgr = (ModelManager *)impl;
    int rc = model_mgr_select(mgr, model_id, ctx_len, use_cpu, err_buf, err_cap);
    if (rc == 0 && out_load_ms) *out_load_ms = mgr->last_load_ms;
    return rc;
}

static char *mgr_list_models_json(void *impl) {
    ModelManager *mgr = (ModelManager *)impl;
    size_t cap = 4096 + mgr->num_models * 1024;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    const char *active_id = (mgr->active_idx >= 0 && (size_t)mgr->active_idx < mgr->num_models)
                                ? mgr->catalog[mgr->active_idx].id : "";
    char dev_esc[256];
    json_esc_buf(mgr->vk ? mgr->vk->device_name : "ARM64 CPU", dev_esc, sizeof(dev_esc));

    size_t w = (size_t)snprintf(
        buf, cap,
        "{\"active_model\":\"%s\",\"active_backend\":\"%s\",\"ctx\":%u,"
        "\"device\":\"%s\",\"sdot\":%s,\"gpu_mb\":%.2f,\"models\":[",
        active_id, mgr->active_cpu ? "cpu" : "gpu", mgr->active_ctx,
        dev_esc, (mgr->vk && mgr->vk->has_int_dot) ? "true" : "false",
        (mgr->vk && !mgr->active_cpu) ? ((double)mgr->vk->total_allocated_bytes / (1024.0 * 1024.0)) : 0.0);

    for (size_t i = 0; i < mgr->num_models; i++) {
        const ModelEntry *e = &mgr->catalog[i];
        char e_name[192], e_desc[384], e_perf[192], e_back[128], e_unav[256], e_path[1024], e_tok[1024];
        json_esc_buf(e->name,           e_name, sizeof(e_name));
        json_esc_buf(e->description,    e_desc, sizeof(e_desc));
        json_esc_buf(e->perf_hint,      e_perf, sizeof(e_perf));
        json_esc_buf(e->backend,        e_back, sizeof(e_back));
        json_esc_buf(e->unavail_reason, e_unav, sizeof(e_unav));
        json_esc_buf(e->path,           e_path, sizeof(e_path));
        json_esc_buf(e->tok_path,       e_tok,  sizeof(e_tok));

        w += (size_t)snprintf(
            buf + w, cap - w,
            "%s{\"id\":\"%s\",\"name\":\"%s\",\"path\":\"%s\",\"tok_path\":\"%s\",\"format\":\"%s\","
            "\"arch\":\"%s\",\"quant\":\"%s\",\"backend\":\"%s\","
            "\"description\":\"%s\",\"perf_hint\":\"%s\",\"unavail_reason\":\"%s\","
            "\"layers\":%u,\"dim\":%u,\"ffn_dim\":%u,\"heads\":%u,\"kv_heads\":%u,"
            "\"vocab_size\":%u,\"max_pos_embed\":%u,"
            "\"size_bytes\":%llu,\"available\":%s,\"supports_cpu\":%s,\"active\":%s}",
            (i > 0) ? "," : "",
            e->id, e_name, e_path, e_tok, e->format,
            e->arch, e->quant, e_back,
            e_desc, e_perf, e_unav,
            e->n_layers, e->dim, e->ffn_dim, e->n_heads, e->n_kv_heads,
            e->vocab_size, e->max_pos_embed,
            (unsigned long long)e->size_bytes,
            e->available ? "true" : "false",
            e->supports_cpu ? "true" : "false",
            ((int)i == mgr->active_idx) ? "true" : "false");
    }
    w += (size_t)snprintf(buf + w, cap - w, "]}");
    return buf;
}

static int mgr_generate_chat(void *impl,
                             const ChatMessage *msgs, size_t num_msgs,
                             const GenParams *params,
                             PrefillCallback on_prefill,
                             TokenCallback on_token,
                             void *user_data,
                             GenStats *out_stats) {
    ModelManager *mgr = (ModelManager *)impl;
    if (!mgr || mgr->active_ver == 0 || !mgr->tok_loaded) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    size_t prompt_len = 0;
    char *formatted = tok_format_chat_ex(&mgr->tok, msgs, num_msgs,
                                         params->enable_thinking, &prompt_len);
    if (!formatted) return -1;

    uint32_t max_seq = mgr->active_ctx;
    uint32_t *ids = (uint32_t *)malloc((size_t)max_seq * sizeof(uint32_t));
    if (!ids) { free(formatted); return -1; }

    int n_tok = tok_encode(&mgr->tok, formatted, prompt_len, ids, max_seq);
    free(formatted);
    if (n_tok <= 0) { free(ids); return -1; }

    size_t n_prompt = (size_t)n_tok;
    if (n_prompt >= max_seq) n_prompt = max_seq - 1u;

    /* Prefix KV reuse (DeltaNet-safe for v2, exact leading match for v1 & v3) */
    size_t prefix = 0;
    if (mgr->active_ver == 2u) {
        if (mgr->q4.snap_len > 0 && mgr->q4.snap_len < n_prompt &&
            memcmp(mgr->q4.snap_tokens, ids, mgr->q4.snap_len * sizeof(uint32_t)) == 0 &&
            qwen4_restore_snapshot(&mgr->q4)) {
            prefix = mgr->q4.snap_len;
            mgr->q4.tok_m1 = ids[prefix - 1];
            mgr->q4.tok_m2 = (prefix >= 2) ? ids[prefix - 2] : 0u;
        } else {
            qwen4_reset_state(&mgr->q4);
        }
    } else {
        if (mgr->kv_tokens && mgr->kv_len > 0) {
            while (prefix < mgr->kv_len && prefix + 1 < n_prompt &&
                   mgr->kv_tokens[prefix] == ids[prefix]) {
                prefix++;
            }
        }
        if (prefix == 0) {
            if (mgr->active_ver == 1u) qwen3_reset_kv(&mgr->q3);
            else if (mgr->active_ver == 3u) minicpm5_reset_kv(&mgr->mc5);
        }
        mgr->kv_len = prefix;
    }

    /* 1. Prompt prefill */
    double t_pre0 = mgr_now_ms();
    const float *logits = NULL;

    if (mgr->active_ver == 1u) {
        size_t p_off = prefix;
        while (p_off < n_prompt) {
            uint32_t chunk = (uint32_t)(n_prompt - p_off);
            if (chunk > QWEN3_MAX_PREFILL_BATCH) chunk = QWEN3_MAX_PREFILL_BATCH;
            bool is_last = (p_off + chunk == n_prompt);
            logits = qwen3_forward_batch(&mgr->q3, ids + p_off, chunk, (uint32_t)p_off, is_last, NULL);
            if (is_last && !logits) { mgr->kv_len = 0; free(ids); return -1; }
            p_off += chunk;
        }
    } else if (mgr->active_ver == 2u) {
        for (size_t i = prefix; i < n_prompt; i++) {
            bool is_last = (i + 1 == n_prompt);
            logits = qwen4_forward(&mgr->q4, ids[i], (uint32_t)i, is_last, NULL);
            if (is_last && !logits) { qwen4_reset_state(&mgr->q4); free(ids); return -1; }
        }
    } else {
        size_t p_off = prefix;
        while (p_off < n_prompt) {
            uint32_t chunk = (uint32_t)(n_prompt - p_off);
            if (chunk > MINICPM5_MAX_PREFILL_BATCH) chunk = MINICPM5_MAX_PREFILL_BATCH;
            bool is_last = (p_off + chunk == n_prompt);
            logits = minicpm5_forward_batch(&mgr->mc5, ids + p_off, chunk, (uint32_t)p_off, is_last, NULL);
            if (is_last && !logits) { mgr->kv_len = 0; free(ids); return -1; }
            p_off += chunk;
        }
    }

    if (mgr->kv_tokens) {
        memcpy(mgr->kv_tokens, ids, n_prompt * sizeof(uint32_t));
        mgr->kv_len = n_prompt;
    }
    free(ids);

    double prefill_ms = mgr_now_ms() - t_pre0;
    double prefill_tok_s = (prefill_ms > 0.0) ? ((double)n_prompt / (prefill_ms / 1e3)) : 0.0;
    if (prefix > 0) {
        fprintf(stderr, "[kv-cache] reused %zu/%zu prefix tokens (prefilled %zu new in %.1f ms -> %.1f eff tok/s)\n",
                prefix, n_prompt, n_prompt - prefix, prefill_ms, prefill_tok_s);
    }

    out_stats->prompt_tokens    = (uint32_t)n_prompt;
    out_stats->kv_reused_tokens = (uint32_t)prefix;
    out_stats->prefill_ms       = prefill_ms;
    out_stats->prefill_tok_s    = prefill_tok_s;
    if (on_prefill) on_prefill((uint32_t)n_prompt, prefill_ms, prefill_tok_s, user_data);

    /* 2. Autoregressive decode */
    uint32_t vocab_size = (mgr->active_ver == 1u) ? mgr->q3.cfg.vocab_size
                        : (mgr->active_ver == 2u) ? mgr->q4.cfg.hdr.vocab_size
                                                  : mgr->mc5.cfg.hdr.vocab_size;
    Sampler sampler;
    uint64_t seed = (params->seed != 0u)
                        ? params->seed
                        : ((uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)logits));
    sampler_init(&sampler, params->temperature, params->top_p,
                 params->top_k, params->repeat_penalty, seed);
    sampler_set_penalties(&sampler, params->min_p, params->presence_penalty);

    uint32_t recent[64];
    size_t   n_recent = 0;
    uint32_t pos = (uint32_t)n_prompt;
    uint32_t gen = 0;
    double t_dec0 = mgr_now_ms();

    while (gen < params->max_tokens && pos < max_seq) {
        uint32_t next_id = sampler_sample(&sampler, logits, vocab_size, recent, n_recent);
        if (tok_is_stop(&mgr->tok, next_id)) break;

        if (n_recent < 64) recent[n_recent++] = next_id;
        else { memmove(recent, recent + 1, 63 * sizeof(uint32_t)); recent[63] = next_id; }

        gen++;
        double dec_ms = mgr_now_ms() - t_dec0;
        double dec_tok_s = (dec_ms > 0.0) ? ((double)gen / (dec_ms / 1e3)) : 0.0;

        size_t plen = 0;
        const char *piece = tok_decode_piece(&mgr->tok, next_id, &plen);
        if (on_token) {
            if (!on_token(piece, plen, next_id, dec_tok_s, gen, user_data)) break;
        }

        if (gen >= params->max_tokens || pos + 1 >= max_seq) break;
        if (mgr->active_ver == 1u) logits = qwen3_forward(&mgr->q3, next_id, pos, true);
        else if (mgr->active_ver == 2u) logits = qwen4_forward(&mgr->q4, next_id, pos, true, NULL);
        else logits = minicpm5_forward(&mgr->mc5, next_id, pos, true, NULL);
        if (!logits) break;

        if (mgr->kv_tokens && pos < max_seq) {
            mgr->kv_tokens[pos] = next_id;
            mgr->kv_len = (size_t)(pos + 1);
        }
        pos++;
    }

    if (mgr->active_ver == 2u && mgr->kv_tokens && mgr->kv_len > 0) {
        qwen4_snapshot_state(&mgr->q4, mgr->kv_tokens, mgr->kv_len);
    }

    sampler_free(&sampler);

    double total_dec_ms = mgr_now_ms() - t_dec0;
    out_stats->gen_tokens   = gen;
    out_stats->decode_ms    = total_dec_ms;
    out_stats->decode_tok_s = (total_dec_ms > 0.0 && gen > 0)
                                  ? ((double)gen / (total_dec_ms / 1e3))
                                  : 0.0;
    return 0;
}

void model_mgr_bind_server(ModelManager *mgr, ServerEngine *out_eng) {
    memset(out_eng, 0, sizeof(*out_eng));
    out_eng->impl             = mgr;
    mgr_fill_info(mgr, &out_eng->info);
    out_eng->get_info         = mgr_get_info;
    out_eng->generate_chat    = mgr_generate_chat;
    out_eng->reset_cache      = mgr_reset_cache;
    out_eng->get_moe_stats    = mgr_get_moe_stats;
    out_eng->list_models_json = mgr_list_models_json;
    out_eng->select_model     = mgr_select_cb;
}
