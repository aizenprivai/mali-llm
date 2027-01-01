#ifndef MALI_SERVER_H
#define MALI_SERVER_H

#include "tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *model_id;
    const char *model_name;
    const char *quant;
    const char *backend_mode; /* "gpu" or "cpu" */
    const char *device_name;
    uint32_t    n_layers;
    uint32_t    dim;
    uint32_t    max_seq_len;
    size_t      gpu_mem_bytes;
    bool        has_sdot;
    bool        is_moe;
    bool        supports_cpu;
    bool        implicit_think; /* true if chat template appends <think>\n to prompt (e.g. MiniCPM5) */
} EngineInfo;

typedef struct {
    float    temperature;
    float    top_p;
    uint32_t top_k;
    float    min_p;
    float    presence_penalty;
    float    repeat_penalty;
    uint32_t max_tokens;
    bool     enable_thinking;
    uint64_t seed; /* 0 = time-based random seed */
} GenParams;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t kv_reused_tokens;
    uint32_t gen_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
} GenStats;

typedef void (*PrefillCallback)(uint32_t prompt_tokens, double prefill_ms,
                                double prefill_tok_s, void *user_data);

/* Return false to abort generation early (e.g. client disconnected). */
typedef bool (*TokenCallback)(const char *piece, size_t piece_len,
                              uint32_t token_id, double decode_tok_s,
                              uint32_t gen_tokens, void *user_data);

typedef struct {
    void      *impl;
    EngineInfo info;
    /* Optional dynamic info refresh (queried on every /health & after model switches). */
    void (*get_info)(void *impl, EngineInfo *out_info);
    int  (*generate_chat)(void *impl,
                          const ChatMessage *msgs, size_t num_msgs,
                          const GenParams *params,
                          PrefillCallback on_prefill,
                          TokenCallback on_token,
                          void *user_data,
                          GenStats *out_stats);
    /* Optional: clear KV/recurrent prefix cache when client resets conversation. */
    void (*reset_cache)(void *impl);
    /* Optional: MoE expert cache telemetry for /health. */
    void (*get_moe_stats)(void *impl, double *out_hit_rate, double *out_cache_mb);
    /* Optional: returns heap-allocated JSON describing all local models (caller frees). */
    char *(*list_models_json)(void *impl);
    /* Optional: dynamically unload current model and load requested model_id. */
    int  (*select_model)(void *impl, const char *model_id, uint32_t ctx_len,
                         bool use_cpu, double *out_load_ms,
                         char *err_buf, size_t err_cap);
} ServerEngine;

/* Blocking POSIX TCP HTTP+SSE server on host:port (serves web/ assets + API). */
int server_run(const ServerEngine *engine, const char *host, uint16_t port);

#endif /* MALI_SERVER_H */
