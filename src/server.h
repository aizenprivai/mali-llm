#ifndef MALI_SERVER_H
#define MALI_SERVER_H

#include "tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *model_name;
    const char *device_name;
    uint32_t    n_layers;
    uint32_t    dim;
    uint32_t    max_seq_len;
    size_t      gpu_mem_bytes;
    bool        has_sdot;
    bool        is_moe;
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
} GenParams;

typedef struct {
    uint32_t prompt_tokens;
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
    int  (*generate_chat)(void *impl,
                          const ChatMessage *msgs, size_t num_msgs,
                          const GenParams *params,
                          PrefillCallback on_prefill,
                          TokenCallback on_token,
                          void *user_data,
                          GenStats *out_stats);
    /* Optional: clear KV/recurrent prefix cache when client resets conversation (may be NULL). */
    void (*reset_cache)(void *impl);
    /* Optional: MoE expert cache telemetry for /health (only set when info.is_moe == true). */
    void (*get_moe_stats)(void *impl, double *out_hit_rate, double *out_cache_mb);
} ServerEngine;

/* Blocking POSIX TCP HTTP+SSE server on host:port (e.g. "127.0.0.1", 8080). */
int server_run(const ServerEngine *engine, const char *host, uint16_t port);

#endif /* MALI_SERVER_H */
