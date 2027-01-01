#define _POSIX_C_SOURCE 200809L
#include "model_manager.h"
#include "model_minicpm5.h"
#include "model_qwen3.h"
#include "model_qwen4.h"
#include "sampler.h"
#include "server.h"
#include "tokenizer.h"
#include "vk_ctx.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ==================== Qwen3 ("MALI" v1) Runtime ==================== */

typedef struct {
    Qwen3Model *model;
    Tokenizer  *tok;
    bool        profile;
    ProfStats   prefill_prof;
    ProfStats   decode_prof;
    uint32_t   *kv_tokens;   /* cached token IDs currently in KV cache for prefix reuse */
    size_t      kv_len;
} Qwen3Runtime;

static int q3_generate_tokens(Qwen3Runtime *rt,
                              const uint32_t *prompt_ids, size_t n_prompt,
                              const GenParams *params,
                              PrefillCallback on_prefill,
                              TokenCallback on_token,
                              void *user_data,
                              GenStats *out_stats) {
    Qwen3Model *m = rt->model;
    Tokenizer  *t = rt->tok;
    memset(out_stats, 0, sizeof(*out_stats));
    memset(&rt->prefill_prof, 0, sizeof(rt->prefill_prof));
    memset(&rt->decode_prof, 0, sizeof(rt->decode_prof));

    if (n_prompt == 0) return -1;
    if (n_prompt >= m->cfg.max_seq_len) {
        n_prompt = m->cfg.max_seq_len - 1;
    }

    size_t prefix = 0;
    if (rt->kv_tokens && rt->kv_len > 0) {
        while (prefix < rt->kv_len && prefix + 1 < n_prompt &&
               rt->kv_tokens[prefix] == prompt_ids[prefix]) {
            prefix++;
        }
    }
    if (prefix == 0) {
        qwen3_reset_kv(m);
    }
    rt->kv_len = prefix;

    double t_pre0 = now_ms();
    const float *logits = NULL;
    size_t p_off = prefix;
    while (p_off < n_prompt) {
        uint32_t chunk = (uint32_t)(n_prompt - p_off);
        if (chunk > QWEN3_MAX_PREFILL_BATCH) chunk = QWEN3_MAX_PREFILL_BATCH;
        bool is_last_chunk = (p_off + chunk == n_prompt);
        logits = qwen3_forward_batch(m, prompt_ids + p_off, chunk, (uint32_t)p_off,
                                     is_last_chunk, rt->profile ? &rt->prefill_prof : NULL);
        if (is_last_chunk && !logits) {
            rt->kv_len = 0;
            return -1;
        }
        p_off += chunk;
    }
    if (rt->kv_tokens) {
        memcpy(rt->kv_tokens, prompt_ids, n_prompt * sizeof(uint32_t));
        rt->kv_len = n_prompt;
    }
    double prefill_ms = now_ms() - t_pre0;
    size_t new_prompt_tokens = n_prompt - prefix;
    double prefill_tok_s = (prefill_ms > 0.0) ? ((double)n_prompt / (prefill_ms / 1e3)) : 0.0;
    if (prefix > 0) {
        fprintf(stderr, "[kv-cache] reused %zu/%zu prefix tokens (prefilled %zu new in %.1f ms -> %.1f eff tok/s)\n",
                prefix, n_prompt, new_prompt_tokens, prefill_ms, prefill_tok_s);
    }

    out_stats->prompt_tokens = (uint32_t)n_prompt;
    out_stats->prefill_ms    = prefill_ms;
    out_stats->prefill_tok_s = prefill_tok_s;
    if (on_prefill) on_prefill((uint32_t)n_prompt, prefill_ms, prefill_tok_s, user_data);

    Sampler sampler;
    uint64_t seed = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)logits);
    sampler_init(&sampler, params->temperature, params->top_p,
                 params->top_k, params->repeat_penalty, seed);
    sampler_set_penalties(&sampler, params->min_p, params->presence_penalty);

    uint32_t recent[64];
    size_t   n_recent = 0;

    uint32_t pos = (uint32_t)n_prompt;
    uint32_t gen = 0;
    double t_dec0 = now_ms();

    const uint32_t prof_warmup = (params->max_tokens >= 20) ? 4u : 0u;
    const uint32_t prof_end    = prof_warmup + 16u;

    while (gen < params->max_tokens && pos < m->cfg.max_seq_len) {
        bool measure_this = rt->profile && (gen >= prof_warmup && gen < prof_end);
        double t_s0 = measure_this ? now_ms() : 0.0;
        uint32_t next_id = qwen3_sample(m, &sampler, logits, recent, n_recent);
        if (measure_this) {
            rt->decode_prof.ms[PROF_SAMPLE] += (now_ms() - t_s0);
        }
        if (tok_is_stop(t, next_id)) break;

        if (n_recent < 64) {
            recent[n_recent++] = next_id;
        } else {
            memmove(recent, recent + 1, 63 * sizeof(uint32_t));
            recent[63] = next_id;
        }

        gen++;
        double dec_ms = now_ms() - t_dec0;
        double dec_tok_s = (dec_ms > 0.0) ? ((double)gen / (dec_ms / 1e3)) : 0.0;

        size_t plen = 0;
        const char *piece = tok_decode_piece(t, next_id, &plen);
        if (on_token) {
            if (!on_token(piece, plen, next_id, dec_tok_s, gen, user_data)) {
                break;
            }
        }

        if (gen >= params->max_tokens || pos + 1 >= m->cfg.max_seq_len) break;
        logits = measure_this
                     ? qwen3_forward_prof(m, next_id, pos, true, &rt->decode_prof)
                     : qwen3_forward(m, next_id, pos, true);
        if (!logits) break;
        if (rt->kv_tokens && pos < m->cfg.max_seq_len) {
            rt->kv_tokens[pos] = next_id;
            rt->kv_len = (size_t)(pos + 1);
        }
        pos++;
    }

    sampler_free(&sampler);

    double total_dec_ms = now_ms() - t_dec0;
    out_stats->gen_tokens   = gen;
    out_stats->decode_ms    = total_dec_ms;
    out_stats->decode_tok_s = (total_dec_ms > 0.0 && gen > 0)
                                  ? ((double)gen / (total_dec_ms / 1e3))
                                  : 0.0;
    return 0;
}

static void q3_reset_cache(void *impl) {
    Qwen3Runtime *rt = (Qwen3Runtime *)impl;
    if (!rt) return;
    rt->kv_len = 0;
    qwen3_reset_kv(rt->model);
}

static int q3_generate_chat(void *impl,
                            const ChatMessage *msgs, size_t num_msgs,
                            const GenParams *params,
                            PrefillCallback on_prefill,
                            TokenCallback on_token,
                            void *user_data,
                            GenStats *out_stats) {
    Qwen3Runtime *rt = (Qwen3Runtime *)impl;
    size_t prompt_len = 0;
    char *formatted = tok_format_chat(msgs, num_msgs, params->enable_thinking, &prompt_len);
    if (!formatted) return -1;

    uint32_t max_ids = rt->model->cfg.max_seq_len;
    uint32_t *ids = (uint32_t *)malloc((size_t)max_ids * sizeof(uint32_t));
    if (!ids) { free(formatted); return -1; }

    int n_tok = tok_encode(rt->tok, formatted, prompt_len, ids, max_ids);
    free(formatted);
    if (n_tok <= 0) { free(ids); return -1; }

    int rc = q3_generate_tokens(rt, ids, (size_t)n_tok, params,
                                on_prefill, on_token, user_data, out_stats);
    free(ids);
    return rc;
}

/* ==================== Qwen4 ("MALI" v2) Runtime ==================== */

typedef struct {
    Qwen4Model    *model;
    Tokenizer     *tok;
    bool           profile;
    Qwen4ProfStats prefill_prof;
    Qwen4ProfStats decode_prof;
    uint32_t      *fwd_tokens;
} Qwen4Runtime;

static int q4_generate_tokens(Qwen4Runtime *rt,
                              const uint32_t *prompt_ids, size_t n_prompt,
                              const GenParams *params,
                              PrefillCallback on_prefill,
                              TokenCallback on_token,
                              void *user_data,
                              GenStats *out_stats) {
    Qwen4Model *m = rt->model;
    Tokenizer  *t = rt->tok;
    memset(out_stats, 0, sizeof(*out_stats));
    memset(&rt->prefill_prof, 0, sizeof(rt->prefill_prof));
    memset(&rt->decode_prof, 0, sizeof(rt->decode_prof));

    if (n_prompt == 0) return -1;
    if (n_prompt >= m->cfg.max_seq_len) {
        n_prompt = m->cfg.max_seq_len - 1;
    }

    size_t prefix = 0;
    if (m->snap_len > 0 && m->snap_len < n_prompt &&
        memcmp(m->snap_tokens, prompt_ids, m->snap_len * sizeof(uint32_t)) == 0 &&
        qwen4_restore_snapshot(m)) {
        prefix = m->snap_len;
        m->tok_m1 = prompt_ids[prefix - 1];
        m->tok_m2 = (prefix >= 2) ? prompt_ids[prefix - 2] : 0u;
    } else {
        qwen4_reset_state(m);
        prefix = 0;
    }

    double t_pre0 = now_ms();
    const float *logits = NULL;
    for (size_t i = prefix; i < n_prompt; i++) {
        bool is_last = (i + 1 == n_prompt);
        logits = qwen4_forward(m, prompt_ids[i], (uint32_t)i, is_last,
                               rt->profile ? &rt->prefill_prof : NULL);
        if (is_last && !logits) {
            qwen4_reset_state(m);
            return -1;
        }
    }
    size_t fwd_len = n_prompt;
    if (rt->fwd_tokens) {
        memcpy(rt->fwd_tokens, prompt_ids, n_prompt * sizeof(uint32_t));
    }

    double prefill_ms = now_ms() - t_pre0;
    double prefill_tok_s = (prefill_ms > 0.0) ? ((double)n_prompt / (prefill_ms / 1e3)) : 0.0;
    if (prefix > 0) {
        fprintf(stderr, "[dn-snapshot] reused %zu/%zu exact prefix tokens (prefilled %zu new in %.1f ms -> %.1f eff tok/s)\n",
                prefix, n_prompt, n_prompt - prefix, prefill_ms, prefill_tok_s);
    }

    out_stats->prompt_tokens = (uint32_t)n_prompt;
    out_stats->prefill_ms    = prefill_ms;
    out_stats->prefill_tok_s = prefill_tok_s;
    if (on_prefill) on_prefill((uint32_t)n_prompt, prefill_ms, prefill_tok_s, user_data);

    Sampler sampler;
    uint64_t seed = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)logits);
    sampler_init(&sampler, params->temperature, params->top_p,
                 params->top_k, params->repeat_penalty, seed);
    sampler_set_penalties(&sampler, params->min_p, params->presence_penalty);

    uint32_t recent[64];
    size_t   n_recent = 0;

    uint32_t pos = (uint32_t)n_prompt;
    uint32_t gen = 0;
    double t_dec0 = now_ms();

    while (gen < params->max_tokens && pos < m->cfg.max_seq_len) {
        double t_s0 = rt->profile ? now_ms() : 0.0;
        uint32_t next_id = sampler_sample(&sampler, logits, m->cfg.hdr.vocab_size,
                                          recent, n_recent);
        if (rt->profile) rt->decode_prof.sample_ms += (now_ms() - t_s0);
        if (tok_is_stop(t, next_id)) break;

        if (n_recent < 64) {
            recent[n_recent++] = next_id;
        } else {
            memmove(recent, recent + 1, 63 * sizeof(uint32_t));
            recent[63] = next_id;
        }

        gen++;
        double dec_ms = now_ms() - t_dec0;
        double dec_tok_s = (dec_ms > 0.0) ? ((double)gen / (dec_ms / 1e3)) : 0.0;

        size_t plen = 0;
        const char *piece = tok_decode_piece(t, next_id, &plen);
        if (on_token) {
            if (!on_token(piece, plen, next_id, dec_tok_s, gen, user_data)) {
                break;
            }
        }

        if (gen >= params->max_tokens || pos + 1 >= m->cfg.max_seq_len) break;
        logits = qwen4_forward(m, next_id, pos, true, rt->profile ? &rt->decode_prof : NULL);
        if (!logits) break;
        if (rt->fwd_tokens && pos < m->cfg.max_seq_len) {
            rt->fwd_tokens[pos] = next_id;
            fwd_len = (size_t)(pos + 1);
        }
        pos++;
    }

    if (rt->fwd_tokens && fwd_len > 0) {
        qwen4_snapshot_state(m, rt->fwd_tokens, fwd_len);
    }

    sampler_free(&sampler);

    double total_dec_ms = now_ms() - t_dec0;
    out_stats->gen_tokens   = gen;
    out_stats->decode_ms    = total_dec_ms;
    out_stats->decode_tok_s = (total_dec_ms > 0.0 && gen > 0)
                                  ? ((double)gen / (total_dec_ms / 1e3))
                                  : 0.0;
    return 0;
}

static void q4_reset_cache(void *impl) {
    Qwen4Runtime *rt = (Qwen4Runtime *)impl;
    if (!rt) return;
    qwen4_reset_state(rt->model);
}

static int q4_generate_chat(void *impl,
                            const ChatMessage *msgs, size_t num_msgs,
                            const GenParams *params,
                            PrefillCallback on_prefill,
                            TokenCallback on_token,
                            void *user_data,
                            GenStats *out_stats) {
    Qwen4Runtime *rt = (Qwen4Runtime *)impl;
    size_t prompt_len = 0;
    char *formatted = tok_format_chat(msgs, num_msgs, params->enable_thinking, &prompt_len);
    if (!formatted) return -1;

    uint32_t max_ids = rt->model->cfg.max_seq_len;
    uint32_t *ids = (uint32_t *)malloc((size_t)max_ids * sizeof(uint32_t));
    if (!ids) { free(formatted); return -1; }

    int n_tok = tok_encode(rt->tok, formatted, prompt_len, ids, max_ids);
    free(formatted);
    if (n_tok <= 0) { free(ids); return -1; }

    int rc = q4_generate_tokens(rt, ids, (size_t)n_tok, params,
                                on_prefill, on_token, user_data, out_stats);
    free(ids);
    return rc;
}

/* ==================== MiniCPM5-2B ("MALI" v3) Runtime ==================== */

typedef struct {
    MiniCPM5Model *model;
    Tokenizer     *tok;
    bool           profile;
    ProfStats      prefill_prof;
    ProfStats      decode_prof;
    uint32_t      *kv_tokens;
    size_t         kv_len;
} MiniCPM5Runtime;

static int mc5_generate_tokens(MiniCPM5Runtime *rt,
                               const uint32_t *prompt_ids, size_t n_prompt,
                               const GenParams *params,
                               PrefillCallback on_prefill,
                               TokenCallback on_token,
                               void *user_data,
                               GenStats *out_stats) {
    MiniCPM5Model *m = rt->model;
    Tokenizer     *t = rt->tok;
    memset(out_stats, 0, sizeof(*out_stats));
    memset(&rt->prefill_prof, 0, sizeof(rt->prefill_prof));
    memset(&rt->decode_prof, 0, sizeof(rt->decode_prof));

    if (n_prompt == 0) return -1;
    if (n_prompt >= m->cfg.max_seq_len) {
        n_prompt = m->cfg.max_seq_len - 1;
    }

    size_t prefix = 0;
    if (rt->kv_tokens && rt->kv_len > 0) {
        while (prefix < rt->kv_len && prefix + 1 < n_prompt &&
               rt->kv_tokens[prefix] == prompt_ids[prefix]) {
            prefix++;
        }
    }
    if (prefix == 0) {
        minicpm5_reset_kv(m);
    }
    rt->kv_len = prefix;

    double t_pre0 = now_ms();
    const float *logits = NULL;
    size_t p_off = prefix;
    while (p_off < n_prompt) {
        uint32_t chunk = (uint32_t)(n_prompt - p_off);
        if (chunk > MINICPM5_MAX_PREFILL_BATCH) chunk = MINICPM5_MAX_PREFILL_BATCH;
        bool is_last_chunk = (p_off + chunk == n_prompt);
        logits = minicpm5_forward_batch(m, prompt_ids + p_off, chunk, (uint32_t)p_off,
                                        is_last_chunk, rt->profile ? &rt->prefill_prof : NULL);
        if (is_last_chunk && !logits) {
            rt->kv_len = 0;
            return -1;
        }
        p_off += chunk;
    }
    if (rt->kv_tokens) {
        memcpy(rt->kv_tokens, prompt_ids, n_prompt * sizeof(uint32_t));
        rt->kv_len = n_prompt;
    }
    double prefill_ms = now_ms() - t_pre0;
    size_t new_prompt_tokens = n_prompt - prefix;
    double prefill_tok_s = (prefill_ms > 0.0) ? ((double)n_prompt / (prefill_ms / 1e3)) : 0.0;
    if (prefix > 0) {
        fprintf(stderr, "[kv-cache] reused %zu/%zu prefix tokens (prefilled %zu new in %.1f ms -> %.1f eff tok/s)\n",
                prefix, n_prompt, new_prompt_tokens, prefill_ms, prefill_tok_s);
    }

    out_stats->prompt_tokens = (uint32_t)n_prompt;
    out_stats->prefill_ms    = prefill_ms;
    out_stats->prefill_tok_s = prefill_tok_s;
    if (on_prefill) on_prefill((uint32_t)n_prompt, prefill_ms, prefill_tok_s, user_data);

    Sampler sampler;
    uint64_t seed = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)logits);
    sampler_init(&sampler, params->temperature, params->top_p,
                 params->top_k, params->repeat_penalty, seed);
    sampler_set_penalties(&sampler, params->min_p, params->presence_penalty);

    uint32_t recent[64];
    size_t   n_recent = 0;

    uint32_t pos = (uint32_t)n_prompt;
    uint32_t gen = 0;
    double t_dec0 = now_ms();

    const uint32_t prof_warmup = (params->max_tokens >= 20) ? 4u : 0u;
    const uint32_t prof_end    = prof_warmup + 16u;

    while (gen < params->max_tokens && pos < m->cfg.max_seq_len) {
        bool measure_this = rt->profile && (gen >= prof_warmup && gen < prof_end);
        double t_s0 = measure_this ? now_ms() : 0.0;
        uint32_t next_id = sampler_sample(&sampler, logits, m->cfg.hdr.vocab_size,
                                          recent, n_recent);
        if (measure_this) {
            rt->decode_prof.ms[PROF_SAMPLE] += (now_ms() - t_s0);
        }
        if (tok_is_stop(t, next_id)) break;

        if (n_recent < 64) {
            recent[n_recent++] = next_id;
        } else {
            memmove(recent, recent + 1, 63 * sizeof(uint32_t));
            recent[63] = next_id;
        }

        gen++;
        double dec_ms = now_ms() - t_dec0;
        double dec_tok_s = (dec_ms > 0.0) ? ((double)gen / (dec_ms / 1e3)) : 0.0;

        size_t plen = 0;
        const char *piece = tok_decode_piece(t, next_id, &plen);
        if (on_token) {
            if (!on_token(piece, plen, next_id, dec_tok_s, gen, user_data)) {
                break;
            }
        }

        if (gen >= params->max_tokens || pos + 1 >= m->cfg.max_seq_len) break;
        logits = minicpm5_forward(m, next_id, pos, true,
                                  measure_this ? &rt->decode_prof : NULL);
        if (!logits) break;
        if (rt->kv_tokens && pos < m->cfg.max_seq_len) {
            rt->kv_tokens[pos] = next_id;
            rt->kv_len = (size_t)(pos + 1);
        }
        pos++;
    }

    sampler_free(&sampler);

    double total_dec_ms = now_ms() - t_dec0;
    out_stats->gen_tokens   = gen;
    out_stats->decode_ms    = total_dec_ms;
    out_stats->decode_tok_s = (total_dec_ms > 0.0 && gen > 0)
                                  ? ((double)gen / (total_dec_ms / 1e3))
                                  : 0.0;
    return 0;
}

static void mc5_reset_cache(void *impl) {
    MiniCPM5Runtime *rt = (MiniCPM5Runtime *)impl;
    if (!rt) return;
    rt->kv_len = 0;
    minicpm5_reset_kv(rt->model);
}

static int mc5_generate_chat(void *impl,
                             const ChatMessage *msgs, size_t num_msgs,
                             const GenParams *params,
                             PrefillCallback on_prefill,
                             TokenCallback on_token,
                             void *user_data,
                             GenStats *out_stats) {
    MiniCPM5Runtime *rt = (MiniCPM5Runtime *)impl;
    size_t prompt_len = 0;
    char *formatted = tok_format_chat_ex(rt->tok, msgs, num_msgs, params->enable_thinking, &prompt_len);
    if (!formatted) return -1;

    uint32_t max_ids = rt->model->cfg.max_seq_len;
    uint32_t *ids = (uint32_t *)malloc((size_t)max_ids * sizeof(uint32_t));
    if (!ids) { free(formatted); return -1; }

    int n_tok = tok_encode(rt->tok, formatted, prompt_len, ids, max_ids);
    free(formatted);
    if (n_tok <= 0) { free(ids); return -1; }

    int rc = mc5_generate_tokens(rt, ids, (size_t)n_tok, params,
                                 on_prefill, on_token, user_data, out_stats);
    free(ids);
    return rc;
}

/* ==================== Interactive Terminal Chat Loop ==================== */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} ReplyAccum;

static bool interactive_on_token(const char *piece, size_t piece_len, uint32_t token_id,
                                 double decode_tok_s, uint32_t gen_tokens, void *ud) {
    (void)token_id; (void)decode_tok_s; (void)gen_tokens;
    ReplyAccum *ra = (ReplyAccum *)ud;
    if (piece_len > 0) {
        fwrite(piece, 1, piece_len, stdout);
        fflush(stdout);
        if (ra) {
            if (ra->len + piece_len + 1u > ra->cap) {
                size_t ncap = ra->cap ? ra->cap * 2u : 1024u;
                while (ncap < ra->len + piece_len + 1u) ncap *= 2u;
                char *nb = (char *)realloc(ra->buf, ncap);
                if (nb) { ra->buf = nb; ra->cap = ncap; }
            }
            if (ra->buf && ra->len + piece_len + 1u <= ra->cap) {
                memcpy(ra->buf + ra->len, piece, piece_len);
                ra->len += piece_len;
                ra->buf[ra->len] = '\0';
            }
        }
    }
    return true;
}

typedef int (*ChatFn)(void *, const ChatMessage *, size_t, const GenParams *,
                      PrefillCallback, TokenCallback, void *, GenStats *);
typedef void (*ResetFn)(void *);

static void run_interactive(void *rt_impl, ChatFn chat_fn, ResetFn reset_fn,
                            const char *system_prompt, const GenParams *gp) {
    ChatMessage msgs[128];
    char *owned_contents[128];
    size_t n_msgs = 0;

    if (system_prompt && system_prompt[0]) {
        msgs[n_msgs].role = "system";
        owned_contents[n_msgs] = strdup(system_prompt);
        msgs[n_msgs].content = owned_contents[n_msgs];
        n_msgs++;
    }

    fprintf(stderr, "[interactive] Type a message and press Enter. Commands: /reset, /quit\n");
    char line[4096];
    for (;;) {
        printf("\nYou> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/reset") == 0) {
            for (size_t i = (system_prompt && system_prompt[0]) ? 1u : 0u; i < n_msgs; i++) {
                free(owned_contents[i]);
            }
            n_msgs = (system_prompt && system_prompt[0]) ? 1u : 0u;
            if (reset_fn) reset_fn(rt_impl);
            printf("[conversation & KV cache cleared]\n");
            continue;
        }
        if (n_msgs + 2u >= 128u) {
            printf("[history full — use /reset]\n");
            continue;
        }

        msgs[n_msgs].role = "user";
        owned_contents[n_msgs] = strdup(line);
        msgs[n_msgs].content = owned_contents[n_msgs];
        n_msgs++;

        ReplyAccum ra = {0};
        GenStats stats = {0};
        printf("Assistant> ");
        fflush(stdout);
        int rc = chat_fn(rt_impl, msgs, n_msgs, gp, NULL, interactive_on_token, &ra, &stats);
        printf("\n[perf] Prefill: %u tok (%.1f tok/s) | Decode: %u tok (%.1f tok/s)\n",
               stats.prompt_tokens, stats.prefill_tok_s,
               stats.gen_tokens, stats.decode_tok_s);

        if (rc == 0 && ra.buf && ra.len > 0) {
            /* Strip <think>...</think> before pushing assistant turn into multi-turn history */
            const char *ans = ra.buf;
            const char *end_think = strstr(ra.buf, "</think>");
            if (end_think) {
                ans = end_think + 8;
                while (*ans == '\n' || *ans == '\r' || *ans == ' ') ans++;
            }
            msgs[n_msgs].role = "assistant";
            owned_contents[n_msgs] = strdup(ans);
            msgs[n_msgs].content = owned_contents[n_msgs];
            n_msgs++;
        }
        free(ra.buf);
    }

    for (size_t i = 0; i < n_msgs; i++) free(owned_contents[i]);
}

/* ==================== CLI & Header Auto-Detection ==================== */

static bool cli_on_token(const char *piece, size_t piece_len, uint32_t token_id,
                         double decode_tok_s, uint32_t gen_tokens, void *ud) {
    (void)token_id; (void)decode_tok_s; (void)gen_tokens; (void)ud;
    if (piece_len > 0) {
        fwrite(piece, 1, piece_len, stdout);
        fflush(stdout);
    }
    return true;
}

static int detect_mali_version(const char *model_path, uint32_t *out_ver) {
    FILE *f = fopen(model_path, "rb");
    if (!f) {
        perror("[main] fopen model");
        return -1;
    }
    char magic[4];
    uint32_t ver = 0;
    bool ok = (fread(magic, 1, 4, f) == 4 && fread(&ver, sizeof(ver), 1, f) == 1);
    fclose(f);
    if (!ok || memcmp(magic, "MALI", 4) != 0) {
        fprintf(stderr, "[main] '%s' is not a valid MALI binary\n", model_path);
        return -1;
    }
    *out_ver = ver;
    return 0;
}

static void derive_default_tok_path(const char *model_path, uint32_t mali_ver,
                                    char *out, size_t out_sz) {
    const char *slash = strrchr(model_path, '/');
    const char *pref  = (mali_ver == 3u) ? "minicpm5_tok.bin"
                      : (mali_ver == 2u) ? "qwen4_tok.bin"
                                         : "qwen3_tok.bin";
    if (slash) {
        size_t dlen = (size_t)(slash - model_path);
        if (dlen + 24 < out_sz) {
            memcpy(out, model_path, dlen);
            snprintf(out + dlen, out_sz - dlen, "/%s", pref);
            if (access(out, R_OK) == 0 || mali_ver == 1u) return;
            if (mali_ver == 2u) {
                snprintf(out + dlen, out_sz - dlen, "/qwen3_tok.bin");
                return;
            }
        }
    }
    if (mali_ver == 3u && access("models/minicpm5_tok.bin", R_OK) == 0) {
        snprintf(out, out_sz, "models/minicpm5_tok.bin");
        return;
    }
    snprintf(out, out_sz, "%s", pref);
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.bin> [options]\n"
        "  -m, --model <path>            Path to MALI v1 (Qwen3), v2 (Qwen4), or v3 (MiniCPM5) binary\n"
        "  -t, --tokenizer <path>        Path to MTOK v1/v2 tokenizer binary (auto-detected by default)\n"
        "  -s, --shaders <dir>           Path to compiled .spv directory (default: shaders)\n"
        "  -p, --prompt <text>           Prompt text for CLI generation\n"
        "      --system <text>           Optional system prompt for --chat / --interactive\n"
        "  -n, --max-tokens <int>        Max tokens to generate (default: 256)\n"
        "  -c, --ctx <int>               Max sequence length (default: 4096)\n"
        "      --cpu                     Use multi-core CPU reference backend (MiniCPM5 MALI v3)\n"
        "  -i, --interactive             Start interactive multi-turn terminal chat\n"
        "      --temp <float>            Temperature (0 = greedy, default: 0.6 Qwen / 1.0 MiniCPM5)\n"
        "      --top-p <float>           Top-p nucleus sampling (default: 0.95)\n"
        "      --top-k <int>             Top-k truncation (default: 20 Qwen / 0 MiniCPM5, 0 = off)\n"
        "      --min-p <float>           Min-p relative probability floor (default: 0.0 = off)\n"
        "      --presence-penalty <flt>  Presence penalty for anti-looping (default: 0.0 = off)\n"
        "      --repeat-penalty <flt>    Repetition penalty (default: 1.0 = off, e.g. 1.05)\n"
        "      --expert-budget-mb <int>  Qwen4 MoE unified-RAM expert cache MB (default: 3200)\n"
        "      --hot-cache <path>        Qwen4 warm-start hot-expert frequency file\n"
        "      --chat                    Wrap -p prompt in ChatML template\n"
        "      --no-think                Disable <think> block in chat mode\n"
        "      --profile                 Print per-stage GPU/CPU/UFS breakdown\n"
        "      --serve                   Start HTTP+SSE server (default: 127.0.0.1:8080)\n"
        "      --host <ip>               Server bind IP (default: 127.0.0.1)\n"
        "      --port <port>             Server bind port (default: 8080)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path       = NULL;
    const char *tok_path         = NULL;
    const char *shader_dir       = "shaders";
    const char *prompt           = NULL;
    const char *system_prompt    = NULL;
    const char *host             = "127.0.0.1";
    const char *hot_cache_path   = NULL;
    uint16_t    port             = 8080;
    uint32_t    max_seq_len      = 4096;
    uint32_t    expert_budget_mb = 3200;
    bool        serve_mode       = false;
    bool        chat_mode        = false;
    bool        interactive_mode = false;
    bool        use_cpu          = false;
    bool        profile          = false;
    bool        user_set_temp    = false;
    bool        user_set_topk    = false;

    GenParams gp = {
        .temperature      = 0.6f,
        .top_p            = 0.95f,
        .top_k            = 20u,
        .min_p            = 0.0f,
        .presence_penalty = 0.0f,
        .repeat_penalty   = 1.0f,
        .max_tokens       = 256u,
        .enable_thinking  = true
    };

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--tokenizer") == 0) && i + 1 < argc) {
            tok_path = argv[++i];
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--shaders") == 0) && i + 1 < argc) {
            shader_dir = argv[++i];
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--max-tokens") == 0) && i + 1 < argc) {
            gp.max_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) {
            max_seq_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--cpu") == 0) {
            use_cpu = true;
        } else if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) {
            interactive_mode = true;
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            gp.temperature = strtof(argv[++i], NULL);
            user_set_temp = true;
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            gp.top_p = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            gp.top_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            user_set_topk = true;
        } else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            gp.min_p = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            gp.presence_penalty = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            gp.repeat_penalty = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--expert-budget-mb") == 0 && i + 1 < argc) {
            expert_budget_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--hot-cache") == 0 && i + 1 < argc) {
            hot_cache_path = argv[++i];
        } else if (strcmp(argv[i], "--chat") == 0) {
            chat_mode = true;
        } else if (strcmp(argv[i], "--no-think") == 0) {
            gp.enable_thinking = false;
        } else if (strcmp(argv[i], "--profile") == 0) {
            profile = true;
        } else if (strcmp(argv[i], "--serve") == 0) {
            serve_mode = true;
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = (uint16_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path && !serve_mode) {
        print_usage(argv[0]);
        return 1;
    }

    /* ==================== Dynamic Multi-Model Server Mode ==================== */
    if (serve_mode) {
        VkCtx vk;
        memset(&vk, 0, sizeof(vk));
        bool has_vk = false;
        if (!use_cpu) {
            if (vk_ctx_init(&vk, 4096, 16384) == 0) {
                has_vk = true;
                fprintf(stderr, "[vk] %s | subgroup=%u | maxSSBO=%.2f GB | fp16=%d | sdot=%d | tsBits=%u (%.1fns)\n",
                        vk.device_name, vk.subgroup_size,
                        (double)vk.max_storage_buf_range / (1024.0 * 1024.0 * 1024.0),
                        vk.has_fp16 ? 1 : 0, vk.has_int_dot ? 1 : 0,
                        vk.timestamp_valid_bits, vk.timestamp_period_ns);
            } else {
                fprintf(stderr, "[vk] Vulkan unavailable, falling back to CPU-only server mode\n");
            }
        }

        ModelManager mgr;
        model_mgr_init(&mgr, has_vk ? &vk : NULL, shader_dir, expert_budget_mb, hot_cache_path, profile);
        model_mgr_scan(&mgr, model_path, tok_path);

        fprintf(stderr, "[mgr] discovered %zu catalog entries:\n", mgr.num_models);
        const char *initial_target = model_path;
        for (size_t i = 0; i < mgr.num_models; i++) {
            const ModelEntry *e = &mgr.catalog[i];
            fprintf(stderr, "  - %-22s | %-12s | %-7s | %.2f GB | %s\n",
                    e->id, e->quant, e->format,
                    (double)e->size_bytes / (1024.0 * 1024.0 * 1024.0),
                    e->available ? "READY" : e->unavail_reason);
            if (!initial_target && e->available) initial_target = e->id;
        }

        if (initial_target) {
            char err[256] = {0};
            if (model_mgr_select(&mgr, initial_target, max_seq_len, use_cpu, err, sizeof(err)) != 0) {
                fprintf(stderr, "[mgr] failed to load initial model: %s\n", err);
                model_mgr_destroy(&mgr);
                if (has_vk) vk_ctx_destroy(&vk);
                return 1;
            }
        }

        ServerEngine eng;
        model_mgr_bind_server(&mgr, &eng);
        int rc = (server_run(&eng, host, port) == 0) ? 0 : 1;
        model_mgr_destroy(&mgr);
        if (has_vk) vk_ctx_destroy(&vk);
        return rc;
    }

    uint32_t mali_ver = 0;
    if (detect_mali_version(model_path, &mali_ver) != 0) {
        return 1;
    }
    if (mali_ver != 1u && mali_ver != 2u && mali_ver != 3u) {
        fprintf(stderr, "[main] unsupported MALI format version %u\n", mali_ver);
        return 1;
    }
    if (use_cpu && mali_ver != 3u) {
        fprintf(stderr, "[main] --cpu mode is currently supported for MALI v3 (MiniCPM5) models\n");
        return 1;
    }
    if (mali_ver == 3u) {
        if (!user_set_temp) gp.temperature = 1.0f;
        if (!user_set_topk) gp.top_k = 0u;
    }

    char default_tok[512];
    if (!tok_path) {
        derive_default_tok_path(model_path, mali_ver, default_tok, sizeof(default_tok));
        tok_path = default_tok;
    }

    /* 1. Initialize Vulkan 1.3 compute context (skipped in --cpu mode) */
    VkCtx vk;
    memset(&vk, 0, sizeof(vk));
    if (!use_cpu) {
        if (vk_ctx_init(&vk, 4096, 16384) != 0) {
            return 1;
        }
        fprintf(stderr, "[vk] %s | subgroup=%u | maxSSBO=%.2f GB | fp16=%d | sdot=%d | tsBits=%u (%.1fns)\n",
                vk.device_name, vk.subgroup_size,
                (double)vk.max_storage_buf_range / (1024.0 * 1024.0 * 1024.0),
                vk.has_fp16 ? 1 : 0, vk.has_int_dot ? 1 : 0,
                vk.timestamp_valid_bits, vk.timestamp_period_ns);
    }

    /* 2. Load tokenizer */
    Tokenizer tok;
    if (tok_load(&tok, tok_path) != 0) {
        if (!use_cpu) vk_ctx_destroy(&vk);
        return 1;
    }
    fprintf(stderr, "[tok] loaded '%s': vocab=%u merges=%u specials=%u pretok=%u chat=%u\n",
            tok_path, tok.vocab_size, tok.num_merges, tok.num_special,
            tok.pretok_mode, tok.chat_mode);

    int exit_code = 0;

    if (mali_ver == 1u) {
        /* ==================== MALI v1: Qwen3 ==================== */
        double t_load0 = now_ms();
        Qwen3Model model;
        if (qwen3_load(&model, &vk, model_path, shader_dir, max_seq_len) != 0) {
            tok_free(&tok);
            vk_ctx_destroy(&vk);
            return 1;
        }
        double load_ms = now_ms() - t_load0;
        fprintf(stderr, "[qwen3] loaded in %.1f ms | L=%u D=%u FFN=%u H=%u/%u HD=%u V=%u ctx=%u | GPU=%.2f GB\n",
                load_ms, model.cfg.n_layers, model.cfg.dim, model.cfg.ffn_dim,
                model.cfg.n_heads, model.cfg.n_kv_heads, model.cfg.head_dim,
                model.cfg.vocab_size, model.cfg.max_seq_len,
                (double)vk.total_allocated_bytes / (1024.0 * 1024.0 * 1024.0));

        Qwen3Runtime rt = {
            .model     = &model,
            .tok       = &tok,
            .profile   = profile,
            .kv_tokens = (uint32_t *)calloc(model.cfg.max_seq_len, sizeof(uint32_t)),
            .kv_len    = 0
        };

        if (interactive_mode) {
            run_interactive(&rt, q3_generate_chat, q3_reset_cache, system_prompt, &gp);
        } else {
            if (!prompt) prompt = "The capital of France is";
            GenStats stats = {0};

            if (chat_mode) {
                ChatMessage msgs[2];
                size_t nm = 0;
                if (system_prompt && system_prompt[0]) {
                    msgs[nm++] = (ChatMessage){ .role = "system", .content = system_prompt };
                }
                msgs[nm++] = (ChatMessage){ .role = "user", .content = prompt };
                if (q3_generate_chat(&rt, msgs, nm, &gp, NULL, cli_on_token, NULL, &stats) != 0) {
                    exit_code = 1;
                }
            } else {
                uint32_t *ids = (uint32_t *)malloc((size_t)model.cfg.max_seq_len * sizeof(uint32_t));
                if (!ids) {
                    exit_code = 1;
                } else {
                    int n_tok = tok_encode(&tok, prompt, strlen(prompt), ids, model.cfg.max_seq_len);
                    if (n_tok <= 0) {
                        fprintf(stderr, "[cli] failed to tokenize prompt\n");
                        exit_code = 1;
                    } else {
                        fputs(prompt, stdout);
                        fflush(stdout);
                        if (q3_generate_tokens(&rt, ids, (size_t)n_tok, &gp,
                                               NULL, cli_on_token, NULL, &stats) != 0) {
                            exit_code = 1;
                        }
                    }
                    free(ids);
                }
            }

            if (exit_code == 0) {
                printf("\n\n[perf] Prefill: %u tokens in %.2f ms (%.2f tok/s) | Decode: %u tokens in %.2f ms (%.2f tok/s)\n",
                       stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_s,
                       stats.gen_tokens, stats.decode_ms, stats.decode_tok_s);
                if (profile) {
                    prof_print("prefill", &rt.prefill_prof);
                    prof_print("decode", &rt.decode_prof);
                }
            }
        }

        free(rt.kv_tokens);
        qwen3_free(&model);
    } else if (mali_ver == 2u) {
        /* ==================== MALI v2: Qwen4 Hybrid MoE + UFS 4.1 ==================== */
        double t_load0 = now_ms();
        Qwen4Model model;
        if (qwen4_load(&model, &vk, model_path, shader_dir, max_seq_len,
                       expert_budget_mb, hot_cache_path) != 0) {
            tok_free(&tok);
            vk_ctx_destroy(&vk);
            return 1;
        }
        double load_ms = now_ms() - t_load0;
        fprintf(stderr, "[qwen4] loaded in %.1f ms | L=%u (cycle=%u) D=%u V=%u MoE=%u(top%u) ctx=%u | GPU=%.2f GB (ecache=%.1f MB)\n",
                load_ms, model.cfg.hdr.n_layers, model.cfg.hdr.cycle_len,
                model.cfg.hdr.dim, model.cfg.hdr.vocab_size,
                model.cfg.hdr.moe_num_experts, model.cfg.hdr.moe_top_k,
                model.cfg.max_seq_len,
                (double)vk.total_allocated_bytes / (1024.0 * 1024.0 * 1024.0),
                model.has_ecache ? model.ecache.cache_mb : 0.0);

        Qwen4Runtime rt = {
            .model      = &model,
            .tok        = &tok,
            .profile    = profile,
            .fwd_tokens = (uint32_t *)calloc(model.cfg.max_seq_len, sizeof(uint32_t))
        };

        if (interactive_mode) {
            run_interactive(&rt, q4_generate_chat, q4_reset_cache, system_prompt, &gp);
        } else {
            if (!prompt) prompt = "The capital of France is";
            GenStats stats = {0};

            if (chat_mode) {
                ChatMessage msgs[2];
                size_t nm = 0;
                if (system_prompt && system_prompt[0]) {
                    msgs[nm++] = (ChatMessage){ .role = "system", .content = system_prompt };
                }
                msgs[nm++] = (ChatMessage){ .role = "user", .content = prompt };
                if (q4_generate_chat(&rt, msgs, nm, &gp, NULL, cli_on_token, NULL, &stats) != 0) {
                    exit_code = 1;
                }
            } else {
                uint32_t *ids = (uint32_t *)malloc((size_t)model.cfg.max_seq_len * sizeof(uint32_t));
                if (!ids) {
                    exit_code = 1;
                } else {
                    int n_tok = tok_encode(&tok, prompt, strlen(prompt), ids, model.cfg.max_seq_len);
                    if (n_tok <= 0) {
                        fprintf(stderr, "[cli] failed to tokenize prompt\n");
                        exit_code = 1;
                    } else {
                        fputs(prompt, stdout);
                        fflush(stdout);
                        if (q4_generate_tokens(&rt, ids, (size_t)n_tok, &gp,
                                               NULL, cli_on_token, NULL, &stats) != 0) {
                            exit_code = 1;
                        }
                    }
                    free(ids);
                }
            }

            if (exit_code == 0) {
                printf("\n\n[perf] Prefill: %u tokens in %.2f ms (%.2f tok/s) | Decode: %u tokens in %.2f ms (%.2f tok/s)",
                       stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_s,
                       stats.gen_tokens, stats.decode_ms, stats.decode_tok_s);
                if (model.has_ecache) {
                    printf(" | MoE hit=%.1f%% (%llu/%llu) UFS=%.1fms (%.1fMB)",
                           expert_cache_hit_rate(&model.ecache) * 100.0,
                           (unsigned long long)model.ecache.hits,
                           (unsigned long long)(model.ecache.hits + model.ecache.misses),
                           model.ecache.ufs_ms,
                           (double)model.ecache.bytes_read / (1024.0 * 1024.0));
                }
                printf("\n");
                if (profile) {
                    qwen4_prof_print("prefill", &rt.prefill_prof);
                    qwen4_prof_print("decode", &rt.decode_prof);
                }
            }
        }

        if (hot_cache_path && model.has_ecache) {
            expert_cache_save_hot(&model.ecache, hot_cache_path);
        }
        free(rt.fwd_tokens);
        qwen4_free(&model);
    } else {
        /* ==================== MALI v3: MiniCPM5-2B (GPU Vulkan or CPU) ==================== */
        double t_load0 = now_ms();
        MiniCPM5Model model;
        if (minicpm5_load(&model, use_cpu ? NULL : &vk, model_path, shader_dir,
                          max_seq_len, use_cpu) != 0) {
            tok_free(&tok);
            if (!use_cpu) vk_ctx_destroy(&vk);
            return 1;
        }
        double load_ms = now_ms() - t_load0;
        const char *q_str  = (model.cfg.hdr.quant_type    == MALI_QUANT_Q8_0) ? "Q8_0" : "Q4_0";
        const char *lh_str = (model.cfg.hdr.lm_head_quant == MALI_QUANT_Q8_0) ? "Q8_0" : "Q4_0";
        if (use_cpu) {
            fprintf(stderr, "[minicpm5:cpu] loaded '%s' in %.1f ms | L=%u D=%u FFN=%u H=%u/%u HD=%u V=%u ctx=%u | quant=%s/%s | threads=%u\n",
                    model.cfg.hdr.model_name, load_ms,
                    model.cfg.hdr.n_layers, model.cfg.hdr.dim, model.cfg.hdr.ffn_dim,
                    model.cfg.hdr.n_heads, model.cfg.hdr.n_kv_heads, model.cfg.hdr.head_dim,
                    model.cfg.hdr.vocab_size, model.cfg.max_seq_len, q_str, lh_str,
                    model.cpu_threads);
        } else {
            fprintf(stderr, "[minicpm5] loaded '%s' in %.1f ms | L=%u D=%u FFN=%u H=%u/%u HD=%u V=%u ctx=%u | quant=%s/%s | GPU=%.2f GB\n",
                    model.cfg.hdr.model_name, load_ms,
                    model.cfg.hdr.n_layers, model.cfg.hdr.dim, model.cfg.hdr.ffn_dim,
                    model.cfg.hdr.n_heads, model.cfg.hdr.n_kv_heads, model.cfg.hdr.head_dim,
                    model.cfg.hdr.vocab_size, model.cfg.max_seq_len, q_str, lh_str,
                    (double)vk.total_allocated_bytes / (1024.0 * 1024.0 * 1024.0));
        }

        MiniCPM5Runtime rt = {
            .model     = &model,
            .tok       = &tok,
            .profile   = profile,
            .kv_tokens = (uint32_t *)calloc(model.cfg.max_seq_len, sizeof(uint32_t)),
            .kv_len    = 0
        };

        if (interactive_mode) {
            run_interactive(&rt, mc5_generate_chat, mc5_reset_cache, system_prompt, &gp);
        } else {
            if (!prompt) prompt = "The capital of France is";
            GenStats stats = {0};

            if (chat_mode) {
                ChatMessage msgs[2];
                size_t nm = 0;
                if (system_prompt && system_prompt[0]) {
                    msgs[nm++] = (ChatMessage){ .role = "system", .content = system_prompt };
                }
                msgs[nm++] = (ChatMessage){ .role = "user", .content = prompt };
                if (mc5_generate_chat(&rt, msgs, nm, &gp, NULL, cli_on_token, NULL, &stats) != 0) {
                    exit_code = 1;
                }
            } else {
                uint32_t *ids = (uint32_t *)malloc((size_t)model.cfg.max_seq_len * sizeof(uint32_t));
                if (!ids) {
                    exit_code = 1;
                } else {
                    size_t off = 0;
                    bool add_bos = ((model.cfg.hdr.flags & MALI_V3_FLAG_ADD_BOS_RAW) != 0) &&
                                   (tok.bos_id != TOK_INVALID_ID) &&
                                   (strncmp(prompt, "<s>", 3) != 0);
                    if (add_bos) ids[off++] = tok.bos_id;
                    int n_tok = tok_encode(&tok, prompt, strlen(prompt),
                                           ids + off, model.cfg.max_seq_len - off);
                    if (n_tok <= 0) {
                        fprintf(stderr, "[cli] failed to tokenize prompt\n");
                        exit_code = 1;
                    } else {
                        fputs(prompt, stdout);
                        fflush(stdout);
                        if (mc5_generate_tokens(&rt, ids, off + (size_t)n_tok, &gp,
                                                NULL, cli_on_token, NULL, &stats) != 0) {
                            exit_code = 1;
                        }
                    }
                    free(ids);
                }
            }

            if (exit_code == 0) {
                printf("\n\n[perf] Prefill: %u tokens in %.2f ms (%.2f tok/s) | Decode: %u tokens in %.2f ms (%.2f tok/s)\n",
                       stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_s,
                       stats.gen_tokens, stats.decode_ms, stats.decode_tok_s);
                if (profile) {
                    prof_print("prefill", &rt.prefill_prof);
                    prof_print("decode", &rt.decode_prof);
                }
            }
        }

        free(rt.kv_tokens);
        minicpm5_free(&model);
    }

    tok_free(&tok);
    if (!use_cpu) vk_ctx_destroy(&vk);
    return exit_code;
}
