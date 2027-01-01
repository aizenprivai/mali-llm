#define _POSIX_C_SOURCE 200809L
#include "server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

/* Minimal fallback HTML only if web/index.html is missing on disk */
static const char FALLBACK_HTML[] =
"<!doctype html><html><head><meta charset=\"utf-8\"><title>mali-llm</title></head>"
"<body style=\"font-family:system-ui;padding:32px;background:#FAF9F5;color:#141413\">"
"<h2>mali-llm server running</h2>"
"<p>Frontend assets not found in <code>web/</code>. Start <code>mali-llm</code> from the project root directory.</p>"
"</body></html>\n";

static volatile sig_atomic_t g_stop_server = 0;
static pthread_mutex_t g_infer_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_meta_lock  = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_chats_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    char     model_id[96];
    char     model_name[128];
    char     quant[48];
    char     backend_mode[16];
    char     device_name[128];
    uint32_t n_layers;
    uint32_t dim;
    uint32_t max_seq_len;
    size_t   gpu_mem_bytes;
    bool     has_sdot;
    bool     is_moe;
    bool     supports_cpu;
    bool     implicit_think;
    double   moe_hit_rate;
    double   moe_cache_mb;
    bool     busy;
    char     loading_model[96];
} EngineSnapshot;

static EngineSnapshot g_snap;
static char          *g_snap_models_json = NULL;
static char           g_web_root[512] = "web";

static void detect_web_root(void) {
    struct stat st;
    if (stat("web/index.html", &st) == 0) {
        snprintf(g_web_root, sizeof(g_web_root), "web");
        return;
    }
    char exe[512];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1u);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            snprintf(g_web_root, sizeof(g_web_root), "%.480s/web", exe);
            return;
        }
    }
    snprintf(g_web_root, sizeof(g_web_root), "web");
}

/* Must be called while holding g_infer_lock (or before accepting clients). */
static void refresh_meta_snapshot(const ServerEngine *engine) {
    EngineInfo info;
    if (engine->get_info) engine->get_info(engine->impl, &info);
    else info = engine->info;

    double hit = 0.0, cmb = 0.0;
    if (info.is_moe && engine->get_moe_stats) {
        engine->get_moe_stats(engine->impl, &hit, &cmb);
    }

    char *mjson = NULL;
    if (engine->list_models_json) {
        mjson = engine->list_models_json(engine->impl);
    }

    pthread_mutex_lock(&g_meta_lock);
    snprintf(g_snap.model_id,     sizeof(g_snap.model_id),     "%s", info.model_id     ? info.model_id     : "");
    snprintf(g_snap.model_name,   sizeof(g_snap.model_name),   "%s", info.model_name   ? info.model_name   : "mali-llm");
    snprintf(g_snap.quant,        sizeof(g_snap.quant),        "%s", info.quant        ? info.quant        : "");
    snprintf(g_snap.backend_mode, sizeof(g_snap.backend_mode), "%s", info.backend_mode ? info.backend_mode : "gpu");
    snprintf(g_snap.device_name,  sizeof(g_snap.device_name),  "%s", info.device_name  ? info.device_name  : "Vulkan");
    g_snap.n_layers       = info.n_layers;
    g_snap.dim            = info.dim;
    g_snap.max_seq_len    = info.max_seq_len;
    g_snap.gpu_mem_bytes  = info.gpu_mem_bytes;
    g_snap.has_sdot       = info.has_sdot;
    g_snap.is_moe         = info.is_moe;
    g_snap.supports_cpu   = info.supports_cpu;
    g_snap.implicit_think = info.implicit_think;
    g_snap.moe_hit_rate   = hit;
    g_snap.moe_cache_mb   = cmb;
    free(g_snap_models_json);
    g_snap_models_json = mjson;
    pthread_mutex_unlock(&g_meta_lock);
}

static void handle_stop_signal(int sig) {
    (void)sig;
    g_stop_server = 1;
}

static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static size_t utf8_complete_len(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b = buf[i];
        size_t seq = 1;
        if      ((b & 0x80u) == 0x00u) seq = 1;
        else if ((b & 0xE0u) == 0xC0u) seq = 2;
        else if ((b & 0xF0u) == 0xE0u) seq = 3;
        else if ((b & 0xF8u) == 0xF0u) seq = 4;
        else { i++; continue; }

        if (i + seq > len) {
            bool valid_partial = true;
            for (size_t k = i + 1; k < len; k++) {
                if ((buf[k] & 0xC0u) != 0x80u) { valid_partial = false; break; }
            }
            if (valid_partial) return i;
            i++;
            continue;
        }
        i += seq;
    }
    return len;
}

static size_t json_escape(const char *src, size_t src_len, char *dst, size_t dst_cap) {
    size_t w = 0;
    for (size_t i = 0; i < src_len && w + 8 < dst_cap; i++) {
        unsigned char c = (unsigned char)src[i];
        switch (c) {
            case '\"': dst[w++] = '\\'; dst[w++] = '\"'; break;
            case '\\': dst[w++] = '\\'; dst[w++] = '\\'; break;
            case '\b': dst[w++] = '\\'; dst[w++] = 'b';  break;
            case '\f': dst[w++] = '\\'; dst[w++] = 'f';  break;
            case '\n': dst[w++] = '\\'; dst[w++] = 'n';  break;
            case '\r': dst[w++] = '\\'; dst[w++] = 'r';  break;
            case '\t': dst[w++] = '\\'; dst[w++] = 't';  break;
            default:
                if (c < 0x20u) w += (size_t)snprintf(dst + w, dst_cap - w, "\\u%04x", c);
                else dst[w++] = (char)c;
                break;
        }
    }
    dst[w] = '\0';
    return w;
}

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static char *parse_json_string(const char **pp) {
    const char *p = skip_ws(*pp);
    if (*p != '\"') return NULL;
    p++;
    size_t cap = 64, len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;

    while (*p && *p != '\"') {
        if (len + 8 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(out, cap);
            if (!nb) { free(out); return NULL; }
            out = nb;
        }
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '\"': out[len++] = '\"'; p++; break;
                case '\\': out[len++] = '\\'; p++; break;
                case '/':  out[len++] = '/';  p++; break;
                case 'b':  out[len++] = '\b'; p++; break;
                case 'f':  out[len++] = '\f'; p++; break;
                case 'n':  out[len++] = '\n'; p++; break;
                case 'r':  out[len++] = '\r'; p++; break;
                case 't':  out[len++] = '\t'; p++; break;
                case 'u': {
                    unsigned int cp = 0;
                    if (sscanf(p + 1, "%4x", &cp) == 1) {
                        if (cp < 0x80) {
                            out[len++] = (char)cp;
                        } else if (cp < 0x800) {
                            out[len++] = (char)(0xC0 | (cp >> 6));
                            out[len++] = (char)(0x80 | (cp & 0x3F));
                        } else {
                            out[len++] = (char)(0xE0 | (cp >> 12));
                            out[len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                            out[len++] = (char)(0x80 | (cp & 0x3F));
                        }
                        p += 5;
                    } else {
                        p++;
                    }
                    break;
                }
                default: out[len++] = *p++; break;
            }
        } else {
            out[len++] = *p++;
        }
    }
    if (*p == '\"') p++;
    out[len] = '\0';
    *pp = p;
    return out;
}

/* Top-level JSON key finder (skips nested {} and [] and string contents properly) */
static const char *find_json_key(const char *json, const char *key) {
    const char *p = skip_ws(json);
    if (*p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    int depth = 0;
    while (*p) {
        p = skip_ws(p);
        if (*p == '\0' || (*p == '}' && depth == 0)) break;
        if (*p == ',' && depth == 0) { p++; continue; }
        if (depth == 0 && *p == '\"') {
            const char *ks = p + 1;
            const char *q = ks;
            while (*q && *q != '\"') {
                if (*q == '\\' && q[1]) q += 2;
                else q++;
            }
            size_t found_len = (size_t)(q - ks);
            const char *after_key = (*q == '\"') ? skip_ws(q + 1) : q;
            if (*after_key == ':') {
                const char *val = skip_ws(after_key + 1);
                if (found_len == klen && memcmp(ks, key, klen) == 0) {
                    return val;
                }
                /* Skip value */
                p = val;
                if (*p == '\"') {
                    p++;
                    while (*p && *p != '\"') { if (*p == '\\' && p[1]) p += 2; else p++; }
                    if (*p == '\"') p++;
                } else if (*p == '{' || *p == '[') {
                    int d = 1;
                    p++;
                    while (*p && d > 0) {
                        if (*p == '\"') {
                            p++;
                            while (*p && *p != '\"') { if (*p == '\\' && p[1]) p += 2; else p++; }
                            if (*p == '\"') p++;
                        } else {
                            if (*p == '{' || *p == '[') d++;
                            else if (*p == '}' || *p == ']') d--;
                            p++;
                        }
                    }
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
                continue;
            }
        }
        p++;
    }
    return NULL;
}

typedef struct {
    char *role;
    char *content;
} OwnedMsg;

typedef struct {
    char     model_id[96];
    char     backend[16];
    uint32_t ctx_len;
    bool     has_model;
    bool     has_backend;
    bool     has_ctx;
    bool     user_set_temp;
    bool     user_set_topk;
} ChatMetaReq;

static size_t parse_chat_request(const char *body, OwnedMsg **out_msgs,
                                 GenParams *gp, ChatMetaReq *meta) {
    memset(meta, 0, sizeof(*meta));
    gp->temperature      = 0.7f;
    gp->top_p            = 0.95f;
    gp->top_k            = 20u;
    gp->min_p            = 0.0f;
    gp->presence_penalty = 0.0f;
    gp->repeat_penalty   = 1.0f;
    gp->max_tokens       = 1024u;
    gp->enable_thinking  = true;

    const char *v;
    if ((v = find_json_key(body, "model")) != NULL && *v == '\"') {
        const char *p = v;
        char *s = parse_json_string(&p);
        if (s && s[0]) { snprintf(meta->model_id, sizeof(meta->model_id), "%s", s); meta->has_model = true; }
        free(s);
    }
    if ((v = find_json_key(body, "backend")) != NULL && *v == '\"') {
        const char *p = v;
        char *s = parse_json_string(&p);
        if (s && s[0]) { snprintf(meta->backend, sizeof(meta->backend), "%s", s); meta->has_backend = true; }
        free(s);
    }
    if ((v = find_json_key(body, "ctx")) != NULL) {
        meta->ctx_len = (uint32_t)strtoul(v, NULL, 10);
        if (meta->ctx_len >= 512u) meta->has_ctx = true;
    }
    if ((v = find_json_key(body, "temperature")) != NULL)      { gp->temperature = strtof(v, NULL); meta->user_set_temp = true; }
    if ((v = find_json_key(body, "top_p")) != NULL)            gp->top_p = strtof(v, NULL);
    if ((v = find_json_key(body, "top_k")) != NULL)            { gp->top_k = (uint32_t)strtoul(v, NULL, 10); meta->user_set_topk = true; }
    if ((v = find_json_key(body, "min_p")) != NULL)            gp->min_p = strtof(v, NULL);
    if ((v = find_json_key(body, "presence_penalty")) != NULL) gp->presence_penalty = strtof(v, NULL);
    if ((v = find_json_key(body, "repeat_penalty")) != NULL)   gp->repeat_penalty = strtof(v, NULL);
    if ((v = find_json_key(body, "max_tokens")) != NULL)       gp->max_tokens = (uint32_t)strtoul(v, NULL, 10);
    if ((v = find_json_key(body, "think")) != NULL)            gp->enable_thinking = (strncmp(v, "true", 4) == 0);
    if (gp->max_tokens == 0) gp->max_tokens = 512;
    if (gp->max_tokens > 8192) gp->max_tokens = 8192;

    OwnedMsg *msgs = NULL;
    size_t n_msgs = 0, cap = 0;

    const char *arr = find_json_key(body, "messages");
    if (arr && *arr == '[') {
        const char *p = arr + 1;
        while (*p) {
            p = skip_ws(p);
            if (*p == ']' || *p == '\0') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') break;
            p++;

            char *role = NULL;
            char *content = NULL;
            while (*p && *p != '}') {
                p = skip_ws(p);
                if (*p == ',') { p++; continue; }
                if (*p == '}') break;
                char *k = parse_json_string(&p);
                if (!k) break;
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (*p == '\"') {
                    char *val = parse_json_string(&p);
                    if (strcmp(k, "role") == 0) { free(role); role = val; }
                    else if (strcmp(k, "content") == 0) { free(content); content = val; }
                    else free(val);
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
                free(k);
            }
            if (*p == '}') p++;
            if (role && content) {
                if (n_msgs == cap) {
                    cap = cap ? cap * 2 : 8;
                    msgs = (OwnedMsg *)realloc(msgs, cap * sizeof(OwnedMsg));
                }
                msgs[n_msgs].role = role;
                msgs[n_msgs].content = content;
                n_msgs++;
            } else {
                free(role);
                free(content);
            }
        }
    } else if ((v = find_json_key(body, "prompt")) != NULL && *v == '\"') {
        const char *p = v;
        char *content = parse_json_string(&p);
        if (content) {
            msgs = (OwnedMsg *)malloc(sizeof(OwnedMsg));
            msgs[0].role = strdup("user");
            msgs[0].content = content;
            n_msgs = 1;
        }
    }

    *out_msgs = msgs;
    return n_msgs;
}

/* ==================== SSE Streaming Callbacks ==================== */

typedef struct {
    int      fd;
    bool     broken;
    uint8_t  utf8_pend[8];
    size_t   utf8_len;
    uint32_t last_token_id;
    double   last_decode_tok_s;
    uint32_t last_gen_tokens;
} SseClient;

static bool sse_emit_text(SseClient *c, const char *text, size_t text_len,
                          uint32_t token_id, double decode_tok_s, uint32_t gen_tokens) {
    if (c->broken) return false;
    char esc[1536];
    json_escape(text, text_len, esc, sizeof(esc));
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
                     "event: token\ndata: {\"text\":\"%s\",\"id\":%u,\"decode_tok_s\":%.2f,\"tokens\":%u}\n\n",
                     esc, token_id, decode_tok_s, gen_tokens);
    if (n <= 0 || send_all(c->fd, buf, (size_t)n) != 0) {
        c->broken = true;
        return false;
    }
    return true;
}

static void sse_on_prefill(uint32_t prompt_tokens, double prefill_ms,
                           double prefill_tok_s, void *ud) {
    SseClient *c = (SseClient *)ud;
    if (c->broken) return;
    char buf[256];
    int n = snprintf(buf, sizeof(buf),
                     "event: stats\ndata: {\"phase\":\"prefill\",\"tokens\":%u,\"ms\":%.2f,\"tok_s\":%.2f}\n\n",
                     prompt_tokens, prefill_ms, prefill_tok_s);
    if (n > 0 && send_all(c->fd, buf, (size_t)n) != 0) c->broken = true;
}

static bool sse_on_token(const char *piece, size_t piece_len, uint32_t token_id,
                         double decode_tok_s, uint32_t gen_tokens, void *ud) {
    SseClient *c = (SseClient *)ud;
    if (c->broken) return false;

    c->last_token_id     = token_id;
    c->last_decode_tok_s = decode_tok_s;
    c->last_gen_tokens   = gen_tokens;

    uint8_t stack_buf[512];
    size_t total = c->utf8_len + piece_len;
    uint8_t *comb = (total <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total);
    if (!comb) return false;

    if (c->utf8_len > 0) memcpy(comb, c->utf8_pend, c->utf8_len);
    if (piece_len > 0)   memcpy(comb + c->utf8_len, piece, piece_len);

    size_t emit_len = utf8_complete_len(comb, total);
    size_t rem      = total - emit_len;
    if (rem > sizeof(c->utf8_pend)) { emit_len = total; rem = 0; }
    if (rem > 0) memcpy(c->utf8_pend, comb + emit_len, rem);
    c->utf8_len = rem;

    bool ok = true;
    if (emit_len > 0) {
        ok = sse_emit_text(c, (const char *)comb, emit_len, token_id, decode_tok_s, gen_tokens);
    }
    if (comb != stack_buf) free(comb);
    return ok;
}

static void sse_flush_utf8(SseClient *c) {
    if (!c->broken && c->utf8_len > 0) {
        sse_emit_text(c, (const char *)c->utf8_pend, c->utf8_len,
                      c->last_token_id, c->last_decode_tok_s, c->last_gen_tokens);
        c->utf8_len = 0;
    }
}

/* ==================== Static File & JSON Helpers ==================== */

static void send_json_resp(int fd, int status_code, const char *status_text,
                           const char *body, size_t body_len) {
    char hdr[320];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "Cache-Control: no-store\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      status_code, status_text, body_len);
    send_all(fd, hdr, (size_t)hn);
    if (body && body_len > 0) send_all(fd, body, body_len);
}

static bool serve_static_file(int fd, const char *file_path, const char *content_type) {
    FILE *f = fopen(file_path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 0 || sz > 8 * 1024 * 1024) { fclose(f); return false; }
    rewind(f);

    char *data = (char *)malloc((size_t)sz + 1u);
    if (!data) { fclose(f); return false; }
    size_t nr = fread(data, 1, (size_t)sz, f);
    fclose(f);

    char hdr[320];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 200 OK\r\n"
                      "Content-Type: %s\r\n"
                      "Cache-Control: no-store\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      content_type, nr);
    send_all(fd, hdr, (size_t)hn);
    send_all(fd, data, nr);
    free(data);
    return true;
}

static bool serve_web_asset(int fd, const char *name, const char *content_type) {
    char p[640];
    snprintf(p, sizeof(p), "%s/%s", g_web_root, name);
    if (serve_static_file(fd, p, content_type)) return true;
    if (strcmp(g_web_root, "web") != 0) {
        snprintf(p, sizeof(p), "web/%s", name);
        return serve_static_file(fd, p, content_type);
    }
    return false;
}

static void query_info(const ServerEngine *engine, EngineInfo *out) {
    if (engine->get_info) engine->get_info(engine->impl, out);
    else *out = engine->info;
}

/* ==================== HTTP Request Handler ==================== */

static void handle_client(const ServerEngine *engine, int cfd) {
    size_t cap = 32768, len = 0;
    char *req = (char *)malloc(cap);
    if (!req) return;

    const char *hdr_end = NULL;
    size_t content_length = 0;
    size_t hdr_bytes = 0;
    const size_t max_req = 4u * 1024u * 1024u;

    while (len < max_req) {
        if (len + 4096 >= cap) {
            size_t ncap = cap * 2u;
            if (ncap > max_req + 4096u) ncap = max_req + 4096u;
            char *nb = (char *)realloc(req, ncap);
            if (!nb) { free(req); return; }
            req = nb;
            cap = ncap;
        }
        ssize_t n = recv(cfd, req + len, cap - len - 1u, 0);
        if (n <= 0) break;
        len += (size_t)n;
        req[len] = '\0';

        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                hdr_bytes = (size_t)(hdr_end - req) + 4u;
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                if (cl && cl < hdr_end) {
                    content_length = (size_t)strtoull(cl + 15, NULL, 10);
                }
            }
        }
        if (hdr_end && len >= hdr_bytes + content_length) break;
    }

    if (!hdr_end) { free(req); return; }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);
    /* Strip query string for routing */
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        const char *resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, resp, strlen(resp));
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        if (!serve_web_asset(cfd, "index.html", "text/html; charset=utf-8")) {
            char hdr[256];
            size_t blen = strlen(FALLBACK_HTML);
            int hn = snprintf(hdr, sizeof(hdr),
                              "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                              "Cache-Control: no-store\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                              blen);
            send_all(cfd, hdr, (size_t)hn);
            send_all(cfd, FALLBACK_HTML, blen);
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/app.css") == 0) {
        if (!serve_web_asset(cfd, "app.css", "text/css; charset=utf-8")) {
            send_json_resp(cfd, 404, "Not Found", "{\"error\":\"app.css not found\"}", 29);
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/app.js") == 0) {
        if (!serve_web_asset(cfd, "app.js", "application/javascript; charset=utf-8")) {
            send_json_resp(cfd, 404, "Not Found", "{\"error\":\"app.js not found\"}", 28);
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        EngineSnapshot s;
        pthread_mutex_lock(&g_meta_lock);
        s = g_snap;
        pthread_mutex_unlock(&g_meta_lock);

        char body[1024];
        int bn;
        if (s.is_moe) {
            bn = snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"busy\":%s,\"loading_model\":\"%s\","
                          "\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
                          "\"backend\":\"%s\",\"supports_cpu\":%s,\"implicit_think\":%s,\"device\":\"%s\","
                          "\"sdot\":%s,\"layers\":%u,\"dim\":%u,\"max_seq_len\":%u,\"gpu_mb\":%.2f,"
                          "\"expert_hit_rate\":%.4f,\"cache_mb\":%.2f}",
                          s.busy ? "true" : "false", s.loading_model,
                          s.model_id, s.model_name, s.quant,
                          s.backend_mode, s.supports_cpu ? "true" : "false",
                          s.implicit_think ? "true" : "false", s.device_name,
                          s.has_sdot ? "true" : "false",
                          s.n_layers, s.dim, s.max_seq_len,
                          (double)s.gpu_mem_bytes / (1024.0 * 1024.0),
                          s.moe_hit_rate, s.moe_cache_mb);
        } else {
            bn = snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"busy\":%s,\"loading_model\":\"%s\","
                          "\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
                          "\"backend\":\"%s\",\"supports_cpu\":%s,\"implicit_think\":%s,\"device\":\"%s\","
                          "\"sdot\":%s,\"layers\":%u,\"dim\":%u,\"max_seq_len\":%u,\"gpu_mb\":%.2f}",
                          s.busy ? "true" : "false", s.loading_model,
                          s.model_id, s.model_name, s.quant,
                          s.backend_mode, s.supports_cpu ? "true" : "false",
                          s.implicit_think ? "true" : "false", s.device_name,
                          s.has_sdot ? "true" : "false",
                          s.n_layers, s.dim, s.max_seq_len,
                          (double)s.gpu_mem_bytes / (1024.0 * 1024.0));
        }
        send_json_resp(cfd, 200, "OK", body, (size_t)bn);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/api/models") == 0 || strcmp(path, "/v1/models") == 0)) {
        char *json_copy = NULL;
        pthread_mutex_lock(&g_meta_lock);
        if (g_snap_models_json) json_copy = strdup(g_snap_models_json);
        pthread_mutex_unlock(&g_meta_lock);

        if (json_copy) {
            send_json_resp(cfd, 200, "OK", json_copy, strlen(json_copy));
            free(json_copy);
        } else {
            EngineSnapshot s;
            pthread_mutex_lock(&g_meta_lock);
            s = g_snap;
            pthread_mutex_unlock(&g_meta_lock);
            char body[512];
            int bn = snprintf(body, sizeof(body),
                              "{\"active_model\":\"%s\",\"models\":[{\"id\":\"%s\",\"name\":\"%s\",\"available\":true,\"active\":true}]}",
                              s.model_id, s.model_id, s.model_name);
            send_json_resp(cfd, 200, "OK", body, (size_t)bn);
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/models/select") == 0) {
        if (!engine->select_model) {
            send_json_resp(cfd, 501, "Not Implemented", "{\"error\":\"Dynamic switching disabled\"}", 38);
        } else {
            const char *body = req + hdr_bytes;
            char model_id[128] = {0};
            char backend[16] = "gpu";
            uint32_t ctx_len = 0;

            const char *v;
            if ((v = find_json_key(body, "model")) != NULL && *v == '\"') {
                const char *p = v;
                char *s = parse_json_string(&p);
                if (s) { snprintf(model_id, sizeof(model_id), "%s", s); free(s); }
            }
            if ((v = find_json_key(body, "backend")) != NULL && *v == '\"') {
                const char *p = v;
                char *s = parse_json_string(&p);
                if (s) { snprintf(backend, sizeof(backend), "%s", s); free(s); }
            }
            if ((v = find_json_key(body, "ctx")) != NULL) {
                ctx_len = (uint32_t)strtoul(v, NULL, 10);
            }

            if (!model_id[0]) {
                send_json_resp(cfd, 400, "Bad Request", "{\"error\":\"missing model\"}", 25);
            } else {
                bool want_cpu = (strcmp(backend, "cpu") == 0);
                double load_ms = 0.0;
                char err_msg[256] = {0};
                EngineInfo info;

                pthread_mutex_lock(&g_infer_lock);
                pthread_mutex_lock(&g_meta_lock);
                snprintf(g_snap.loading_model, sizeof(g_snap.loading_model), "%s", model_id);
                g_snap.busy = true;
                pthread_mutex_unlock(&g_meta_lock);

                int rc = engine->select_model(engine->impl, model_id, ctx_len, want_cpu,
                                              &load_ms, err_msg, sizeof(err_msg));
                query_info(engine, &info);
                refresh_meta_snapshot(engine);

                pthread_mutex_lock(&g_meta_lock);
                g_snap.loading_model[0] = '\0';
                g_snap.busy = false;
                pthread_mutex_unlock(&g_meta_lock);
                pthread_mutex_unlock(&g_infer_lock);

                if (rc != 0) {
                    char eesc[512], resp[640];
                    json_escape(err_msg, strlen(err_msg), eesc, sizeof(eesc));
                    int rn = snprintf(resp, sizeof(resp), "{\"ok\":false,\"error\":\"%s\"}", eesc);
                    send_json_resp(cfd, 400, "Bad Request", resp, (size_t)rn);
                } else {
                    char resp[768];
                    int rn = snprintf(resp, sizeof(resp),
                                      "{\"ok\":true,\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
                                      "\"backend\":\"%s\",\"implicit_think\":%s,\"ctx\":%u,\"load_ms\":%.1f,"
                                      "\"gpu_mb\":%.2f,\"device\":\"%s\"}",
                                      info.model_id ? info.model_id : model_id,
                                      info.model_name ? info.model_name : model_id,
                                      info.quant ? info.quant : "",
                                      info.backend_mode ? info.backend_mode : "gpu",
                                      info.implicit_think ? "true" : "false",
                                      info.max_seq_len, load_ms,
                                      (double)info.gpu_mem_bytes / (1024.0 * 1024.0),
                                      info.device_name ? info.device_name : "Vulkan");
                    send_json_resp(cfd, 200, "OK", resp, (size_t)rn);
                }
            }
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/chats") == 0) {
        pthread_mutex_lock(&g_chats_lock);
        bool ok = serve_static_file(cfd, ".mali_chats.json", "application/json; charset=utf-8");
        pthread_mutex_unlock(&g_chats_lock);
        if (!ok) {
            const char *empty = "{\"conversations\":[]}";
            send_json_resp(cfd, 200, "OK", empty, strlen(empty));
        }
    } else if (strcmp(method, "PUT") == 0 && strcmp(path, "/api/chats") == 0) {
        const char *body = req + hdr_bytes;
        size_t blen = (len > hdr_bytes) ? (len - hdr_bytes) : 0;
        if (content_length > 0 && content_length < blen) blen = content_length;
        const char *trimmed = skip_ws(body);
        if (blen == 0 || *trimmed != '{') {
            send_json_resp(cfd, 400, "Bad Request", "{\"error\":\"expected JSON object\"}", 32);
        } else {
            pthread_mutex_lock(&g_chats_lock);
            FILE *f = fopen(".mali_chats.json.tmp", "wb");
            bool wrote = false;
            if (f) {
                wrote = (fwrite(body, 1, blen, f) == blen);
                fclose(f);
                if (wrote) rename(".mali_chats.json.tmp", ".mali_chats.json");
                else remove(".mali_chats.json.tmp");
            }
            pthread_mutex_unlock(&g_chats_lock);
            if (wrote) send_json_resp(cfd, 200, "OK", "{\"saved\":true}", 14);
            else send_json_resp(cfd, 500, "Internal Server Error", "{\"error\":\"failed to save\"}", 26);
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/reset") == 0) {
        if (engine->reset_cache) {
            pthread_mutex_lock(&g_infer_lock);
            engine->reset_cache(engine->impl);
            pthread_mutex_unlock(&g_infer_lock);
        }
        send_json_resp(cfd, 200, "OK", "{\"reset\":true}\n", 15);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
        const char *body = req + hdr_bytes;
        OwnedMsg *omsgs = NULL;
        GenParams gp;
        ChatMetaReq meta;
        size_t n_msgs = parse_chat_request(body, &omsgs, &gp, &meta);

        if (n_msgs == 0) {
            send_json_resp(cfd, 400, "Bad Request", "{\"error\":\"missing messages or prompt\"}", 38);
        } else {
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n"
                "Access-Control-Allow-Origin: *\r\n\r\n";
            if (send_all(cfd, sse_hdr, strlen(sse_hdr)) == 0) {
                ChatMessage *cmsgs = (ChatMessage *)malloc(n_msgs * sizeof(ChatMessage));
                for (size_t i = 0; i < n_msgs; i++) {
                    cmsgs[i].role = omsgs[i].role;
                    cmsgs[i].content = omsgs[i].content;
                }

                SseClient client = { .fd = cfd, .broken = false };
                GenStats stats = {0};
                EngineInfo info;
                bool switch_ok = true;

                pthread_mutex_lock(&g_infer_lock);
                pthread_mutex_lock(&g_meta_lock);
                g_snap.busy = true;
                pthread_mutex_unlock(&g_meta_lock);

                query_info(engine, &info);

                /* Transparent dynamic model switch if conversation specifies a different model */
                if (engine->select_model && meta.has_model) {
                    bool need_cpu = meta.has_backend ? (strcmp(meta.backend, "cpu") == 0)
                                                     : (info.backend_mode && strcmp(info.backend_mode, "cpu") == 0);
                    uint32_t want_ctx = meta.has_ctx ? meta.ctx_len : info.max_seq_len;
                    bool diff_model = (!info.model_id || strcmp(info.model_id, meta.model_id) != 0);
                    bool diff_back  = meta.has_backend && (!info.backend_mode || strcmp(info.backend_mode, meta.backend) != 0);
                    bool diff_ctx   = meta.has_ctx && (meta.ctx_len != info.max_seq_len);

                    if (diff_model || diff_back || diff_ctx) {
                        pthread_mutex_lock(&g_meta_lock);
                        snprintf(g_snap.loading_model, sizeof(g_snap.loading_model), "%s", meta.model_id);
                        pthread_mutex_unlock(&g_meta_lock);

                        char st_ev[320];
                        int sn = snprintf(st_ev, sizeof(st_ev),
                                          "event: status\ndata: {\"phase\":\"loading_model\",\"model\":\"%s\"}\n\n",
                                          meta.model_id);
                        send_all(cfd, st_ev, (size_t)sn);

                        double load_ms = 0.0;
                        char err_msg[256] = {0};
                        int src = engine->select_model(engine->impl, meta.model_id, want_ctx, need_cpu,
                                                       &load_ms, err_msg, sizeof(err_msg));
                        refresh_meta_snapshot(engine);
                        pthread_mutex_lock(&g_meta_lock);
                        g_snap.loading_model[0] = '\0';
                        pthread_mutex_unlock(&g_meta_lock);

                        if (src != 0) {
                            char eesc[512], err_ev[640];
                            json_escape(err_msg, strlen(err_msg), eesc, sizeof(eesc));
                            int en = snprintf(err_ev, sizeof(err_ev),
                                              "event: error\ndata: {\"error\":\"%s\"}\n\n", eesc);
                            send_all(cfd, err_ev, (size_t)en);
                            switch_ok = false;
                        } else {
                            query_info(engine, &info);
                            sn = snprintf(st_ev, sizeof(st_ev),
                                          "event: status\ndata: {\"phase\":\"model_ready\",\"model\":\"%s\","
                                          "\"model_name\":\"%s\",\"load_ms\":%.1f,\"gpu_mb\":%.2f}\n\n",
                                          info.model_id ? info.model_id : "",
                                          info.model_name ? info.model_name : "",
                                          load_ms, (double)info.gpu_mem_bytes / (1024.0 * 1024.0));
                            send_all(cfd, st_ev, (size_t)sn);
                        }
                    }
                }

                if (switch_ok) {
                    /* Sensible per-model sampling defaults if client omitted them */
                    if (info.implicit_think) {
                        if (!meta.user_set_temp) gp.temperature = 1.0f;
                        if (!meta.user_set_topk) gp.top_k = 0u;
                    }
                    if (gp.max_tokens > info.max_seq_len) gp.max_tokens = info.max_seq_len;

                    char meta_ev[512];
                    int mn = snprintf(meta_ev, sizeof(meta_ev),
                                      "event: meta\ndata: {\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
                                      "\"backend\":\"%s\",\"implicit_think\":%s,\"think\":%s,\"ctx\":%u,\"gpu_mb\":%.2f}\n\n",
                                      info.model_id ? info.model_id : "",
                                      info.model_name ? info.model_name : "",
                                      info.quant ? info.quant : "",
                                      info.backend_mode ? info.backend_mode : "gpu",
                                      info.implicit_think ? "true" : "false",
                                      gp.enable_thinking ? "true" : "false",
                                      info.max_seq_len,
                                      (double)info.gpu_mem_bytes / (1024.0 * 1024.0));
                    if (send_all(cfd, meta_ev, (size_t)mn) != 0) client.broken = true;

                    if (!client.broken) {
                        engine->generate_chat(engine->impl, cmsgs, n_msgs, &gp,
                                              sse_on_prefill, sse_on_token, &client, &stats);
                    }
                    query_info(engine, &info);
                    if (info.is_moe && engine->get_moe_stats) {
                        double h = 0.0, cm = 0.0;
                        engine->get_moe_stats(engine->impl, &h, &cm);
                        pthread_mutex_lock(&g_meta_lock);
                        g_snap.moe_hit_rate = h;
                        g_snap.moe_cache_mb = cm;
                        pthread_mutex_unlock(&g_meta_lock);
                    }
                }

                pthread_mutex_lock(&g_meta_lock);
                g_snap.busy = false;
                pthread_mutex_unlock(&g_meta_lock);
                pthread_mutex_unlock(&g_infer_lock);

                sse_flush_utf8(&client);

                if (switch_ok && !client.broken) {
                    char done_ev[512];
                    int dn = snprintf(done_ev, sizeof(done_ev),
                                      "event: done\ndata: {\"model_id\":\"%s\",\"model\":\"%s\","
                                      "\"prompt_tokens\":%u,\"kv_reused\":%u,\"gen_tokens\":%u,"
                                      "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                                      "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"gpu_mb\":%.2f}\n\n",
                                      info.model_id ? info.model_id : "",
                                      info.model_name ? info.model_name : "",
                                      stats.prompt_tokens, stats.kv_reused_tokens, stats.gen_tokens,
                                      stats.prefill_ms, stats.decode_ms,
                                      stats.prefill_tok_s, stats.decode_tok_s,
                                      (double)info.gpu_mem_bytes / (1024.0 * 1024.0));
                    send_all(cfd, done_ev, (size_t)dn);
                }
                free(cmsgs);
            }
            for (size_t i = 0; i < n_msgs; i++) {
                free(omsgs[i].role);
                free(omsgs[i].content);
            }
            free(omsgs);
        }
    } else {
        send_json_resp(cfd, 404, "Not Found", "{\"error\":\"Not Found\"}", 21);
    }

    free(req);
}

typedef struct {
    const ServerEngine *engine;
    int                 cfd;
} ClientArg;

static void *client_thread(void *arg) {
    ClientArg *ca = (ClientArg *)arg;
    handle_client(ca->engine, ca->cfd);
    close(ca->cfd);
    free(ca);
    return NULL;
}

int server_run(const ServerEngine *engine, const char *host, uint16_t port) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    g_stop_server = 0;

    detect_web_root();
    memset(&g_snap, 0, sizeof(g_snap));
    refresh_meta_snapshot(engine);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("[server] socket"); return -1; }

    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[server] invalid bind host '%s'\n", host);
        close(sfd);
        return -1;
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("[server] bind");
        close(sfd);
        return -1;
    }
    if (listen(sfd, 32) != 0) {
        perror("[server] listen");
        close(sfd);
        return -1;
    }

    fprintf(stderr, "[server] listening on http://%s:%u  (Ctrl+C to stop)\n", host, port);

    while (!g_stop_server) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(sfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("[server] accept");
            break;
        }
        ClientArg *ca = (ClientArg *)malloc(sizeof(ClientArg));
        if (!ca) { close(cfd); continue; }
        ca->engine = engine;
        ca->cfd    = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            handle_client(engine, cfd);
            close(cfd);
            free(ca);
        }
    }

    fprintf(stderr, "\n[server] shutting down cleanly...\n");
    close(sfd);
    /* Wait briefly for any active inference lock to finish cleanly */
    pthread_mutex_lock(&g_infer_lock);
    pthread_mutex_unlock(&g_infer_lock);
    pthread_mutex_lock(&g_meta_lock);
    free(g_snap_models_json);
    g_snap_models_json = NULL;
    pthread_mutex_unlock(&g_meta_lock);
    return 0;
}
