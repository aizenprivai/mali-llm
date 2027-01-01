#define _POSIX_C_SOURCE 200809L
/*
 * mali_llm_jni.c — Native C11 JNI Bridge for mali-llm Android App
 *
 * Bridges Kotlin (com.malillm.core.inference.NativeBridge) directly to the
 * bare-metal C11 + Vulkan 1.3 ModelManager (Qwen3 v1, Qwen4 v2, MiniCPM5 v3).
 *
 * Threading & Safety:
 *  - Strictly ONE model loaded in RAM/GPU at a time via ModelManager.
 *  - session->lock serializes Vulkan compute & model switches.
 *  - session->abort_flag is an atomic flag allowing instant lock-free cancellation.
 *  - UTF-8 codepoint boundary buffering prevents split multi-byte characters
 *    from ever causing invalid Modified-UTF-8 in JNI NewStringUTF().
 *  - Thread-safe diagnostic ring buffer captures real Vulkan/model lifecycle logs.
 */

#include <jni.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "mali-llm-jni", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "mali-llm-jni", __VA_ARGS__)
#else
#define LOGI(...) fprintf(stderr, "[mali-llm-jni] " __VA_ARGS__)
#define LOGE(...) fprintf(stderr, "[mali-llm-jni:ERR] " __VA_ARGS__)
#endif

#include "../src/model_manager.h"
#include "../src/server.h"
#include "../src/vk_ctx.h"

#define MALI_LOG_RING_CAP 128
#define MALI_LOG_LINE_CAP 256

typedef struct {
    int64_t ts_ms;
    char    level[8];
    char    msg[MALI_LOG_LINE_CAP];
} MaliLogEntry;

typedef struct {
    VkCtx           vk;
    bool            has_vk;
    char            vk_error[256];
    ModelManager    mgr;
    ServerEngine    eng;
    char            models_dir[512];
    pthread_mutex_t lock;
    pthread_mutex_t log_lock;
    MaliLogEntry    logs[MALI_LOG_RING_CAP];
    size_t          log_head;
    size_t          log_count;
    atomic_bool     abort_flag;
} MaliJniSession;

static int64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static void sess_log(MaliJniSession *s, const char *level, const char *fmt, ...) {
    char buf[MALI_LOG_LINE_CAP];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    if (strcmp(level, "ERROR") == 0) LOGE("%s", buf);
    else LOGI("%s", buf);

    if (!s) return;
    pthread_mutex_lock(&s->log_lock);
    MaliLogEntry *e = &s->logs[s->log_head];
    e->ts_ms = now_epoch_ms();
    snprintf(e->level, sizeof(e->level), "%s", level);
    snprintf(e->msg, sizeof(e->msg), "%s", buf);
    s->log_head = (s->log_head + 1u) % MALI_LOG_RING_CAP;
    if (s->log_count < MALI_LOG_RING_CAP) s->log_count++;
    pthread_mutex_unlock(&s->log_lock);
}

static size_t jni_utf8_complete_len(const uint8_t *buf, size_t len) {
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

/* Convert standard UTF-8 bytes to jstring safely via java.lang.String(byte[], "UTF-8")
 * so 4-byte emojis (U+10000+) NEVER trip ART's CheckJNI Modified-UTF-8 rejection! */
static jstring utf8_to_jstring(JNIEnv *env, const char *bytes, size_t len) {
    if (!bytes || len == 0) return (*env)->NewStringUTF(env, "");
    jbyteArray arr = (*env)->NewByteArray(env, (jsize)len);
    if (!arr) return (*env)->NewStringUTF(env, "");
    (*env)->SetByteArrayRegion(env, arr, 0, (jsize)len, (const jbyte *)bytes);

    jclass str_cls = (*env)->FindClass(env, "java/lang/String");
    jmethodID ctor = (*env)->GetMethodID(env, str_cls, "<init>", "([BLjava/lang/String;)V");
    jstring charset = (*env)->NewStringUTF(env, "UTF-8");
    jstring result = (jstring)(*env)->NewObject(env, str_cls, ctor, arr, charset);

    (*env)->DeleteLocalRef(env, charset);
    (*env)->DeleteLocalRef(env, str_cls);
    (*env)->DeleteLocalRef(env, arr);
    return result ? result : (*env)->NewStringUTF(env, "");
}

static size_t json_esc(const char *src, char *dst, size_t cap) {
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

static uint64_t compute_active_kv_bytes(const ModelManager *mgr) {
    if (!mgr || mgr->active_ver == 0 || mgr->active_ctx == 0) return 0;
    if (mgr->active_ver == 1u) {
        const Qwen3Config *c = &mgr->q3.cfg;
        return 2ULL * c->n_layers * mgr->active_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t);
    } else if (mgr->active_ver == 3u) {
        const MaliV3Header *h = &mgr->mc5.cfg.hdr;
        return 2ULL * h->n_layers * mgr->active_ctx * h->n_kv_heads * h->head_dim * sizeof(uint16_t);
    } else if (mgr->active_ver == 2u) {
        const MaliV2Header *h = &mgr->q4.cfg.hdr;
        uint32_t qsa_layers = h->n_layers / 4u;
        return 2ULL * qsa_layers * mgr->active_ctx * h->qsa_kv_heads * h->qsa_head_dim * sizeof(uint16_t);
    }
    return 0;
}

typedef struct {
    JNIEnv         *env;
    jobject         cb_obj;
    jmethodID       on_prefill_mid;
    jmethodID       on_token_mid;
    MaliJniSession *sess;
    uint8_t         utf8_pend[8];
    size_t          utf8_len;
    uint32_t        last_id;
    double          last_tok_s;
    uint32_t        last_gen;
} JniStreamCtx;

static void jni_on_prefill(uint32_t prompt_tokens, double prefill_ms,
                           double prefill_tok_s, void *ud) {
    JniStreamCtx *sc = (JniStreamCtx *)ud;
    if (!sc || !sc->cb_obj || !sc->on_prefill_mid) return;
    (*sc->env)->CallVoidMethod(sc->env, sc->cb_obj, sc->on_prefill_mid,
                               (jint)prompt_tokens, (jdouble)prefill_ms, (jdouble)prefill_tok_s);
    if ((*sc->env)->ExceptionCheck(sc->env)) {
        (*sc->env)->ExceptionClear(sc->env);
    }
}

static bool jni_emit_piece(JniStreamCtx *sc, const char *txt, size_t len,
                           uint32_t token_id, double decode_tok_s, uint32_t gen_tokens) {
    if (atomic_load(&sc->sess->abort_flag)) return false;
    if (!sc->cb_obj || !sc->on_token_mid) return true;

    jstring jpiece = utf8_to_jstring(sc->env, txt, len);
    jboolean cont = (*sc->env)->CallBooleanMethod(
        sc->env, sc->cb_obj, sc->on_token_mid,
        jpiece, (jint)token_id, (jdouble)decode_tok_s, (jint)gen_tokens);
    (*sc->env)->DeleteLocalRef(sc->env, jpiece);

    if ((*sc->env)->ExceptionCheck(sc->env)) {
        (*sc->env)->ExceptionClear(sc->env);
        return false;
    }
    return cont == JNI_TRUE;
}

static bool jni_on_token(const char *piece, size_t piece_len, uint32_t token_id,
                         double decode_tok_s, uint32_t gen_tokens, void *ud) {
    JniStreamCtx *sc = (JniStreamCtx *)ud;
    if (!sc || atomic_load(&sc->sess->abort_flag)) return false;

    sc->last_id    = token_id;
    sc->last_tok_s = decode_tok_s;
    sc->last_gen   = gen_tokens;

    uint8_t stack_buf[512];
    size_t total = sc->utf8_len + piece_len;
    uint8_t *comb = (total <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total);
    if (!comb) return false;

    if (sc->utf8_len > 0) memcpy(comb, sc->utf8_pend, sc->utf8_len);
    if (piece_len > 0)    memcpy(comb + sc->utf8_len, piece, piece_len);

    size_t emit_len = jni_utf8_complete_len(comb, total);
    size_t rem      = total - emit_len;
    if (rem > sizeof(sc->utf8_pend)) { emit_len = total; rem = 0; }
    if (rem > 0) memcpy(sc->utf8_pend, comb + emit_len, rem);
    sc->utf8_len = rem;

    bool ok = true;
    if (emit_len > 0) {
        ok = jni_emit_piece(sc, (const char *)comb, emit_len, token_id, decode_tok_s, gen_tokens);
    }
    if (comb != stack_buf) free(comb);
    return ok && !atomic_load(&sc->sess->abort_flag);
}

static void jni_flush_utf8(JniStreamCtx *sc) {
    if (sc && sc->utf8_len > 0 && !atomic_load(&sc->sess->abort_flag)) {
        jni_emit_piece(sc, (const char *)sc->utf8_pend, sc->utf8_len,
                       sc->last_id, sc->last_tok_s, sc->last_gen);
        sc->utf8_len = 0;
    }
}

/* ==================== JNI Exported Methods ==================== */

JNIEXPORT jlong JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeInit(
    JNIEnv *env, jclass cls, jstring j_shader_dir, jstring j_models_dir) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)calloc(1, sizeof(MaliJniSession));
    if (!s) return 0;

    pthread_mutex_init(&s->lock, NULL);
    pthread_mutex_init(&s->log_lock, NULL);
    atomic_init(&s->abort_flag, false);

    const char *shader_dir = j_shader_dir ? (*env)->GetStringUTFChars(env, j_shader_dir, NULL) : "shaders";
    const char *models_dir = j_models_dir ? (*env)->GetStringUTFChars(env, j_models_dir, NULL) : "";

    if (models_dir && models_dir[0]) {
        snprintf(s->models_dir, sizeof(s->models_dir), "%s", models_dir);
    }

    if (vk_ctx_init(&s->vk, 4096, 16384) == 0) {
        s->has_vk = true;
        s->vk_error[0] = '\0';
        sess_log(s, "INFO", "Vulkan 1.3 ready: %s (subgroup=%u, fp16=%d, sdot=%d)",
                 s->vk.device_name, s->vk.subgroup_size,
                 s->vk.has_fp16 ? 1 : 0, s->vk.has_int_dot ? 1 : 0);
    } else {
        s->has_vk = false;
        snprintf(s->vk_error, sizeof(s->vk_error),
                 "Vulkan 1.3 device initialization failed; fallback to ARM64 CPU mode");
        sess_log(s, "ERROR", "%s", s->vk_error);
    }

    model_mgr_init(&s->mgr, s->has_vk ? &s->vk : NULL, shader_dir, 3200u, NULL, false);
    model_mgr_scan(&s->mgr, NULL, NULL);
    if (s->models_dir[0]) {
        model_mgr_scan_extra_dir(&s->mgr, s->models_dir);
    }
    model_mgr_bind_server(&s->mgr, &s->eng);
    sess_log(s, "INFO", "ModelManager initialized (%zu model entries discovered, shaders=%s)",
             s->mgr.num_models, shader_dir);

    if (j_shader_dir) (*env)->ReleaseStringUTFChars(env, j_shader_dir, shader_dir);
    if (j_models_dir) (*env)->ReleaseStringUTFChars(env, j_models_dir, models_dir);
    return (jlong)(uintptr_t)s;
}

JNIEXPORT void JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeDestroy(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return;
    atomic_store(&s->abort_flag, true);
    pthread_mutex_lock(&s->lock);
    model_mgr_destroy(&s->mgr);
    if (s->has_vk) {
        vk_ctx_destroy(&s->vk);
        s->has_vk = false;
    }
    pthread_mutex_unlock(&s->lock);
    pthread_mutex_destroy(&s->lock);
    pthread_mutex_destroy(&s->log_lock);
    free(s);
}

JNIEXPORT void JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeRescan(
    JNIEnv *env, jclass cls, jlong handle, jstring j_extra_dir) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return;
    const char *extra = j_extra_dir ? (*env)->GetStringUTFChars(env, j_extra_dir, NULL) : NULL;

    pthread_mutex_lock(&s->lock);
    model_mgr_scan(&s->mgr, NULL, NULL);
    if (s->models_dir[0]) model_mgr_scan_extra_dir(&s->mgr, s->models_dir);
    if (extra && extra[0]) {
        snprintf(s->models_dir, sizeof(s->models_dir), "%s", extra);
        model_mgr_scan_extra_dir(&s->mgr, extra);
    }
    size_t count = s->mgr.num_models;
    pthread_mutex_unlock(&s->lock);

    sess_log(s, "INFO", "Rescanned models directory (%zu catalog entries)", count);
    if (j_extra_dir && extra) (*env)->ReleaseStringUTFChars(env, j_extra_dir, extra);
}

JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeListModelsJson(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return (*env)->NewStringUTF(env, "{\"active_model\":\"\",\"models\":[]}");

    pthread_mutex_lock(&s->lock);
    char *json = s->eng.list_models_json ? s->eng.list_models_json(s->eng.impl) : NULL;
    pthread_mutex_unlock(&s->lock);

    if (!json) return (*env)->NewStringUTF(env, "{\"active_model\":\"\",\"models\":[]}");
    jstring out = utf8_to_jstring(env, json, strlen(json));
    free(json);
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeGetHealthJson(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return (*env)->NewStringUTF(env, "{\"status\":\"uninitialized\",\"vulkan_ok\":false}");

    EngineInfo info;
    uint64_t kv_bytes = 0;
    size_t kv_used = 0;
    uint32_t subgroup = 0;
    bool has_fp16 = false;

    pthread_mutex_lock(&s->lock);
    s->eng.get_info(s->eng.impl, &info);
    kv_bytes = compute_active_kv_bytes(&s->mgr);
    kv_used  = s->mgr.kv_len;
    if (s->has_vk) {
        subgroup = s->vk.subgroup_size;
        has_fp16 = s->vk.has_fp16;
    }
    pthread_mutex_unlock(&s->lock);

    char dev_esc[256], err_esc[512];
    json_esc(info.device_name ? info.device_name : "ARM64 CPU", dev_esc, sizeof(dev_esc));
    json_esc(s->vk_error, err_esc, sizeof(err_esc));

    char buf[1536];
    int n = snprintf(
        buf, sizeof(buf),
        "{\"status\":\"ok\",\"vulkan_ok\":%s,\"vulkan_error\":\"%s\","
        "\"subgroup_size\":%u,\"has_fp16\":%s,"
        "\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
        "\"backend\":\"%s\",\"supports_cpu\":%s,\"implicit_think\":%s,"
        "\"device\":\"%s\",\"sdot\":%s,\"layers\":%u,\"dim\":%u,"
        "\"max_seq_len\":%u,\"kv_used_tokens\":%zu,\"kv_cache_mb\":%.2f,\"gpu_mb\":%.2f}",
        s->has_vk ? "true" : "false",
        err_esc,
        subgroup,
        has_fp16 ? "true" : "false",
        info.model_id ? info.model_id : "",
        info.model_name ? info.model_name : "none",
        info.quant ? info.quant : "",
        info.backend_mode ? info.backend_mode : "gpu",
        info.supports_cpu ? "true" : "false",
        info.implicit_think ? "true" : "false",
        dev_esc,
        info.has_sdot ? "true" : "false",
        info.n_layers, info.dim,
        info.max_seq_len, kv_used,
        (double)kv_bytes / (1024.0 * 1024.0),
        (double)info.gpu_mem_bytes / (1024.0 * 1024.0));
    return utf8_to_jstring(env, buf, n > 0 ? (size_t)n : 0);
}

JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeSelectModel(
    JNIEnv *env, jclass cls, jlong handle,
    jstring j_model_id_or_path, jstring j_tok_path, jint ctx_len, jboolean use_cpu) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Engine not initialized\"}");

    const char *target = j_model_id_or_path ? (*env)->GetStringUTFChars(env, j_model_id_or_path, NULL) : "";
    const char *tok_p  = j_tok_path ? (*env)->GetStringUTFChars(env, j_tok_path, NULL) : NULL;

    double load_ms = 0.0;
    char err_msg[256] = {0};
    EngineInfo info;
    uint64_t kv_bytes = 0;

    pthread_mutex_lock(&s->lock);
    if (target && target[0] && strchr(target, '/') != NULL) {
        model_mgr_register_file(&s->mgr, target, tok_p);
    }
    int rc = s->eng.select_model(s->eng.impl, target, (uint32_t)(ctx_len > 0 ? ctx_len : 4096),
                                 use_cpu == JNI_TRUE, &load_ms, err_msg, sizeof(err_msg));
    s->eng.get_info(s->eng.impl, &info);
    kv_bytes = compute_active_kv_bytes(&s->mgr);
    pthread_mutex_unlock(&s->lock);

    if (rc == 0) {
        sess_log(s, "INFO", "Loaded '%s' (%s, %s, ctx=%u) in %.1f ms (GPU=%.1f MB, KV=%.1f MB)",
                 info.model_name ? info.model_name : target,
                 info.quant ? info.quant : "",
                 info.backend_mode ? info.backend_mode : "gpu",
                 info.max_seq_len, load_ms,
                 (double)info.gpu_mem_bytes / (1024.0 * 1024.0),
                 (double)kv_bytes / (1024.0 * 1024.0));
    } else {
        sess_log(s, "ERROR", "Failed to load '%s': %s", target, err_msg);
    }

    if (j_model_id_or_path) (*env)->ReleaseStringUTFChars(env, j_model_id_or_path, target);
    if (j_tok_path && tok_p) (*env)->ReleaseStringUTFChars(env, j_tok_path, tok_p);

    char out[768];
    int n;
    if (rc != 0) {
        char eesc[512];
        json_esc(err_msg, eesc, sizeof(eesc));
        n = snprintf(out, sizeof(out), "{\"ok\":false,\"error\":\"%s\"}", eesc);
    } else {
        char desc[256];
        json_esc(info.device_name ? info.device_name : "Vulkan", desc, sizeof(desc));
        n = snprintf(
            out, sizeof(out),
            "{\"ok\":true,\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
            "\"backend\":\"%s\",\"implicit_think\":%s,\"ctx\":%u,\"load_ms\":%.1f,"
            "\"gpu_mb\":%.2f,\"kv_cache_mb\":%.2f,\"device\":\"%s\"}",
            info.model_id ? info.model_id : "",
            info.model_name ? info.model_name : "",
            info.quant ? info.quant : "",
            info.backend_mode ? info.backend_mode : "gpu",
            info.implicit_think ? "true" : "false",
            info.max_seq_len, load_ms,
            (double)info.gpu_mem_bytes / (1024.0 * 1024.0),
            (double)kv_bytes / (1024.0 * 1024.0),
            desc);
    }
    return utf8_to_jstring(env, out, n > 0 ? (size_t)n : 0);
}

JNIEXPORT void JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeUnloadModel(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return;
    atomic_store(&s->abort_flag, true);
    pthread_mutex_lock(&s->lock);
    model_mgr_unload(&s->mgr);
    pthread_mutex_unlock(&s->lock);
    sess_log(s, "INFO", "Unloaded active model and released Vulkan buffers");
}

JNIEXPORT void JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeResetCache(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return;
    pthread_mutex_lock(&s->lock);
    if (s->eng.reset_cache) s->eng.reset_cache(s->eng.impl);
    pthread_mutex_unlock(&s->lock);
    sess_log(s, "INFO", "Reset KV / recurrent prefix cache");
}

JNIEXPORT void JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeAbort(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return;
    atomic_store(&s->abort_flag, true);
}

JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeGenerateChat(
    JNIEnv *env, jclass cls, jlong handle,
    jobjectArray j_roles, jobjectArray j_contents,
    jfloat temperature, jfloat top_p, jint top_k,
    jfloat min_p, jfloat presence_penalty, jfloat repeat_penalty,
    jint max_tokens, jboolean enable_thinking, jlong seed,
    jobject j_callback) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s || !j_roles || !j_contents) {
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Invalid arguments\"}");
    }

    jsize n_msgs = (*env)->GetArrayLength(env, j_roles);
    jsize n_cnt  = (*env)->GetArrayLength(env, j_contents);
    if (n_msgs <= 0 || n_msgs != n_cnt) {
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Empty or mismatched messages\"}");
    }

    ChatMessage *msgs = (ChatMessage *)calloc((size_t)n_msgs, sizeof(ChatMessage));
    jstring *j_r = (jstring *)calloc((size_t)n_msgs, sizeof(jstring));
    jstring *j_c = (jstring *)calloc((size_t)n_msgs, sizeof(jstring));
    if (!msgs || !j_r || !j_c) {
        free(msgs); free(j_r); free(j_c);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"OOM\"}");
    }

    for (jsize i = 0; i < n_msgs; i++) {
        j_r[i] = (jstring)(*env)->GetObjectArrayElement(env, j_roles, i);
        j_c[i] = (jstring)(*env)->GetObjectArrayElement(env, j_contents, i);
        msgs[i].role    = j_r[i] ? (*env)->GetStringUTFChars(env, j_r[i], NULL) : "user";
        msgs[i].content = j_c[i] ? (*env)->GetStringUTFChars(env, j_c[i], NULL) : "";
    }

    JniStreamCtx sc;
    memset(&sc, 0, sizeof(sc));
    sc.env    = env;
    sc.cb_obj = j_callback;
    sc.sess   = s;
    if (j_callback) {
        jclass cb_cls = (*env)->GetObjectClass(env, j_callback);
        sc.on_prefill_mid = (*env)->GetMethodID(env, cb_cls, "onPrefill", "(IDD)V");
        sc.on_token_mid   = (*env)->GetMethodID(env, cb_cls, "onToken", "(Ljava/lang/String;IDI)Z");
        (*env)->DeleteLocalRef(env, cb_cls);
    }

    GenParams gp = {
        .temperature      = (float)temperature,
        .top_p            = (float)top_p,
        .top_k            = (uint32_t)(top_k > 0 ? top_k : 0),
        .min_p            = (float)min_p,
        .presence_penalty = (float)presence_penalty,
        .repeat_penalty   = (float)repeat_penalty,
        .max_tokens       = (uint32_t)(max_tokens > 0 ? max_tokens : 512),
        .enable_thinking  = (enable_thinking == JNI_TRUE),
        .seed             = (seed > 0) ? (uint64_t)seed : 0ULL
    };

    GenStats stats;
    memset(&stats, 0, sizeof(stats));
    EngineInfo info;
    memset(&info, 0, sizeof(info));

    atomic_store(&s->abort_flag, false);
    pthread_mutex_lock(&s->lock);
    int rc = s->eng.generate_chat(s->eng.impl, msgs, (size_t)n_msgs, &gp,
                                  jni_on_prefill, jni_on_token, &sc, &stats);
    s->eng.get_info(s->eng.impl, &info);
    pthread_mutex_unlock(&s->lock);

    jni_flush_utf8(&sc);

    for (jsize i = 0; i < n_msgs; i++) {
        if (j_r[i]) { (*env)->ReleaseStringUTFChars(env, j_r[i], msgs[i].role); (*env)->DeleteLocalRef(env, j_r[i]); }
        if (j_c[i]) { (*env)->ReleaseStringUTFChars(env, j_c[i], msgs[i].content); (*env)->DeleteLocalRef(env, j_c[i]); }
    }
    free(msgs); free(j_r); free(j_c);

    if (rc == 0) {
        sess_log(s, "INFO", "Chat done (%s): prompt=%u (kv_reused=%u) %.1f tok/s | gen=%u %.1f tok/s",
                 info.model_name ? info.model_name : "",
                 stats.prompt_tokens, stats.kv_reused_tokens, stats.prefill_tok_s,
                 stats.gen_tokens, stats.decode_tok_s);
    } else {
        sess_log(s, "ERROR", "Chat generation failed (rc=%d)", rc);
    }

    char out[768];
    int n;
    if (rc != 0) {
        n = snprintf(out, sizeof(out), "{\"ok\":false,\"error\":\"No active model loaded or inference failed\"}");
    } else {
        n = snprintf(
            out, sizeof(out),
            "{\"ok\":true,\"aborted\":%s,\"model_id\":\"%s\",\"model\":\"%s\","
            "\"prompt_tokens\":%u,\"kv_reused\":%u,\"gen_tokens\":%u,"
            "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
            "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"gpu_mb\":%.2f}",
            atomic_load(&s->abort_flag) ? "true" : "false",
            info.model_id ? info.model_id : "",
            info.model_name ? info.model_name : "",
            stats.prompt_tokens, stats.kv_reused_tokens, stats.gen_tokens,
            stats.prefill_ms, stats.decode_ms,
            stats.prefill_tok_s, stats.decode_tok_s,
            (double)info.gpu_mem_bytes / (1024.0 * 1024.0));
    }
    return utf8_to_jstring(env, out, n > 0 ? (size_t)n : 0);
}

JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeRunBenchmark(
    JNIEnv *env, jclass cls, jlong handle, jstring j_prompt, jint gen_tokens) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Engine not initialized\"}");

    const char *prompt = j_prompt ? (*env)->GetStringUTFChars(env, j_prompt, NULL)
                                  : "Explain how Vulkan compute subgroups accelerate quantized matrix-vector multiplication on ARM Mali GPUs.";
    ChatMessage msg = { .role = "user", .content = prompt };
    GenParams gp = {
        .temperature      = 0.0f,
        .top_p            = 1.0f,
        .top_k            = 1u,
        .min_p            = 0.0f,
        .presence_penalty = 0.0f,
        .repeat_penalty   = 1.0f,
        .max_tokens       = (uint32_t)(gen_tokens > 0 ? gen_tokens : 64),
        .enable_thinking  = false,
        .seed             = 42ULL
    };

    GenStats stats;
    memset(&stats, 0, sizeof(stats));
    EngineInfo info;
    memset(&info, 0, sizeof(info));
    uint64_t kv_bytes = 0;

    atomic_store(&s->abort_flag, false);
    pthread_mutex_lock(&s->lock);
    if (s->eng.reset_cache) s->eng.reset_cache(s->eng.impl);
    int rc = s->eng.generate_chat(s->eng.impl, &msg, 1, &gp, NULL, NULL, NULL, &stats);
    if (s->eng.reset_cache) s->eng.reset_cache(s->eng.impl);
    s->eng.get_info(s->eng.impl, &info);
    kv_bytes = compute_active_kv_bytes(&s->mgr);
    pthread_mutex_unlock(&s->lock);

    if (j_prompt) (*env)->ReleaseStringUTFChars(env, j_prompt, prompt);

    if (rc == 0) {
        sess_log(s, "INFO", "Benchmark [%s]: prefill=%.1f tok/s (%u tok) | decode=%.1f tok/s (%u tok)",
                 info.model_name ? info.model_name : "",
                 stats.prefill_tok_s, stats.prompt_tokens,
                 stats.decode_tok_s, stats.gen_tokens);
    }

    char out[768];
    int n;
    if (rc != 0) {
        n = snprintf(out, sizeof(out), "{\"ok\":false,\"error\":\"Load a local model before running benchmark\"}");
    } else {
        char dev_esc[256];
        json_esc(info.device_name ? info.device_name : "Vulkan", dev_esc, sizeof(dev_esc));
        n = snprintf(
            out, sizeof(out),
            "{\"ok\":true,\"model_id\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
            "\"backend\":\"%s\",\"device\":\"%s\",\"prompt_tokens\":%u,\"gen_tokens\":%u,"
            "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"prefill_tok_s\":%.2f,"
            "\"decode_tok_s\":%.2f,\"gpu_mb\":%.2f,\"kv_cache_mb\":%.2f}",
            info.model_id ? info.model_id : "",
            info.model_name ? info.model_name : "",
            info.quant ? info.quant : "",
            info.backend_mode ? info.backend_mode : "gpu",
            dev_esc,
            stats.prompt_tokens, stats.gen_tokens,
            stats.prefill_ms, stats.decode_ms,
            stats.prefill_tok_s, stats.decode_tok_s,
            (double)info.gpu_mem_bytes / (1024.0 * 1024.0),
            (double)kv_bytes / (1024.0 * 1024.0));
    }
    return utf8_to_jstring(env, out, n > 0 ? (size_t)n : 0);
}

/* Tokenizer Explorer: encodes input text with active loaded tokenizer and returns piece breakdown. */
JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeTokenize(
    JNIEnv *env, jclass cls, jlong handle, jstring j_text) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s || !j_text) {
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Invalid arguments\"}");
    }
    const char *text = (*env)->GetStringUTFChars(env, j_text, NULL);
    size_t text_len = strlen(text);

    pthread_mutex_lock(&s->lock);
    if (!s->mgr.tok_loaded) {
        pthread_mutex_unlock(&s->lock);
        (*env)->ReleaseStringUTFChars(env, j_text, text);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"Load a model first to inspect its tokenizer\"}");
    }

    const size_t max_ids = 2048;
    uint32_t *ids = (uint32_t *)malloc(max_ids * sizeof(uint32_t));
    if (!ids) {
        pthread_mutex_unlock(&s->lock);
        (*env)->ReleaseStringUTFChars(env, j_text, text);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"OOM\"}");
    }

    int count = tok_encode(&s->mgr.tok, text, text_len, ids, max_ids);
    if (count < 0) count = 0;

    size_t cap = 512u + (size_t)count * 160u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        free(ids);
        pthread_mutex_unlock(&s->lock);
        (*env)->ReleaseStringUTFChars(env, j_text, text);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"OOM\"}");
    }

    size_t w = (size_t)snprintf(buf, cap,
        "{\"ok\":true,\"vocab_size\":%u,\"chat_mode\":%u,\"count\":%d,\"tokens\":[",
        s->mgr.tok.vocab_size, s->mgr.tok.chat_mode, count);

    for (int i = 0; i < count; i++) {
        size_t plen = 0;
        const char *piece = tok_decode_piece(&s->mgr.tok, ids[i], &plen);
        char raw[256];
        size_t copy_len = plen < sizeof(raw) - 1 ? plen : sizeof(raw) - 1;
        if (piece && copy_len > 0) memcpy(raw, piece, copy_len);
        raw[copy_len] = '\0';

        char esc[512];
        json_esc(raw, esc, sizeof(esc));
        if (w + 640 < cap) {
            w += (size_t)snprintf(buf + w, cap - w, "%s{\"id\":%u,\"text\":\"%s\",\"bytes\":%zu}",
                                  (i > 0) ? "," : "", ids[i], esc, plen);
        }
    }
    w += (size_t)snprintf(buf + w, cap - w, "]}");

    pthread_mutex_unlock(&s->lock);
    (*env)->ReleaseStringUTFChars(env, j_text, text);
    free(ids);

    jstring out = utf8_to_jstring(env, buf, w);
    free(buf);
    return out;
}

/* Return diagnostic ring buffer logs as JSON array. */
JNIEXPORT jstring JNICALL
Java_com_malillm_core_inference_NativeBridge_nativeGetLogsJson(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    MaliJniSession *s = (MaliJniSession *)(uintptr_t)handle;
    if (!s) return (*env)->NewStringUTF(env, "[]");

    pthread_mutex_lock(&s->log_lock);
    size_t count = s->log_count;
    size_t cap = 128u + count * 384u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        pthread_mutex_unlock(&s->log_lock);
        return (*env)->NewStringUTF(env, "[]");
    }

    size_t w = (size_t)snprintf(buf, cap, "[");
    size_t start = (s->log_count < MALI_LOG_RING_CAP) ? 0u : s->log_head;
    for (size_t i = 0; i < count; i++) {
        const MaliLogEntry *e = &s->logs[(start + i) % MALI_LOG_RING_CAP];
        char mesc[MALI_LOG_LINE_CAP * 2];
        json_esc(e->msg, mesc, sizeof(mesc));
        if (w + sizeof(mesc) + 64 < cap) {
            w += (size_t)snprintf(buf + w, cap - w,
                "%s{\"ts\":%lld,\"level\":\"%s\",\"msg\":\"%s\"}",
                (i > 0) ? "," : "", (long long)e->ts_ms, e->level, mesc);
        }
    }
    w += (size_t)snprintf(buf + w, cap - w, "]");
    pthread_mutex_unlock(&s->log_lock);

    jstring out = utf8_to_jstring(env, buf, w);
    free(buf);
    return out;
}
