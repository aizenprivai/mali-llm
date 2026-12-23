#include "sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float    prob;
    uint32_t id;
} ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->prob;
    float pb = ((const ProbIdx *)b)->prob;
    if (pb > pa) return 1;
    if (pb < pa) return -1;
    return 0;
}

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rng_f32(uint64_t *state) {
    return (float)((xorshift64(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

void sampler_init(Sampler *s, float temperature, float top_p,
                  uint32_t top_k, float repeat_penalty, uint64_t seed) {
    memset(s, 0, sizeof(*s));
    s->temperature      = temperature;
    s->top_p            = top_p;
    s->top_k            = top_k;
    s->min_p            = 0.0f;
    s->presence_penalty = 0.0f;
    s->repeat_penalty   = repeat_penalty;
    s->rng_state        = seed ? seed : 0xCAFEBABE12345678ULL;
}

void sampler_set_penalties(Sampler *s, float min_p, float presence_penalty) {
    if (!s) return;
    s->min_p            = min_p;
    s->presence_penalty = presence_penalty;
}

void sampler_free(Sampler *s) {
    if (!s) return;
    free(s->scratch);
    s->scratch = NULL;
    s->scratch_cap = 0;
}

static inline float apply_penalties(float val, uint32_t id,
                                    float rep_pen, float pres_pen,
                                    const uint32_t *recent, size_t n_recent) {
    if ((rep_pen <= 1.0f && pres_pen <= 0.0f) || !recent || n_recent == 0) return val;
    for (size_t i = 0; i < n_recent; i++) {
        if (recent[i] == id) {
            if (rep_pen > 1.0f) {
                val = (val > 0.0f) ? (val / rep_pen) : (val * rep_pen);
            }
            if (pres_pen > 0.0f) {
                val -= pres_pen;
            }
            break;
        }
    }
    return val;
}

uint32_t sampler_sample(Sampler *s, const float *logits, uint32_t vocab_size,
                        const uint32_t *recent_tokens, size_t num_recent) {
    if (!s || !logits || vocab_size == 0) return 0;

    /* Fast path: greedy argmax */
    if (s->temperature <= 0.0f) {
        uint32_t best_id = 0;
        float best_val = -1e38f;
        for (uint32_t i = 0; i < vocab_size; i++) {
            float v = apply_penalties(logits[i], i, s->repeat_penalty, s->presence_penalty,
                                      recent_tokens, num_recent);
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return best_id;
    }

    /* Pass 1: max logit */
    float max_l = -1e38f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        float v = apply_penalties(logits[i], i, s->repeat_penalty, s->presence_penalty,
                                  recent_tokens, num_recent);
        if (v > max_l) max_l = v;
    }

    if (s->scratch_cap < vocab_size) {
        free(s->scratch);
        s->scratch = malloc((size_t)vocab_size * sizeof(ProbIdx));
        s->scratch_cap = s->scratch ? vocab_size : 0;
    }
    ProbIdx *cands = (ProbIdx *)s->scratch;
    if (!cands) return 0;

    /* Pass 2: collect candidates above cutoff (combines exp(-14) floor and min_p!) */
    const float inv_t = 1.0f / s->temperature;
    float cutoff = max_l - 14.0f * s->temperature;
    if (s->min_p > 0.0f && s->min_p < 1.0f) {
        float minp_cut = max_l + s->temperature * logf(s->min_p);
        if (minp_cut > cutoff) cutoff = minp_cut;
    }

    size_t n_cand = 0;
    float sum_p = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        float v = apply_penalties(logits[i], i, s->repeat_penalty, s->presence_penalty,
                                  recent_tokens, num_recent);
        if (v >= cutoff) {
            float p = expf((v - max_l) * inv_t);
            cands[n_cand].prob = p;
            cands[n_cand].id   = i;
            n_cand++;
            sum_p += p;
        }
    }
    if (n_cand == 0) return 0;

    qsort(cands, n_cand, sizeof(ProbIdx), cmp_prob_desc);

    /* Top-k truncation */
    if (s->top_k > 0 && n_cand > s->top_k) {
        n_cand = s->top_k;
        sum_p = 0.0f;
        for (size_t i = 0; i < n_cand; i++) sum_p += cands[i].prob;
    }

    /* Top-p nucleus truncation */
    float top_p = (s->top_p > 0.0f && s->top_p < 1.0f) ? s->top_p : 1.0f;
    float cum = 0.0f;
    size_t last = n_cand;
    for (size_t i = 0; i < n_cand; i++) {
        cands[i].prob /= sum_p;
        cum += cands[i].prob;
        if (cum >= top_p) {
            last = i + 1;
            break;
        }
    }

    float r = rng_f32(&s->rng_state) * cum;
    float acc = 0.0f;
    for (size_t i = 0; i < last; i++) {
        acc += cands[i].prob;
        if (r <= acc) return cands[i].id;
    }
    return cands[last - 1].id;
}
