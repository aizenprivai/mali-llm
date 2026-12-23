#ifndef MALI_SAMPLER_H
#define MALI_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    float    temperature;      /* <= 0.0 for greedy argmax */
    float    top_p;            /* e.g. 0.95 */
    uint32_t top_k;            /* e.g. 20 (0 = disabled) */
    float    min_p;            /* e.g. 0.05 (0.0 = disabled) */
    float    presence_penalty; /* e.g. 0.0..2.0 (0.0 = disabled) */
    float    repeat_penalty;   /* e.g. 1.05 (1.0 = disabled) */
    uint64_t rng_state;

    void    *scratch;
    size_t   scratch_cap;
} Sampler;

void     sampler_init(Sampler *s, float temperature, float top_p,
                      uint32_t top_k, float repeat_penalty, uint64_t seed);
void     sampler_set_penalties(Sampler *s, float min_p, float presence_penalty);
void     sampler_free(Sampler *s);

uint32_t sampler_sample(Sampler *s, const float *logits, uint32_t vocab_size,
                        const uint32_t *recent_tokens, size_t num_recent);

#endif /* MALI_SAMPLER_H */
