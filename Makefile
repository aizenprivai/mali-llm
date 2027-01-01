CC      = clang
CFLAGS  = -std=c11 -O3 -Wall -Wextra
LDFLAGS = -lvulkan -lm -lpthread

SHADERS = shaders/matvec_q4.spv \
          shaders/matvec_q4_wide.spv \
          shaders/matvec_q4_sdot.spv \
          shaders/matvec_q4_sdot_wide.spv \
          shaders/matvec_q4_sdot_swiglu_wide.spv \
          shaders/matvec_q4_swiglu.spv \
          shaders/matvec_q4_off.spv \
          shaders/matvec_q8.spv \
          shaders/matvec_q8_wide.spv \
          shaders/matvec_q8_swiglu.spv \
          shaders/matvec_q8_swiglu_wide.spv \
          shaders/quantize_q8.spv \
          shaders/matmul_q4.spv \
          shaders/matmul_q4_fast.spv \
          shaders/matmul_q8.spv \
          shaders/rmsnorm.spv \
          shaders/rope.spv \
          shaders/rope_kv.spv \
          shaders/add_rmsnorm.spv \
          shaders/add_rmsnorm_q8.spv \
          shaders/qknorm_rope.spv \
          shaders/attn_gqa.spv \
          shaders/attn_gqa_split.spv \
          shaders/attn_gqa_split8.spv \
          shaders/attn_gqa_reduce.spv \
          shaders/swiglu.spv \
          shaders/swiglu_q8.spv \
          shaders/deltanet.spv \
          shaders/qsa_index.spv \
          shaders/qsa_attn.spv \
          shaders/qsa_rope.spv \
          shaders/hc_residual.spv \
          shaders/moe_route.spv \
          shaders/q4_dense_mv.spv

SRCS    = src/vk_ctx.c \
          src/ufs_stream.c \
          src/engram_stream.c \
          src/expert_cache.c \
          src/sampler.c \
          src/tokenizer.c \
          src/model_qwen3.c \
          src/model_qwen4.c \
          src/model_minicpm5.c \
          src/model_manager.c \
          src/server.c \
          src/main.c

HEADERS = src/vk_ctx.h \
          src/ufs_stream.h \
          src/engram_stream.h \
          src/expert_cache.h \
          src/sampler.h \
          src/tokenizer.h \
          src/model_qwen3.h \
          src/model_qwen4.h \
          src/model_minicpm5.h \
          src/model_manager.h \
          src/server.h

OBJS    = $(SRCS:.c=.o)

.PHONY: all clean

all: $(SHADERS) mali-llm bench_q4

shaders/%.spv: shaders/%.comp
	glslc --target-env=vulkan1.3 -O $< -o $@

src/%.o: src/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

mali-llm: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ $(LDFLAGS)

bench_q4: src/bench_q4.c
	$(CC) $(CFLAGS) $< -o $@ -lvulkan -lm

clean:
	rm -f mali-llm bench_q4 src/*.o shaders/*.spv
