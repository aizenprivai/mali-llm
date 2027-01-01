#!/usr/bin/env bash
# Builds arm64-v8a/libmali_llm_jni.so natively on Termux Android (Xiaomi 15T)
# AND syncs all 34 compiled SPIR-V shaders into app/src/main/assets/shaders/.
# Produces a pure Android-NDK-compatible .so with ONLY Android system DT_NEEDED libs!
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_SO="$ROOT/app/src/main/jniLibs/arm64-v8a/libmali_llm_jni.so"
OUT_SHADERS="$ROOT/app/src/main/assets/shaders"
mkdir -p "$(dirname "$OUT_SO")" "$OUT_SHADERS"

echo "[native] Step 1/3: Compiling all 34 Vulkan 1.3 SPIR-V shaders..."
make shaders/matvec_q4.spv shaders/matvec_q4_wide.spv shaders/matvec_q4_sdot.spv \
     shaders/matvec_q4_sdot_wide.spv shaders/matvec_q4_sdot_swiglu_wide.spv \
     shaders/matvec_q4_swiglu.spv shaders/matvec_q4_off.spv shaders/matvec_q8.spv \
     shaders/matvec_q8_wide.spv shaders/matvec_q8_swiglu.spv shaders/matvec_q8_swiglu_wide.spv \
     shaders/quantize_q8.spv shaders/matmul_q4.spv shaders/matmul_q4_fast.spv \
     shaders/matmul_q8.spv shaders/rmsnorm.spv shaders/rope.spv shaders/rope_kv.spv \
     shaders/add_rmsnorm.spv shaders/add_rmsnorm_q8.spv shaders/qknorm_rope.spv \
     shaders/attn_gqa.spv shaders/attn_gqa_split.spv shaders/attn_gqa_split8.spv \
     shaders/attn_gqa_reduce.spv shaders/swiglu.spv shaders/swiglu_q8.spv \
     shaders/deltanet.spv shaders/qsa_index.spv shaders/qsa_attn.spv shaders/qsa_rope.spv \
     shaders/hc_residual.spv shaders/moe_route.spv shaders/q4_dense_mv.spv

cp -f shaders/*.spv "$OUT_SHADERS/"
echo "[native] Copied $(ls "$OUT_SHADERS"/*.spv | wc -l) SPIR-V shaders into app/src/main/assets/shaders/"

echo "[native] Step 2/3: Locating JNI headers..."
JNI_INC=""
for d in \
  "${JAVA_HOME:-}/include" \
  "/data/data/com.termux/files/usr/lib/jvm/java-17-openjdk/include" \
  "/data/data/com.termux/files/usr/lib/jvm/java-21-openjdk/include" \
  "/usr/lib/jvm/default-java/include"; do
  if [ -f "$d/jni.h" ]; then
    JNI_INC="$d"
    break
  fi
done
if [ -z "$JNI_INC" ]; then
  echo "ERROR: jni.h not found. Install openjdk-17 or set JAVA_HOME." >&2
  exit 1
fi
JNI_MD_INC="$JNI_INC/linux"
[ -d "$JNI_MD_INC" ] || JNI_MD_INC="$JNI_INC"

echo "[native] Step 3/3: Compiling arm64-v8a libmali_llm_jni.so with clang -O3 -Werror..."
SRCS=(
  src/vk_ctx.c
  src/ufs_stream.c
  src/engram_stream.c
  src/expert_cache.c
  src/sampler.c
  src/tokenizer.c
  src/model_qwen3.c
  src/model_qwen4.c
  src/model_minicpm5.c
  src/model_manager.c
  jni/mali_llm_jni.c
)

# Link cleanly against Android system libraries ONLY (strip Termux RUNPATH!)
clang -std=c11 -O3 -fPIC -shared -Wall -Wextra -Werror \
  -I"$ROOT/src" -I"$JNI_INC" -I"$JNI_MD_INC" \
  "${SRCS[@]}" \
  -Wl,-soname,libmali_llm_jni.so \
  -Wl,--no-undefined \
  -lvulkan -llog -lm \
  -o "$OUT_SO"

echo "[native] Built $OUT_SO ($(stat -c%s "$OUT_SO") bytes)"
readelf -d "$OUT_SO" | grep -E 'NEEDED|SONAME'
