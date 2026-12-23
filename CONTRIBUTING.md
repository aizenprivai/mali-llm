# Contributing to `mali-llm`

Contributions are welcome, especially kernel optimizations for ARM Mali Valhall / 5th-Gen GPUs, hardware benchmark reports, and verified GGUF packing maps.

## Engineering Rules

1. **Strict C11, zero warnings:** Every C translation unit must compile cleanly under `clang -std=c11 -O3 -Wall -Wextra` (CI enforces `-Werror`).
2. **Zero external C dependencies:** Link only `-lvulkan -lm -lpthread`. Do not introduce C++, third-party JSON/HTTP libraries, or framework runtimes.
3. **Valhall subgroup target:** Compute shaders in `shaders/` must compile with `glslc --target-env=vulkan1.3 -O` and target `local_size_x = 16` (or multiples of 16) unless explicitly justified by hardware profiling.
4. **Decoupled architecture:** Keep `vk_ctx`, `ufs_stream`, `tokenizer`, `sampler`, and `server` model-agnostic behind `ServerEngine` (`src/server.h`).
5. **No committed weights or personal artifacts:** Never commit `*.bin`, `*.gguf`, `*.safetensors`, `*.spv`, compiled binaries, logs, or hardcoded device/home paths.
6. **Pure Python + NumPy packers:** Keep `packer/*.py` free of `torch`, `transformers`, `safetensors`, or Rust extensions so packing works directly inside Termux on Android.

## Required Verification Gates

Before opening a pull request, verify:

1. **Clean build:**
   ```bash
   make clean && make
   python3 -m py_compile packer/*.py
   ```
2. **Phase 1 non-regression (on Vulkan 1.3 hardware):**
   - Run `./bench_q4` and confirm numerical check (`y[0] == y[last] == 2560.0`) and no bandwidth regression.
   - If modifying Qwen3 shaders or `model_qwen3.c`, verify real `qwen3_4b_q4.bin` output and `--profile` numbers.
3. **Numerical parity:**
   - Any new or modified math shader must pass a CPU FP32 reference check (`cos_sim > 0.999`, `nans = 0`, matching top-1 tokens).
4. **Honest benchmark disclosure:**
   - Include exact SoC/GPU, Vulkan driver string, `subgroupSize`, CLI command, thermal state (cold vs. warm), and CLI vs. browser distinction whenever reporting performance numbers.
