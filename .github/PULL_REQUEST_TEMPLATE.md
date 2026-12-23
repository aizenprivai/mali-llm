## Summary

Describe what changed and why.

## Checklist

- [ ] `make clean && make CFLAGS="-std=c11 -O3 -Wall -Wextra -Werror"` passes with **0 warnings, 0 errors**.
- [ ] All shaders in `shaders/` compile cleanly with `glslc --target-env=vulkan1.3 -O`.
- [ ] `python3 -m py_compile packer/*.py` passes.
- [ ] Zero new external C dependencies added (only `-lvulkan -lm -lpthread`).
- [ ] Phase 1 regression checked (`./bench_q4` + Qwen3-4B if applicable).
- [ ] Numerical parity verified (`cos_sim > 0.999`, `nans = 0`, matching top-1 tokens) for any math/shader change.
- [ ] No model weights, tokenizers, `.spv`, build binaries, caches, or hardcoded device paths included in the diff.
- [ ] Relevant documentation (`README.md`, `docs/`, `CHANGELOG.md`) updated.
