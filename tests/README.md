# Tests

No model, GPU or board is needed; stand-ins take their place. The [README](../README.md#tests) has the command that runs them all.

| Folder | What is checked |
|---|---|
| [`bantam/`](bantam) | the command line, the pool, the launchers, the tuning and measuring tools, embeddings, speech, LoRA, the research prototypes |
| [`ternary/`](ternary) | ternary GGUF models |
| `engines_check.py`, `update_engine_check.py` | fetching, patching and updating the engines, with small made-up repositories |
| `strata_f16_check.py`, `strata_tu11x_check.py` | two Strata patches for the GTX 16, computed on the CPU |
| [`standin_cuda/`](standin_cuda) | RustingStrata's CUDA path without a card |

The own engine's C++ tests come with it: `bin/bun-engine fpga build`, then `bin/bun-engine fpga check` (those that need no model) or `ctest --test-dir build-linux` (all). TritFabric's
[test list](https://github.com/flufy3d/TritFabric/blob/226e6eb/tests/README.md) says what each proves and which ones need the model.
