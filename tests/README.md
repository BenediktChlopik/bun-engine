# Tests

No model, GPU or board is needed; stand-ins take their place. The command that runs them all is [below](#run-them).

| Folder | What is checked |
|---|---|
| [`checks/`](checks) | the command line, the pool, the launchers, the tuning and measuring tools, embeddings, speech, LoRA, the research prototypes |
| [`ternary/`](ternary) | ternary GGUF models |
| `engines_check.py`, `update_engine_check.py` | fetching, patching and updating the engines, with small made-up repositories |
| `strata_f16_check.py`, `strata_tu11x_check.py` | two Strata patches for the GTX 16, computed on the CPU |
| [`standin_cuda/`](standin_cuda) | RustingStrata's CUDA path without a card |

The own engine's C++ tests come with it: `bin/bun-engine fpga build`, then `bin/bun-engine fpga check` (those that need no model) or `ctest --test-dir build-linux` (all). TritFabric's
[test list](https://github.com/flufy3d/TritFabric/blob/226e6eb/tests/README.md) says what each proves and which ones need the model.

## Run them

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). `llama build` compiles on the target PC. On cards only a user's runs count: Strata on a GTX 1660, RustingStrata on it and on an RTX 2060.
**Not tested by us:** any real card, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in binaries diet tune users bench quality_bench measure fieldtest featuretest rusting rusting_cluster qwen4_files rusting_kernels read_ahead door preserve later night ports tune_ram load server_day embed spec_matrix cache_sim dual strata lookup board luckyspec muse_plan pools chats demand pool_tune share cli jobs logs hugging_face qwen4_page options lora stepjepa jepa_vla talk speak voice heads thoughts harness glimmer15 hardware expert_groups math size; do python3 tests/checks/${t}_check.py; done   # no model, GPU or board
python3 tests/engines_check.py && python3 tests/update_engine_check.py   # submodules, patches, the update script
python3 tests/standin_cuda/run.py plan runs/rusting/target/release/rustingstrata -- --chunk dynamic --kv q8 --kv-host all --mtp 1   # RustingStrata's memory plan for 6 GB without a card (clang, numpy)
python3 tests/standin_cuda/run.py waits runs/rusting/target/release/rustingstrata   # a short message behind a long prompt (patch 50); "rest": chats that leave the RAM (51)
python3 tests/standin_cuda/run.py test BINARY qwen4   # one model on two PCs (patches 29, 35, 36) against two cards in one PC, about an hour. BINARY: the line "Executable tests/rpc.rs" of "cargo test --test rpc --no-run" in third_party/rustingstrata
python3 tests/checks/muse_draft_check.py --bin /path/llama.cpp/build/bin --work /tmp/muse-draft   # muse --draft-alpha and --lookup, tiny models (the engine of "llama build", numpy)
python3 tests/checks/iq3_kernel_check.py   # the faster IQ3 kernel against llama.cpp's own (needs the llama.cpp sources of "llama build")
python3 tests/checks/lora_check.py --llama /path/llama.cpp   # the whole LoRA chain with a tiny model: needs a built llama.cpp, torch, transformers, peft, trl
```
