# Bantam on the GPU, experts on the FPGAs

[Bantam](https://github.com/BenediktChlopik/bantam) (llama.cpp, tuned for a 6 GB card) computes everything except the routed
experts: attention, delta-net layers, hyper-connections, router, shared expert, KV cache, `lm_head`, sampling, server. The
FPGA boards compute the routed experts. This replaces TritFabric's own CUDA code (`docs/gpu-pool.md`) for GPU use.

```bash
scripts/bantam.sh build                       # Bantam's own build.sh (CUDA toolkit) + the plugin
MODEL=/path/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf scripts/bantam.sh model   # once, ~16 GB of extra disk space
CARDS=0 scripts/bantam.sh run                 # GPU first: experts on the CPU, no board needed
CARDS=3 scripts/bantam.sh pack                # later: experts-only images, then
CARDS=3 scripts/bantam.sh run --ctx 262144    # GPU + 3 boards
```
`run` takes the options of Bantam's `run.sh` (`--ctx`, `--port`, `--cli`, `--dry-run`, `-- llama.cpp options`). Set `MODEL`
for `pack` and `run` too if the file is not in `models/qwen4-ternary/`.

## Why it cannot conflict with Bantam
Nothing in Bantam or its llama.cpp is patched. `third_party/bantam` is a plain git submodule, and the connection is
`libggml-tritfabric.so`, an external ggml backend that llama.cpp loads through its own `GGML_BACKEND_PATH` hook. So a merge or
update of Bantam never touches a file of ours. What *can* change is llama.cpp's backend ABI or its MoE graph:

- `scripts/bantam.sh update` moves the submodule to Bantam's newest `main`, rebuilds both, asks the new build whether it accepts
  the backend, and returns to the old commit if any step fails.
- That check does not run a model. After an update, run the end-to-end test below.

## How it works
- **Model:** stock llama.cpp cannot read the experts' PTQ1_0 type. `scripts/make_trunk_gguf.py` writes a second GGUF with
  placeholder experts (holes in the file) and everything else unchanged. The placeholders contain NaN: if the plugin were
  missing, the output would be visibly broken instead of subtly wrong. Keep the original file, the experts are read from it.
- **Placement:** the plugin claims the three expert matmuls and the SwiGLU between them, and computes them as one fused expert
  FFN. Per layer and token 8 KB go to the experts and 64 KB come back; the router-weighted sum runs on the GPU.
- **Capacity:** no trunk rows go to the boards, so one board holds 6,988 of the 10,240 experts (68 %) and two or more hold all.
  With one board the CPU computes the missing ones, and the ranking file (`HOTNESS`) matters.
- **VRAM:** Bantam reserves about 1 GB for an expert cache that is not needed here; the launcher gives it to the context and
  micro-batch when Bantam's own plan confirms that it fits.
- **Model choice:** only AitherZeal. Bantam's default UD-IQ3_XXS file has no ternary experts, and the boards compute nothing else.

## What has been tested
On a random-weight model with the real shapes (`tests/bantam/make_synthetic_model.py`), CPU build of Bantam's llama.cpp:

| Check | Result |
|---|---|
| Bantam + plugin vs. the tritfabric engine, experts on the CPU | 12 of 12 greedy tokens equal, log-probabilities within 0.05 |
| The same with one *mock* board (69 % of the expert runs on it), low-memory flags | same numbers as with CPU experts and those flags |
| Mock board vs. CPU experts, decode / batches / warm-up shape (`test_expert_server`) | bit-identical |
| Two mock boards | 10,240 of 10,240 experts resident; the generation run did not fit into the test machine's 8 GB |
| `update`: good commit adopted, broken commit rolled back | works (with stub commits) |

**Not tested:** any GPU, any real board, the real model, any speed. The trunk's small differences come from llama.cpp's own
kernels, which round differently from TritFabric's.

```bash
# repeat it (12 GB RAM or more for two mock boards; needs numpy and ~26 GB of disk)
python3 tests/bantam/make_synthetic_model.py /tmp/orig.gguf && python3 scripts/make_trunk_gguf.py /tmp/orig.gguf /tmp/trunk.gguf
python3 -c "import json,random; json.dump([random.randrange(248000) for _ in range(40)], open('/tmp/p.json','w'))"
build-linux/tritfabric --model /tmp/orig.gguf --tokens-file /tmp/p.json --n-ctx 512 --n-gen 12 --no-stop --trace-out /tmp/ref.trace
python3 tests/bantam/e2e_check.py --server third_party/bantam/llama.cpp/build/bin/llama-server --plugin build-bantam/libggml-tritfabric.so \
  --trunk /tmp/trunk.gguf --experts /tmp/orig.gguf --tokens /tmp/p.json --trace /tmp/ref.trace
```

## Limits
- GPU and boards take turns within a layer (the experts need the attention result), so their times add up.
- Prompt processing sends every token's experts to the boards; expect it to be slower than Bantam's GPU-only prefill numbers.
- Check the PCIe slots, space and power of the server: three boards and a GPU need four slots.
- The `Dockerfile` does not cover this mode yet.
