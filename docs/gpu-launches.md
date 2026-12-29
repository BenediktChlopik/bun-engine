# CUDA kernel launches per token (tasks 041, 043, draft of 044)

> **Priority: [3 bit first](decisions/0008-three-bit-first.md).** Read UD-IQ3 results first; ternary (AitherZeal) results are about the secondary path.

Bantam's author measured 2,552 kernel launches per token on a GTX 1660 SUPER, 19.0 ms of a 28.5 ms token (lab notebook 5.20). This page
says where they come from, what llama.cpp already merges, and what is left. **No GPU was used.** Counted = by a program from the real graph;
measured = Bantam's profile; estimated = everything in milliseconds or tok/s below.

## Method
```bash
python3 benchmarks/count_launches.py LLAMA_DIR --layers 0,3     # needs a CPU build of llama.cpp with shared libraries, no model, no CUDA
```
- **Graph:** libllama builds it for one token from a GGUF header without weights (`no_alloc`, 16K context). Bantam's commit (`7a7142b20`) gives
  5,390 nodes and 516 `MUL_MAT`, exactly the numbers in notebook 5.18. About 40 % of the nodes are views and launch nothing.
- **Fusions:** llama.cpp's own `fusion.cu` decides, compiled with stubbed CUDA types. The kernels are mocks that count.
- **Launches of the other operations:** read from the source. A quantized mat-vec is two (quantize the input, multiply). Assumed: top-k 8,
  flash attention 2 (10 layers each).
- **Left out:** memory reuse that blocks a fusion on a real GPU, copies, and the expert cache (experts count as resident on the GPU).
- **Tensor types matter.** Bantam's 493 quantized mat-vecs only fit if the hyper-connections are Q8_0 and the router is quantized
  (`--types ud`). That is deduced from the counts and the trunk size, not read from the file. AitherZeal has BF16 there (`--types bf16`).

## Count per token
| Part (layers) | Bantam's engine, per layer | total | Newer engine (`llama build`), per layer | total |
|---|---:|---:|---:|---:|
| Hyper-connections (40) | 22 | 880 | 18 | 720 |
| Delta-net (30) | 17 | 510 | 10 | 300 |
| Full attention with indexer (10) | 43 | 433 | 44 | 443 |
| Router (40) | 3 | 120 | 3 | 120 |
| Expert FFN (40) | 5 | 200 | 5 | 200 |
| Shared expert (40) | 8 | 320 | 8 | 320 |
| n-gram embedding, input, output | | 42 | | 41 |
| **Total** | | **2,505** | | **2,144** |

With BF16 hyper-connections (AitherZeal's trunk types): 2,275 and 1,914.

## Against the 2,552
- 2,505 counted, 47 (1.8 %) missing. The 493 quantized mat-vecs match exactly, but the types were chosen to fit them, so only the total is a check.
- The rest is within the two assumptions (top-k passes, attention). Other candidates: fusions blocked by memory reuse, or patches in the
  measured build. It cannot be settled without a profile (task 042).
- **"7.4 us per launch" is misleading.** The 493 mat-vecs take 13.3 ms (27 us each). The other 2,059 kernels share 5.7 ms: 2.8 us each, a
  quantize 1.8 us. The gaps between kernels are at most 2.95 ms per token, 1.2 us each.
- So a removed small launch saves about **1.8 to 3.9 us** (estimated): the low end is a quantize without a gap, the high end an average small
  kernel with the whole gap. Even without any small kernel the mat-vecs remain, at about 40 % of the memory bandwidth (notebook 5.20).
  Fusions alone cannot get near the 160 tok/s in the task list. The mat-vec kernels need their own task.

## Fusions that ggml-cuda has
Lines in `ggml/src/ggml-cuda/fusion.cu` at `38eff1303`.

| Fusion | Line | Here |
|---|---:|---|
| Router softmax, top-8, normalize | 2323 | matches, 40x |
| Expert weighting and sum (8 operations) | 2229 | matches, 40x |
| Gate + up + SwiGLU, experts and shared expert | 2534 | matches, 80x |
| RMS norm + scale weights | 2710 | matches, 124x |
| Q/K norm + weights + RoPE | 2690 | matches, 30x |
| Sigmoid + multiply | 2731 | matches, 41x |
| Convolution state + convolution + SiLU | 1560 | matches, 30x; new (#33868) |
| Delta-net prologue + delta-net + state store | 1821 | matches, 30x; new (#33868) |
| Sigmoid + scale + hyper-connection output | 2753 | matches, 80x; new (#33707) |
| Mat-vecs with the same input in one launch | 2139 | **fails:** needs a build for Volta or newer (2067), ours is `61;80`. New (#34307) |
| Norm writes the quantized input of the next mat-vec | 2963 | **fails:** norm rows are 2048 wide, the mat-vec reads them reshaped to 8192 (3008). New (#34122) |
| Routed + shared expert in one mat-vec | 191 | **fails:** the experts' type differs from the shared expert's (230). `--types same` confirms: 80 fewer |
| ... + RoPE + store into the KV cache | 2680 | **fails** in the newer engine: the selection nodes now sit between RoPE and store (10x) |
| Hyper-connection weights (DeepSeek form) | 1998 | does not apply, Qwen4 has no such operations |

The output mixer does not use the fused hyper-connection operation: `qwen4exp.cpp:442` asks for a layer number, the output has none.

## Ten candidates (draft for 044, all estimates)
Newer engine, `--types ud`, launches that do not overlap. Milliseconds at 1.8 to 3.9 us per launch.

| # | Change | Launches | ms | Difficulty | Risk for correct results |
|---:|---|---:|---:|---|---|
| 1 | `hc_pre` also writes its result quantized; its mat-vec readers skip their own quantize | 210 | 0.4-0.8 | medium, the mechanism exists (2963) | low, same rounding |
| 2 | Hyper-connections: scale + SiLU + quantize in one kernel | 161 | 0.3-0.6 | medium, scale has two readers | low |
| 3 | Shared expert: sigmoid, multiply, add into the expert sum | 120 | 0.2-0.5 | medium, needs reordering | low |
| 4 | Let the norm's quantized output serve the 8192-wide mat-vec | 80 | 0.1-0.3 | **low**, relax one check | low |
| 5 | Indexer key pooling: 9 operations in one kernel | 80 | 0.1-0.3 | medium | medium, writes the cache |
| 6 | Attention glue: constant fills, zero padding, two selection lists, key store | 80 | 0.1-0.3 | low to medium, many small changes | medium, writes the cache |
| 7 | Delta-net output: norm, sigmoid gate, quantize | 60 | 0.1-0.2 | low | low |
| 8 | Top-k of the indexer in one or two passes | 60 | 0.1-0.2 | medium; launches assumed, profile first | medium, ties |
| 9 | Router mat-vec + top-8 | 40 | 0.1-0.2 | high, all 256 logits first | medium, picks experts |
| 10 | RTX 2060: also build for Turing (`61;75;80`) | 21 (72 alone) | 0.0-0.3 | **none**, build option | low; slower prefill on a GTX 1660 |
| | **Total** | **912** | **1.6-3.6** | | |

2,144 becomes 1,232. Not in the list: up-projection + `hc_pre` (80, conflicts with 1); re-quantizing the shared expert to the experts' type
(80, changes the answers).

## Effect on speed (estimated)
RTX 2060, `GPU time = 20 ms - launches saved x 1.8 to 3.9 us`, other terms from `benchmarks/estimate_tps.py`:

| | GPU ms | boards, experts free (handoff 4-8 ms) | 3 boards, UD-IQ3 | no handoffs |
|---|---:|---:|---:|---:|
| Bantam's engine | 20.0 | 36-42 tok/s | 26-29 | 50 |
| Newer engine, 361 fewer | 18.6-19.4 | 37-44 | 26-30 | 52-54 |
| + candidates 1-5 (651) | 16.1-18.2 | 38-50 | 27-33 | 55-62 |
| + all ten (912) | 15.0-17.7 | 39-53 | 28-34 | 56-67 |

The upper ends are optimistic: a fused kernel still does the work of its parts.

## Open
- **Expert cache of the newer engine:** read from `llama-moe-cache.cpp`, not counted by the program: lookup, 3 fills, bookkeeping and a second
  expert pass, about 10 more launches per layer, 400 per token, partly on a second stream. That may be more than the new fusions save.
  Compare with `LLAMA_MOE_CACHE_IN_GRAPH=0` in task 042.
- Task 042 should profile per kernel name on both cards, to replace the 1.8 to 3.9 us and the assumed top-k and attention launches.
- Suggested order: 10 and 4 (cheap), then 1, 2, 3. Decide on 5 to 9 after the profile.
