Our changes to [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), applied in order to the commit that the submodule
`third_party/llama.cpp` records. `bin/bun-engine llama build` compiles with all of them.

| patch | what it does | on | from |
|---|---|---|---|
| 01 | FPGA boards compute the experts that are missing in the cache | with boards | ours |
| 02 | several users get the same share of the time | `--users` | ours |
| 03 | faster kernel for IQ3_XXS and IQ3_S, one token at a time | always, RTX 30 and newer | `0xVirlx/muse-glimmer-1.5-rtx3060` (`LICENSE-0xVirlx`) |
| 04 | types and place of Muse's KV cache | `--cache-type-k-swa`, `--kv-full-host` | ours |
| 05, 06 | drafts: libraspec, a store of earlier requests and files | `--lookup` | ours |
| 07 | **Bantam:** a tool that records which experts are picked | separate program | [Bantam](https://github.com/mohamed-rabee3/bantam) (`LICENSE-Bantam`) |
| 08 | **Bantam:** `-ot` also takes pinned RAM (`CUDA_Host`) | when named | Bantam |
| 09 | **Bantam:** `llama-fit-params` counts memory as the server does | always | Bantam |
| 10 | **Bantam:** window in RAM (`-nkvo`), but the small states stay on the card | with `-nkvo` | Bantam |
| 11 - 14 | tandem.cpp | `tandem-server`, `LLAMA_TANDEM=1` | `ewhacc/tandem.cpp` (`LICENSE-tandem`) |
| 15 | **Bantam:** uploads the experts that the next layer will probably need | `LLAMA_MOE_CACHE_IN_GRAPH=0 LLAMA_MOE_CACHE_PREFETCH=4` | Bantam, rewritten |
| 16 | **Bantam:** with the window in RAM only the chosen cells go to the card, not the whole window per token | with `-nkvo`; elsewhere `LLAMA_QSA_GATHER=32` | Bantam, rewritten |
| 17 | a reranker does not copy the logits of every token to RAM, which nobody reads (idea: llama.cpp issue 30422; the gain there is not measured by us) | `--reranking` | ours |

With 07 - 10, 15 and 16 all of Bantam's engine changes are in. Its launcher `run.sh` plans the memory for `bin/bun-engine run`.

Moved to `fb89eb95f8` on 29 December 2026. Upstream now keeps the settings of the matrix-vector kernels in one table per card generation
(`mmvq-config-*.cuh`). 03 still brings its own kernel for one token at a time on RTX 30 and newer; for more tokens at once the new table decides.
12 enters tandem's file type in all 19 tables with the values it had before, and the new two-stage prompt kernel is not used for
tandem's split expert batches. 15 also waits for guessed experts before the new RAM tier (`--moe-cache-host-mib`) is filled.

**Not measured by us, and 15 and 16 never ran on an NVIDIA card.** Checked on a software Vulkan device with a random model of Qwen4's shape: the same
tokens with and without them, also when the cache is so small that guessed experts throw others out. Which way is faster on a GTX 1660:

```bash
CARDS=0 bin/bun-engine run --quant UD-IQ3_XXS                                    # as it is: looks up the experts within the GPU graph
LLAMA_MOE_CACHE_IN_GRAPH=0 CARDS=0 bin/bun-engine run --quant UD-IQ3_XXS         # Bantam's way; run.sh switches the prefetch on by itself
bin/bun-engine bench --runs 3                                                    # in a second terminal, for each
```
