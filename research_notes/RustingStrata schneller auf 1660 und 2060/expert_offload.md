# Moving, caching, prefetching and computing MoE experts on a 6 GB card, 16 GB of RAM and an SSD

Researched 2026-12-27. Papers read as full-text passages (method and results) through Firecrawl, not only abstracts, unless marked **abstract only**. 26 web calls.
"Measured" = by the authors, on the hardware named. "Inference" = my own judgement or arithmetic for the GTX 1660 / RTX 2060. **No paper found used a GTX 1660 or an RTX 2060**;
the closest are an RTX 2080 Ti (Turing) and a GTX 1080 Ti in Myla. Speed factors of different papers do not multiply.
Not repeated here: the papers the README already describes (BITCOS, CCAMoE, FreeToken, Bevy, Apto, Mira, H-OPT, BigRabbit, Tideway and the others).

## What should be tried on RustingStrata, in order?

### Takeaway
On a PC with 16 GB the first thing to fix is **how** a missing expert is read from the SSD (many parallel reads instead of page faults); the model computes the same thing, and four papers point the same way.
A cleverer VRAM cache policy or a next-layer prefetcher into VRAM promises little for one user on PCIe 3.0. The big published factors come from changing the routing, or from beating engines that copy every miss.

### Cited Findings
**What RustingStrata 1.9.0 already does (check before building anything):**
- Experts outside VRAM are computed on the CPU at the same time as the GPU work — [README v1.9.0](https://github.com/RustingStudio/RustingStrata/tree/v1.9.0)
- `serve` learns the placement from the reply: by default 16 swaps every 16 tokens (`STRATA_ADAPT_EVERY`, `STRATA_ADAPT_SWAPS`) — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- Experts copied to VRAM are dropped from the page cache; `STRATA_COLD_KEEP=1` only marks them reclaimable — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- Other experts are read from the GGUF through the page cache. The file is read ahead at load only if it fits in RAM with 4 GiB to spare — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- `--tail-skip 6` (drop low-ranked experts that are not in VRAM): +6 % decode on a GTX 1660 SUPER with Qwen3.6-35B-A3B, other top token at 5 % of positions — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- GTX 1660 SUPER, Ryzen 7 5700X, 32 GB, Qwen4-35B-A3B UD-IQ2_XXS, 262K window: 333 experts in VRAM = 37.6 tok/s; 1825 (`STRATA_KV_HOST=all`) = 42.7; 2453 (plus `--chunk 2048`) = 44.3 — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)

**Ranking (evidence is in the sections below):**

| # | Idea | Source | Answers | Card | 16 GB RAM | Effort (my guess) |
|---|---|---|---|---|---|---|
| 1 | Read router-selected missing experts with parallel direct reads instead of page faults; compute the resident ones meanwhile | [2612.15161](https://arxiv.org/abs/2612.15161), [2609.18110](https://arxiv.org/abs/2609.18110), [2611.03173](https://arxiv.org/abs/2611.03173), [2608.12103](https://arxiv.org/abs/2608.12103) | same | both | made for it; no gain if all experts fit in RAM | M |
| 2 | Settings only: `STRATA_COLD_KEEP=1`, `STRATA_ADAPT_EVERY`/`SWAPS`, `--chunk 2048`, `--ple-rows disk` | [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md), [DALI 2602.03495](https://arxiv.org/abs/2602.03495) | same computation; CPU and GPU sums can differ slightly | both | yes | S |
| 3 | Routing bias towards experts that are already in memory (opt-in) | [CECAR 2611.20119](https://arxiv.org/abs/2611.20119), [PSR 2610.34721](https://arxiv.org/abs/2610.34721) | **change** | both | yes | M |
| 4 | Eviction by decayed use counts | [2611.15842](https://arxiv.org/abs/2611.15842), [PSR](https://arxiv.org/abs/2610.34721) | same | both | yes | S |
| 5 | Next-layer hints for the **SSD** read (not for VRAM), after 1 works | [2612.15161](https://arxiv.org/abs/2612.15161), [2608.12103](https://arxiv.org/abs/2608.12103) | same | both | yes | S-M |
| 6 | CPU or GPU per missing expert by token load, for prompts and `--parallel` | [Apex 2610.23006](https://arxiv.org/abs/2610.23006), [Myla 2612.13878](https://arxiv.org/abs/2612.13878) | nearly same | both | yes | M |
| 7 | One expert file with precision prefixes | [PagedMoE 2611.03173](https://arxiv.org/abs/2611.03173) | **change** | CPU side | yes, but AVX-512 kernel | L |
| - | Do **not** build: next-layer prefetch into VRAM for one user; copying every miss into VRAM | [Myla](https://arxiv.org/abs/2612.13878), [WiSP](https://arxiv.org/abs/2606.21868) | | | | |

### Inferences
- **More experts in VRAM is worth less than it looks on this card.** From 333 to 2453 resident experts (3 % to 24 % of 10,240) the engine's own table gains 18 %; the last step (+34 % experts) gives 3.7 %. The setting also moved the window to RAM, so it is not a clean test. An ideal cache policy at the same size can hardly give more than single-digit percent on the GTX 1660.
- Average expert: 14 GB / 10,240 = 1.37 MB. One token uses 320 (40 layers x 8), 437 MB. At 30 tok/s that is 13 GB/s even with nothing in VRAM; dual-channel DDR4-3200 peaks at 51 GB/s. So RAM bandwidth is probably not the limit while everything is in RAM.
- **The SSD decides on 16 GB.** At an assumed 3 GB/s one expert takes 0.46 ms, so every 1 % of expert uses that reaches the SSD adds about 1.5 ms to a token of about 33 ms. At 0.67 GB/s (single-thread page faults, measured on another machine, below) it is about 6.5 ms.
- The 28-32 tok/s were measured on a PC with 31 GiB of RAM ([issue #31](https://github.com/BenediktChlopik/bun-engine/issues/31)). Idea 1 cannot improve that figure; it protects it on the 16 GB target.
- `STRATA_COLD_KEEP=1` costs nothing to try: by default an expert that loses its VRAM slot must come from the SSD again. With 16 swaps per 16 tokens that is at most about one read per token (0.5-2 ms by the arithmetic above). `rusting tune` does not try it.
- `scripts/launchers/rusting_tune.py` labels `STRATA_ADAPT_EVERY=4` "twice as often" and `16` "half as often", which assumes a default of 8. USAGE.md v1.9.0 says the default is 16. If the document is right, the row "half as often" tests the default. The source was not checked (the submodule folder is empty here).

### Gaps
- Nobody has published RustingStrata, or any engine, with this model on 16 GB of RAM. How many expert uses reach the SSD there is unknown. **Measure first:** disk reads per token (`/proc/diskstats`) and major faults of the process while it writes.
- How `serve` weighs past use (cumulative or decayed) is not documented in what I read.

## Which cache policies beat LRU/LFU at 15-30 % of all experts, and which need no training?

### Takeaway
At 19 % capacity on Qwen3-30B-A3B plain LRU reaches about 64-68 %, LFU only 45 %, and even perfect foresight 72-84 %. Training-free improvements over LRU are small (3-14 % fewer copies); learned policies disagree with each other and fail on unfamiliar text.

### Cited Findings
- **CECAR** (Qwen3-30B-A3B, 24 of 128 experts per layer): average hit rate LRU 67 %, LFU 45 %; the text gives 80 % and 84.2 % for Belady's optimum in two places, and 0.72-0.80 against 0.63-0.65 for LRU in a table over four benchmarks — [arXiv 2611.20119](https://arxiv.org/abs/2611.20119)
- **Fewer Expert Transfers Without Changing Routing** (OLMoE-1B-7B, half of the experts of 8 layers cached, L40S): eviction by exponentially decayed use counts needs 27,285 copies against 31,776 with LRU (-14 %); the farthest-future rule 15,087. That recovers 27 % of the possible gain without training; a small learned scorer 25-33 %. Knowing the next 16 tokens recovers 96 %. Evicting by predicted time to next use is 17.5 % **worse** than LRU. Code: [carbonforgeAI/moe-expert-eviction](https://github.com/carbonforgeAI/moe-expert-eviction) (licence not checked) — [arXiv 2611.15842](https://arxiv.org/abs/2611.15842)
- **PSR** (OLMoE, RTX 4090, PCIe 4.0, exact routing): moving averages of the router's choices plus a token prior, instead of LRU, at 25 % residency: 59.2 against 61.4 copies per token, 41.4 against 42.5 ms. At 50 %: 27.5 against 30.5 copies, 22.9 against 24.7 ms — [arXiv 2610.34721](https://arxiv.org/abs/2610.34721)
- **Reproducible Evaluation of MoE Expert Caching** (simulation only, Qwen3-30B-A3B, 40 % capacity, 8 requests): 44-46 % of traffic separates the best practical policy from the optimum, but a trained next-use predictor recovered -11.4 % of it, i.e. it was worse than what it replaced. A simulator that evicts in the middle of a layer inflates LRU traffic by about 27 % and turns the ranking around. Code promised on publication — [arXiv 2608.07911](https://arxiv.org/abs/2608.07911)
- **Who Should Own the Expert Cache?** (router traces of three models, 128-896 experts per layer; replay on GH200): LRU matches or beats a fixed frequency table from 32 experts per layer upward; only at 8 per layer is frequency better. On text of another domain the fixed table falls to 21-45 % hits while LRU stays at 70-71 %. One global pool or equal shares per layer differ by at most 2.7 points. No code link in the passages read — [arXiv 2608.12103](https://arxiv.org/abs/2608.12103)
- **Myla** (GTX 1080 Ti, RTX 2080 Ti, Tesla P100): ranking experts globally or per layer changes latency by about 1 %; placing single experts instead of whole layers gives 1.19x — [arXiv 2612.13878](https://arxiv.org/abs/2612.13878)
- **DALI** (RTX 3090 24 GB, EPYC 7532, 256 GB RAM, PCIe 4.0; batch 4 and more): keeps the experts with the most tokens over the last few tokens; 1.23x over HybriMoE's score policy, always above LRU in hit rate. Updating every 4 tokens and replacing more experts at once raises the hit rate, but the copies cost time. Code: [weihai-98/DALI](https://github.com/weihai-98/DALI), Apache-2.0, HPCA 2027 — [arXiv 2602.03495](https://arxiv.org/abs/2602.03495)
- **SpecMD / Least-Stale** (Apple; emulated 5 GB/s link; OLMoE, Mixtral, Phi-3.5-MoE, Qwen1.5-MoE): with one global pool that takes in every miss, LRU evicts what the next layers need. Evicting experts of already finished layers first cuts such misses 2.6-8.6x against LRU at 5 % capacity and time to first token by 10.7-34.7 % on OLMoE — [arXiv 2602.03921](https://arxiv.org/abs/2602.03921)
- **FlashMoE** (**abstract only**): a learned mix of recency and frequency, up to 51 % better hit rate than LRU/LFU — [arXiv 2601.17063](https://arxiv.org/abs/2601.17063). Contradicted in part by CECAR, whose authors found that it often does worse than LRU on unfamiliar text and is sensitive to cache size — [arXiv 2611.20119](https://arxiv.org/abs/2611.20119)
- Qwen3-30B: an LRU cache of 13.4 % of the experts serves 66 % of requests (**abstract only**) — [arXiv 2608.18261](https://arxiv.org/abs/2608.18261)

### Inferences
- **Works without training:** LRU, decayed counts, DALI's window, Least-Stale. **Needs training:** FlashMoE, CECAR's scorer, SeqMoE, next-use predictors.
- Least-Stale solves a problem RustingStrata does not have: it changes places every 16 tokens and does not take in every miss.
- 16 swaps per 16 tokens is 1.37 MB per token, about 0.1 ms on PCIe 3.0 x16 at an assumed 12 GB/s. So there is room for more swaps, as DALI's sensitivity test suggests. `rusting tune` already tries `STRATA_ADAPT_EVERY=4` and `STRATA_ADAPT_SWAPS=128`; on 16 GB these also cause more SSD reads, so test them together with `STRATA_COLD_KEEP=1`.
- For the page cache on 16 GB the kernel's own recency rule is good enough. Pinning a fixed "hot" list in RAM is not worth building. Applies to both cards.

### Gaps
- No hit-rate curve for Qwen4-35B-A3B (256 experts per layer) was found. The figures above are for 64 or 128 experts per layer.

## Which prefetchers hide PCIe 3.0 transfers?

### Takeaway
For one user and one token at a time: none convincingly. Even a perfect one-layer-ahead prefetcher lost to computing the misses on the CPU on PCIe 3.0. Prefetching pays for prompts, for several requests, and for SSD reads.

### Cited Findings
- **Myla**, 11 card-model pairs on PCIe 3.0: with **perfect** one-layer-ahead prefetching, requests take 1.65x as long as with misses on the CPU; copying each miss on demand 1.72x (up to 2.40x). Copying a 4.7 MB expert takes 0.41-0.43 ms, computing it for one token on the CPU 0.13-0.14 ms; a copy pays off from about 7 tokens per expert — [arXiv 2612.13878](https://arxiv.org/abs/2612.13878)
- **WiSP** (RTX 3090, PCIe 4.0, vLLM): prefetching from routing predictions does not help single-stream decode, because the link and not the prediction is the limit; up to 2.0x over vLLM's static offload comes from keeping reused experts. Byte-identical. Code: [nokia-applied-research/WiSP](https://github.com/nokia-applied-research/WiSP) (licence not checked) — [arXiv 2606.21868](https://arxiv.org/abs/2606.21868)
- **Speculating Experts** (A6000, A100, GH200; BF16; no expert cache): predicts the next layer from the current hidden state plus a fixed vector per layer, no training; 5-14 % less time per token than loading on demand. A small trained network reaches about 90 % hits on Qwen3-30B-A3B after 4M tokens, 83-88 % on GPT-OSS. It **runs the predicted experts**, so answers change. Code: [axonnai/yalis, branch offload_prefetch](https://github.com/axonnai/yalis/tree/offload_prefetch) (licence not checked) — [arXiv 2603.19289](https://arxiv.org/abs/2603.19289)
- **DALI**: next router applied to the current state plus a residual vector from 1,000 calibration texts; accuracy on the busiest experts 93.3 % against 77.6 % for HybriMoE on Qwen3-30B-A3B. Speed gain of this part only 9 % — [arXiv 2602.03495](https://arxiv.org/abs/2602.03495)
- **Who Should Own the Expert Cache?**: a one-layer predictor with 64.7 % recall changed the time by 0.3 % as read-ahead hints; perfect hints gave 5.0 %; the same through one blocking reader was 1.5-1.7 % **slower** than none — [arXiv 2608.12103](https://arxiv.org/abs/2608.12103)
- **Expert Tiering** (in Strata, DGX Spark): next-layer prefetch **from the SSD** gave 4-9 % at 45-60 % residency; at 25 % with drafts the SSD was full and the extra reads cancelled the gain — [arXiv 2612.15161](https://arxiv.org/abs/2612.15161)
- **SeqMoE** (**abstract only**): sequence model predicts several layers and steps; 96.97 % hits and 80 % of full-VRAM speed, but at 45 % residency — [arXiv 2609.12978](https://arxiv.org/abs/2609.12978)

### Inferences
- An expert here is 1.37 MB, not 4.7 MB. Copying gets about 3.4x cheaper, but computing gets cheaper too. The break-even point for UD-IQ3_XXS on the 5800X must be measured; 3-bit codebook formats are probably slower per weight on AVX2 than Myla's 8-bit ones, so copying may win earlier.
- One such copy takes about 0.11 ms at an assumed 12 GB/s. If the CPU needs clearly longer per expert, sending a few misses to the card could pay. The link is the same for both cards; the RTX 2060 then computes the expert faster. I saw no decode switch for this in USAGE.md.
- Prefetching for the SSD must never block and should stop when the disk is busy.

### Gaps
- No prefetcher was measured on PCIe 3.0 with 3-bit experts of about 1.4 MB.

## How do papers split misses between CPU and GPU, and what do they gain with AVX2?

### Takeaway
Two rules recur: order experts by how many tokens they serve, and stop when both sides finish together. Gains are large for batches and prompts. For one user every expert serves one token, so nothing is left to sort; there the gain comes from cheap CPU-GPU hand-offs.

### Cited Findings
- **Myla** (seven systems from Maxwell to Turing, eight CPU cores, mostly AVX2; 8-bit weights; one request): 1.35x over tuned llama.cpp, 1.31x over ik_llama.cpp, 24-105 against 17-78 tok/s; 1.26-1.37x at 4 bits on a GTX 1080 Ti. Method: one CPU job per layer for all missing experts, the GPU raises a flag in mapped memory, the CPU spins on it, the GPU runs a recorded graph. Separate CPU calls per expert cost 1.19x. No code link in the passages read — [arXiv 2612.13878](https://arxiv.org/abs/2612.13878)
- Same paper, RTX A4000 with an EPYC 7302 (AVX2): 3.2x faster than KTransformers' AVX2 kernels under SGLang. KTransformers' GPU kernels need a card with SM 8.0 or newer, so **neither the GTX 1660 nor the RTX 2060** — [arXiv 2612.13878](https://arxiv.org/abs/2612.13878)
- **Apex** (Qwen3.5-35B-A3B: 256 experts, 8 active, the same shape as this model; BF16, a 48 GB GPU, on KTransformers): at batch 16 with 64 of 256 experts per layer in VRAM, 72.4 tok/s with all misses on the CPU, 90.3 with the exact split, 103.4 with prefetch as well. Average 31 % over the best baseline for prompts and for decode; the authors say the prompt gain is small at batch 1. No code link in the passages read — [arXiv 2610.23006](https://arxiv.org/abs/2610.23006)
- **DALI**: sorts experts by the difference between CPU and GPU time and gives each to the side that finishes earlier; up to 92 % of the optimal plan for 4.5 % overhead. 2.16x over KTransformers and 1.32x over HybriMoE on average across batch sizes, 16 cores — [arXiv 2602.03495](https://arxiv.org/abs/2602.03495)
- **KTransformers** (SOSP'25): asynchronous hand-off that keeps the GPU graph whole, and expert deferral: the results of some low-ranked CPU experts arrive one layer later. Up to 1.45x decode with under 0.5 % accuracy change; the kernels described are AMX and AVX-512. Search excerpts read, not the whole paper — [LMSYS blog](https://www.lmsys.org/blog/2025-10-22-KTransformers/), [paper](https://dl.acm.org/doi/pdf/10.1145/3731569.3764843); code: [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers)
- Cost of the hand-off itself: 1.15 microseconds for flag and answer, 0.45 for a kernel from a recorded graph (DGX Spark) — [arXiv 2612.15161](https://arxiv.org/abs/2612.15161)
- **SSD-LLaMA** found the opposite on an RTX 5090 with PCIe 5.0: every split that gave experts to the CPU was slower than all on the GPU — [arXiv 2609.18110](https://arxiv.org/abs/2609.18110)
- **MoE-CPU-GPU-Collaborative-Inference** (**abstract only**): compute the miss on the CPU and use the cache for hits. Code: [elsa-lab](https://github.com/elsa-lab/MoE-CPU-GPU-Collaborative-Inference) — [arXiv 2512.16473](https://arxiv.org/abs/2512.16473)

### Inferences
- RustingStrata already has the main structure Myla argues for (misses on the CPU in parallel, a fused CPU path, no copies during decode). Myla's 1.35x is against llama.cpp and must not be expected on top.
- Worth checking in the source: is there one hand-off per layer, by flag and spinning thread, or a host callback? With 40 layers, 50 microseconds saved per layer would be 2 ms per token (about 6 % at 30 tok/s). For the CPU **attention** the project's documentation says a spinning thread measured the same as a host function, so the gain may be nil.
- Expert deferral would fit the 8-core CPU and would hide CPU time behind the GPU's attention, but it changes answers. The recurrent GDN layers were not part of any test I read.
- Apex and DALI help the GTX 1660 and RTX 2060 for prompts (`--prefill-cpu`, `--cpu-frac` already exist) and for several users, not for one chat.

### Gaps
- No tok/s of any of these systems with a Ryzen 5000 and 3-bit GGUF experts.
- Myla's card list has no 6 GB card; its test on the GTX 1080 Ti with only 3 to 10.9 GB free (DeepSeek-V2-Lite) kept 1.23x to 1.49x.

## What helps when the experts do not fit in 16 GB of RAM?

### Takeaway
Leaving the experts in the file is fine; waiting for page faults is not. Direct, parallel reads of whole experts gave 2.0x to 4.1x the speed of the mapped file or page cache in four papers, though most of these comparisons change more than one thing.

### Cited Findings
- **Expert Tiering on Unified Memory** (built into **Strata**, DGX Spark, 188 GB model): Strata 0.2.6 with experts beyond the RAM budget read through the page cache: 5.2 tok/s; the same release forced to unbuffered reads: 11.6 (both with drafts). Their own tier: 30.0 at 60 % residency, same output strings. Without drafts 17.6 — [arXiv 2612.15161](https://arxiv.org/abs/2612.15161)
- Same paper, read speeds on that machine: direct reads of expert-sized blocks 9-12 GB/s with a few in flight; page faults 0.67 GB/s with one thread, 0.02-0.5 with random-access hints, 8-10 only with 32 threads and read-ahead. The design uses 16 threads with `pread` on an `O_DIRECT` file and plain LRU — [arXiv 2612.15161](https://arxiv.org/abs/2612.15161)
- Same paper, gains one by one (60 % residency, drafts on): 24.1 tok/s; 27.9 when resident experts are computed while the others load; 30.0 with next-layer prefetch as well — [arXiv 2612.15161](https://arxiv.org/abs/2612.15161)
- **SSD-LLaMA** (llama.cpp based; RTX 5090, **16 GB of RAM**, 9 GiB/s SSD, PCIe 5.0; one request; the introduction names 32 GB for its Kimi result): each expert's three tensors stored side by side in one aligned block, read with `io_uring` and `O_DIRECT`: 2.6x (DeepSeek-V4-Flash) and 4.1x (Kimi-K2.7-Code) over reading from the mapped GGUF. Decode 1.35-3.44x over llama.cpp by the results section; the introduction claims 2.10-15.58x over the baselines. Lossless compression cut SSD traffic by 33.2 % — on 4-bit and 8-bit float formats — [arXiv 2609.18110](https://arxiv.org/abs/2609.18110)
- Code for SSD-LLaMA: no link in the passages read. A search finds [wici-ai/inferssd](https://github.com/wici-ai/inferssd) (Apache-2.0, streams experts from SSD, on llama.cpp); **that it belongs to the paper is not confirmed**.
- **PagedMoE** (Qwen3.5-397B, experts on SSD, computed on the CPU): own cache and reads 5.71 tok/s (uniform 4 bits) and 8.89 (mixed), against 2.20 and 3.61 with the same files mapped, at about 29 and 32 GiB of memory. The authors note that several things change at once — [arXiv 2611.03173](https://arxiv.org/abs/2611.03173)
- **Capacity-Law Serving** (i9-12900, 32 GB, consumer NVMe under WSL2, llama.cpp): Qwen3-30B-A3B 1.71 tok/s mapped, 3.41 with direct reads and a 4 GiB cache (one short run each, several flags differ). Disk test: mapped 0.064 GB/s, direct 1.86, direct with eight in flight 2.34-2.37. Four consecutive tokens need 19 different experts per layer, not 32. Code: [Shriniwas410/capacity-law-serving](https://github.com/Shriniwas410/capacity-law-serving) (licence not checked) — [arXiv 2612.15529](https://arxiv.org/abs/2612.15529)
- **Who Should Own the Expert Cache?** — the counterweight: at equal memory the page cache serves as many requests as a pinned area filled with perfect knowledge of the hot experts (75.3 % against 74.6 %), only 1.09-1.11x slower, **if experts are read with `pread` by several threads**. Switching off read-ahead made it much slower (1.80 instead of 1.13 s per step) — [arXiv 2608.12103](https://arxiv.org/abs/2608.12103)
- RustingStrata's own notes: btrfs with compression doubled the CPU expert time for a model larger than RAM; huge pages on the model map cut decode from 115 to about 69-78 tok/s; reading the n-gram table from disk costs 2-3 % decode and keeps it out of RAM — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- Layout by co-activation: no paper with a measured gain for this case was found; SSD-LLaMA groups the tensors **of one expert**, not experts used together — [arXiv 2609.18110](https://arxiv.org/abs/2609.18110)
- Lossless compression of experts for small devices: **ZipMoE** (**abstract only**), code [npnothard/ZipMoE-ICML26](https://github.com/npnothard/ZipMoE-ICML26) — [arXiv 2601.21198](https://arxiv.org/abs/2601.21198)

### Inferences
- **The sources agree once two questions are separated.** *Who keeps the pages:* the kernel does it well. *How a missing page arrives:* a fault per read-ahead window is slow. So keep the mapped file and add, as soon as the router has chosen: ask which experts are not in RAM (`mincore`, or `preadv2` with `RWF_NOWAIT`), start one read per missing expert on several threads or `io_uring` (`MADV_POPULATE_READ` or `WILLNEED` are the smallest versions), compute the resident ones first. The results must still be added up in a fixed order, otherwise the last bits depend on disk timing. Both cards, no second copy in RAM.
- A direct read into private memory would need its own cache and take RAM from the page cache. Start with reads that fill the page cache.
- An expert's gate, up and down tensors lie in three places in a GGUF, so one miss is three reads of about 0.45 MB. Repacking them side by side costs another 14 GB of disk; with several reads in flight the gain on NVMe is probably small. Measure before repacking.
- RAM on the target: the pinned window takes 1.4 GB at 262K with `--kv q4` ([USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)), about twice that with `q8`. The difference holds roughly 950 more experts (9 % of all). Answers can change slightly with `q4`.
- Compression: 3-bit codebook files have little left to squeeze; expect far less than 33 %. Not worth it before the read path is fixed.
- Most factors above come from models 1.5 to 34 times larger than RAM. Here only a small part of 14 GB is missing, so the gain in tok/s will be **much smaller** and depends on the share of uses that reach the SSD.

### Gaps
- No measurement of an `io_uring` or `MADV_POPULATE_READ` path in RustingStrata, and none on PCIe 3.0 NVMe with experts of 1.4 MB.

## Which approaches change the answers, and at what quality loss?

### Takeaway
Preferring experts that are already loaded is the strongest lever in the literature (CECAR: 4.5x at -0.5 points on average, with every miss read from the SSD); plain substitution of missing experts destroys the model. On a model of this shape the speed gain shrank to 1.25x, because copying was no longer the bottleneck.

### Cited Findings
- **CECAR** (Qwen3-30B-A3B, 24 of 128 experts per layer in a 16 GB RTX 5070 Ti, misses from a 7.4 GB/s SSD, about 1 GB of RAM used, BF16): hit rate 68.3 to 96.6 %, 2.8 to 12.5 tok/s. Mean change over 12 model-benchmark pairs -0.5 points; about 28 % of expert choices differ. Code: [hoonki2002/CECAR](https://github.com/hoonki2002/CECAR) (licence not checked) — [arXiv 2611.20119](https://arxiv.org/abs/2611.20119)
- Same paper: a simple bias towards resident experts makes free-running text diverge after 23 tokens on average, with 6.8 % of tokens equal — [arXiv 2611.20119](https://arxiv.org/abs/2611.20119)
- **PSR**: the bias looks at a *logical* cache, so timing cannot change the answers from run to run. OLMoE at 25 % residency: 19.2 against 42.5 ms per token (exact, LRU). **Qwen3.6-35B-A3B in FP8 (256 experts per layer) at 25 %: only 1.25x**, limited by computation. No code link in the passages read — [arXiv 2610.34721](https://arxiv.org/abs/2610.34721)
- **SpecMD**, replacing a missing expert by a cached one: GSM8K falls from 0.704 to 0.073 (OLMoE) and from 0.697 to 0.027 (Phi-3.5-MoE). Loading missing experts at lower precision: 0.704 to 0.606 and 0.697 to 0.604 — [arXiv 2602.03921](https://arxiv.org/abs/2602.03921)
- **Holding a fixed set of experts** for several tokens: every variant faster than LRU raised the loss by at least 0.067 nats (OLMoE) — [arXiv 2611.15842](https://arxiv.org/abs/2611.15842)
- **PagedMoE**: 2.5 bits on average, chosen per token and expert; quality close to GPTQ-INT4 on Qwen3.5-397B, with a cost that depends on model and task. AVX-512 kernel. Repository [login256/PagedMoE](https://github.com/login256/PagedMoE) shows no licence, so the code may not be reused — [arXiv 2611.03173](https://arxiv.org/abs/2611.03173)
- **Joint expert count and precision** (**abstract only**; Jetson Orin Nano, Pixel 11, Qwen3-30B-A3B): 2.45-4.15x over uniform 4 bits, 1.31-3.02 points lost against BF16 — [arXiv 2612.31103](https://arxiv.org/abs/2612.31103)
- **Don't Skip the Baseline** (**abstract only**): methods that skip experts dynamically hardly beat simply using fewer experts everywhere at the same compute — [arXiv 2610.28369](https://arxiv.org/abs/2610.28369)

### Inferences
- `--tail-skip` is already the cheap version of this, and its +6 % on a GTX 1660 SUPER shows the ceiling while all experts are in RAM.
- On 16 GB the useful variant would be narrower than in the papers: bias only against experts that would have to come from the **SSD**, and treat RAM and VRAM as equal. Few choices would change and only the expensive misses would go. Nobody has measured this. Opt-in only; use PSR's logical cache so that runs repeat.
- Mixed precision below UD-IQ3_XXS saves little: 2.5 instead of about 3 bits is 17 % fewer bytes, for a new file format and kernel.

### Gaps
- No quality test of cache-aware routing on Qwen4-35B-A3B, on 3-bit weights, or on long agent sessions.

## What is reported for two unequal small GPUs sharing the experts?

### Takeaway
Nothing direct. One search aimed at this, and the results of the five others, showed no paper with two different small cards; the multi-GPU papers read use one card type per machine.

### Cited Findings
- **RustingStrata**: `--device 0,1` splits the **layers** by free VRAM, the cards work one after the other; more experts fit, but the speed does not double. `--split 30,70` sets the shares by hand, meant for one slower card or a slow link — [USAGE.md v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)
- **AdaOffload** (machines with one card type each: L4, RTX PRO 6000 or B200; 284B-753B models): cuts every expert across all cards so that computation and PCIe copies stay balanced, and splits misses between CPU and GPU from measured cost tables. The authors reject giving whole experts to cards, because few tokens make the load uneven. 1.9-15.5x decode over the best baseline. No code link in the passages read — [arXiv 2611.10219](https://arxiv.org/abs/2611.10219)
- **DALI** with two equal GPUs: 1.87x over KTransformers, 1.32x over HybriMoE — nothing about two cards against one in the passages read — [arXiv 2602.03495](https://arxiv.org/abs/2602.03495)
- **Early reduction** (**abstract only**; four Intel Arc Pro B60): combining the cards' results while the CPU still computes saves 3.6 % per token — [arXiv 2612.28329](https://arxiv.org/abs/2612.28329)

### Inferences
- For GTX 1660 + RTX 2060 the layer split is the sensible choice. It roughly doubles the memory for experts, which also takes load off the CPU and the 16 GB of RAM. That second effect may matter more than GPU speed.
- Because the cards work in turn, more layers on the RTX 2060 (336 against 192 GB/s) shorten the GPU part, while fewer layers per card leave more room for experts. The best share must be measured: `--split` in both card orders.
- Cutting every expert across both cards would need 40 exchanges per token over PCIe 3.0 and wait for the slower card each time. Not recommended.

### Gaps
- No tok/s for any pair of unequal 6 GB cards, in papers or in RustingStrata's documentation as far as read.
