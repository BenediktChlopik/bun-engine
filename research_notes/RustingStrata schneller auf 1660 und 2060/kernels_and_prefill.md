# Faster GPU kernels and faster prompt reading on the GTX 1660 (TU116) and RTX 2060 (TU106)

Notes dated 2026-12-27. Papers and GitHub pages were read through Firecrawl (selected full-text passages, not every page). Strata and llama.cpp source was read in the local submodules (Strata `464a7bd` = v0.2.44, llama.cpp `a730967`) and is linked to the public file. "Abstract only" = nothing but the abstract was read. **MEASURED** = by the authors, with their hardware. **INFERENCE** = mine for these two cards, not measured. Factors from different sources do not multiply. Nothing was run here.

## Ranked: what is worth trying first on these two cards?

### Takeaway
The best new leads are engine changes, not papers. RustingStrata 1.9.1 (27 December) copies experts to the card with several threads; 1.9.0 does not. On the RTX 2060 RustingStrata has no int8 prompt kernel at all, although the card has int8 tensor-core instructions. Faster linear-attention kernels, the most common paper topic, should bring almost nothing here.

### Cited Findings

| # | What | Card | MEASURED by the authors | Output | Effort |
|---|---|---|---|---|---|
| 1 | RustingStrata **1.9.1** instead of 1.9.0: up to 4 threads fill the upload ring | both, only if experts go through the ring | Qwen3.8-Flash-Next IQ3_XXS, one RTX 3060, 728 tokens: first token 10.3 s -> 8.9 s. 704 KiB copies 4.9 -> 9.9 GB/s (PCIe 3.0, DDR3) — [PR 650](https://github.com/RustingStudio/RustingStrata/pull/650) | same replies | S: a comparison run, or the change (+148 lines) as a patch on 1.9.0 |
| 2 | RustingStrata `--arena --pin --prefill-cpu` (CPU computes part of the missing experts while reading) | both; `--arena` (17 GB by the project's README) does not fit 16 GB of RAM, `--prefill-cpu` alone might | RTX 2080 SUPER 8 GB (also Turing), Flash-Next IQ3_XXS, 1,801 tokens: ~450 -> 646 tok/s over several commits; the one commit alone, at equal residency, 580.7 -> 640.8 (+10%) — [benchmarks](https://rustingstudio.com/strata/docs/benchmarks/) | can differ slightly | flags |
| 3 | Strata 0.2.37 or newer: Turing prompt defaults | RTX 2060 only | RTX 2060 SUPER 8 GB, Qwen4-35B-A3B 2-bit, 30,023 tokens + 128 output: 24.36 s -> 18.11 s, single runs — [issue 10236](https://github.com/Niko1221/Strata/issues/10236) | rounding changes | none, plus two variables by hand (below) |
| 4 | Write an int8 prompt GEMM for RustingStrata on `mma.m8n8k16` | RTX 2060 | none for this engine | like int8 on other cards | M, new kernel |
| 5 | llama.cpp for the RTX 2060 built with `CMAKE_CUDA_ARCHITECTURES=75`, for the GTX 1660 with `61-virtual` | each its own | 11x GTX 1660 SUPER, IQ3_XXS: native sm_75 build about 5x slower at reading than `61-virtual` — [issue 30524](https://github.com/ggml-org/llama.cpp/issues/30524) | same formats | build flag |
| 6 | Shorten tool output **before** it enters the chat, never edit old history | both | see the last but one section: editing history raised uncached reading by 608.5% — [arXiv 2610.34763](https://arxiv.org/abs/2610.34763) | agent quality must be checked | S, outside the engine |
| 7 | Strata staged-walk ring `STRATA_PREFILL_STAGE_GRP=256` for short turns | both | RX 9070 XT, Windows: reads of 650-2,560 tokens 14-19% faster, 33-38% with `STRATA_PREFILL_STAGED_SPARSE_EV=1`; 5,200 tokens unchanged — [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md) | same bytes | variable; borrowed 0.40 GiB of expert slots there |
| 8 | Fused top-k search (LiteTopK) for the sparse-attention index | both, long prompts | H100: search 36.6 -> 12.6 ms at 256K — [arXiv 2607.11976](https://arxiv.org/abs/2607.11976) | exact, per the authors | L |
| 9 | Fewer experts per prompt token | not recommended | on Qwen3.6-35B-A3B slower at 1.1-3.9K tokens (0.863-0.932 of the throughput) — [arXiv 2610.22454](https://arxiv.org/abs/2610.22454) | lossy | - |
| 10 | Better GDN kernels (cuDNN, SparseGDN) | not recommended for RustingStrata | GDN was 1.5% of GPU time in a 32K prompt on a GTX 1650 — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152) | - | L |

### Inferences
- **Why rank 1 could matter on the GTX 1660 PC (INFERENCE).** One IQ3_XXS matrix of 2048 x 512 is about 392 KiB and an expert about 1.2 MB, so each copy is above the 256 KiB from which 1.9.1 uses several threads. All 10,240 experts are about 12.3 GB. The reported 22,493 tokens in 61.5 s at `--chunk 512` are 44 chunks. If every chunk needed all of the roughly 80% of experts that are not on the card (my assumption), that would be about 430 GB, or 7 GB/s: an upper bound, but close enough to a bus or copy limit that copying has to be measured before any kernel is written.
- **Check first:** both versions print a "host-to-VRAM copy" rate at start. PR 650 says weights that are registered with the device skip the ring; then 1.9.1 gains nothing. If the line shows about 5 GB/s, rank 1 is the thing to try.
- **The project holds RustingStrata at 1.9.0** (AGENTS.md: no update without a new measurement on the GTX 1660 and the user's word). So 1.9.1 is a candidate for a side-by-side run at the fixed settings (UD-IQ3_XXS, 256K, `--kv q8 --kv-host all --chunk 512`, 22.5K tokens), not an update. PR 650 was measured directly against 1.9.0 and touches only the copy code, so it could also be a patch in `patches/rustingstrata/`.
- **16 GB of RAM (target PC):** the 12-14 GB of experts do not all stay in memory there. If reading waits for the SSD, more copy threads and faster kernels change little. That has to be measured on that PC; every figure in these notes comes from PCs with 31 GB or more, or does not state the RAM.
- **Order for the GTX 1660:** 1.9.1 (or the patch) against 1.9.0, then `--chunk 1024/2048`, then `--prefill-cpu`, then a profile per kernel. **For the RTX 2060:** the same, plus Strata with its Turing defaults, plus the int8 kernel if a profile shows that matrix products dominate.

### Gaps
- No source gives a speed for Qwen4-35B-A3B **UD-IQ3_XXS** on an RTX 2060 6 GB, with either engine.
- No comparison of 1.9.0 and 1.9.1 on a Turing card exists; 1.9.1 is the only newer release, published 27 December 11:43 — [releases](https://github.com/RustingStudio/RustingStrata/releases). The project's remark that newer versions are slower could not be confirmed or refuted.

## Which work speeds up low-bit matrix multiplication without tensor cores, and which with first-generation tensor cores?

### Takeaway
Without tensor cores the winning recipe is documented and already in RustingStrata: int8 activations with `__dp4a`, one small shared-memory buffer, no warp shuffles. For the RTX 2060 the gap is open: RustingStrata only uses fp16 there. No paper reports kernels for IQ3 code books on Turing.

### Cited Findings

**No tensor cores (GTX 1660)**
- PR 134 moved GTX 16 cards from the slow `m16n8k8` instruction to FMA on the CUDA cores. MEASURED, GTX 1660 SUPER at 1200 MHz, Qwen3.6-35B-A3B Q2_K_XL: 103 -> 214 tok/s at 4K, 88 -> 162 at 16K; decode unchanged — [PR 134](https://github.com/RustingStudio/RustingStrata/pull/134)
- PR 152 added the int8 `__dp4a` GEMM and packed fp16 attention. MEASURED on the same card by its tester: 214.0 / 161.5 / 121.4 -> 401.9 / 330.4 / 265.6 tok/s at 4K / 16K / 32K. On a GTX 1650 Max-Q a real 23,834-token prompt through the server rose from 86.2 to 277.7 tok/s — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)
- Speed per tensor type, GTX 1660 SUPER at 1200 MHz: **IQ3_XXS 1.33 -> 4.49 TFLOP/s**, Q6_K 1.27 -> 4.20, Q5_K 1.35 -> 3.92; IQ2_XS stayed at 1.47 on fp16 and reached 4.30 once sent to int8 — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)
- With IQ2_XS on int8 too: 560.8 / 419.4 / 312.6 tok/s — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152). That became the default for these cards — [PR 169](https://github.com/RustingStudio/RustingStrata/pull/169)
- Lessons of PR 152 for any new kernel on this chip: a single buffer (about 20.5 KiB) beat a prototype with 33 KB by about 10-18% per type; for query-key products plain FP32 was faster *and* more exact than fp16 pairs, because fewer registers were needed; unrolling less took head size 256 from 33.29 to 18.81 ms — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)
- The table in RustingStrata's own GPU page still lists 214 / 162 tok/s for the GTX 1660 SUPER, i.e. the state before PR 152 — [SUPPORTED_GPUS.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/SUPPORTED_GPUS.md)
- Strata has a `__dp4a` GEMM for dense prompt matrices (Q8_0, Q4_K, Q5_K, Q6_K), switched on by itself only for names containing "GTX 16"; `STRATA_PREFILL_DENSE_DP4A=0/1` overrides — [dense_dp4a_rule.hpp](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/prefill/dense_dp4a_rule.hpp)
- Code books in shared memory: Strata's `STRATA_EXPDEC` puts the activations and the IQ3_XXS/IQ3_S code books there. MEASURED, RTX 2080 Ti: IQ3_XXS gate/up takes 0.77-0.84x the time, bit-exact, but only +1.1% decode end to end — [EXPERTDEC.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/EXPERTDEC.md)
- llama.cpp on GTX 16: see rank 5. The one-line fix for the crash of `61-virtual` builds is in the project's llama.cpp already (read in the local `mmvq.cu`) — [issue 30524](https://github.com/ggml-org/llama.cpp/issues/30524)

**First-generation tensor cores (RTX 2060)**
- RustingStrata's table: sm_75 *with* tensor cores has `m16n8k8` in fp16 and **no** int8 GEMM; without them it has `__dp4a` — [SUPPORTED_GPUS.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/SUPPORTED_GPUS.md)
- The reason given by the author of that path is that `m16n8k16` and `m16n8k32` do not exist for int8 on Turing. MEASURED by them, RTX 2060 6 GB, Ryzen 5 7600X, Qwen3.6-35B-A3B Q2_K_XL, 8K window, one run: 236 / 1201 / 1443 tok/s at 512 / 2048 / 4096 tokens, decode 61-66 — [PR 6](https://github.com/RustingStudio/RustingStrata/pull/6)
- The smaller int8 form does exist: llama.cpp replaces one `m16n8k32` by four `m8n8k16` on Turing — [mma.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mma.cuh). Strata uses the same instruction for Turing — [dense_i8_tc.cu](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/kernels/cuda/dense_i8_tc.cu)
- Strata has fused int8 prompt kernels for Turing behind `STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1`. The guide says "Q2_0 pack only", but the source lists IQ3_XXS, IQ3_S, IQ2 and IQ4_XS gate/up as well, where they fit 64 KB of shared memory — [moe_fused_iq.cu](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/prefill/moe_fused_iq.cu), [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md)
- Do **not** use the tensor cores for single-token products: MEASURED on an RTX 2070, 0.45-0.77x the speed of the normal kernel — [bench report](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-09-30-tc-gemv-sm75/README.md)

**Papers**
- **BitPrefill** (Nov 2026): ternary weights and 4-bit activations on int4 tensor cores, scaling fused into the kernel. MEASURED: about 1.42x reading on an RTX 4090; at 2,048 tokens 60.1 µs per product against 183.0 (BF16) and 138.7 (BitBLAS). Needs activations trained for 4 bits and Ampere or newer — [arXiv 2611.26657](https://arxiv.org/abs/2611.26657)
- **35B MoE on a 2011 Tesla C2075** (6 GB, no tensor cores, no fp16, no `dp4a`): Qwen3.6-35B-A3B at 4 bits with half the experts removed. Time for 947 tokens: matrix products 47%, GDN 31%, attention 18%. Larger tiles in K and splitting the GDN over more blocks did not help — [arXiv 2606.24031](https://arxiv.org/abs/2606.24031)
- **User-schedulable approximations** (Nov 2026): generates kernels for 31 GGML formats including the IQ grids, but for Arm, x86 and Metal, not CUDA. Its CPU products for grid IQ formats had a median of about 2.9x over GGML on an Apple M3 Max where GGML has no tiled kernel — [arXiv 2611.17526](https://arxiv.org/abs/2611.17526)
- Abstract only: Tilus, a language for kernels of any bit width — [2504.12984](https://arxiv.org/abs/2504.12984); FLUTE, lookup-table quantized products — [2407.10960](https://arxiv.org/abs/2407.10960); FASQ, product quantization — [2605.04084](https://arxiv.org/abs/2605.04084); APT-LLM, arbitrary precision on tensor cores — [2508.19087](https://arxiv.org/abs/2508.19087)

### Inferences
- **GTX 1660 headroom (INFERENCE).** At 1200 MHz, 1,408 cores with one `dp4a` per clock would give about 13.5 TOPS, so 4.49 TFLOP/s is about a third of the peak. There is room, but the easy steps are taken.
- **Kernels alone cannot explain 366 tok/s (INFERENCE).** About 3 billion active weights are 6 GFLOP per token, or 1.3 ms at 4.49 TFLOP/s; measured are 2.7 ms per token. Roughly half the time is something else: attention, hyper-connections, copying, waiting for the CPU.
- **RTX 2060:** an int8 GEMM on `m8n8k16` is the clearest missing kernel in RustingStrata. `STRATA_GEMM_FMA=1` selects the CUDA-core path on any sm_75 card, but it gives up the tensor cores for attention too, so I expect it to be slower. Worth one A/B run, not a plan.
- **Project finding:** `bin/bun-engine build` compiles llama.cpp for `61-virtual;80-virtual` on every card. That is right for the GTX 1660. On an RTX 2060 it means code without tensor cores; there `75` should be compared.
- `STRATA_EXPDEC` is written for matrices of 2560 x 640 (Flash-Next). Qwen4-35B-A3B has 2048 x 512, so only the idea carries over.
- `STRATA_HMMA_GROUPED=1` is in Strata's table for RTX 20, but the kernel asks for about 92 KB of shared memory and checks the card's limit; with Turing's 64 KB it should decline.
- BitPrefill and other 4-bit-activation work does not carry over to a finished IQ3 file.

### Gaps
- No published speed for `STRATA_PF_FUSED_SM75` with IQ3_XXS. A source comment gives 0.45-0.57 against llama.cpp's MMQ for K-quants on an RTX 2080 Ti, but its wording does not say which side is faster.
- Not checked: whether the UD-IQ3_XXS file on Strata's Qwen4 engine reaches those fused kernels.
- NVIDIA's instruction reference was not opened; the `m8n8k16` statement rests on the two code bases.

## What speeds up MoE prompt reading with offloaded experts?

### Takeaway
Three things are measured to help: bigger chunks (experts are copied fewer times), faster host copies, and letting the CPU compute the rarely used experts of a chunk. Predicting experts does not help much, because a chunk needs most of them anyway.

### Cited Findings
- **Chunk size on a 6 GB card without tensor cores.** MEASURED on the Tesla C2075, 947 tokens: chunks of 256 / 512 / whole prompt took 51.9 / 40.7 / 35.0 s; copying fell from 7.2 to 3.6 to 1.8 s and the matrix products from 32.6 to 22.1 to 16.9 s. Pinned memory cut copying from 16.0 to 6.4 s — [arXiv 2606.24031](https://arxiv.org/abs/2606.24031)
- **Chunk size on a GTX 1660 SUPER**, 256K window, 4-bit cache, Qwen4-35B-A3B IQ2_XXS, 1300 MHz: cache in VRAM 315 tok/s reading; `--kv-host all` 321; the same with `--chunk 2048` 311, but decode 44.3 instead of 42.7 because 2,453 instead of 1,825 experts fit — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- `--chunk dynamic`: one arena, the prompt buffer grows out of the expert room for each prompt; the coldest experts go to a host buffer of up to a quarter of the RAM. 6,180 slots stayed on a 16 GB card against 6,060 with `--chunk 2048` — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- **CPU share, RustingStrata.** See rank 2. The authors write that reading there is bound by moving the missing experts over PCIe. The arena took about 45 GB of RAM for that larger model. A shorter prompt of 1,217 tokens with a fixed 10% share was slower (251 against 366 tok/s, one run each) — [benchmarks](https://rustingstudio.com/strata/docs/benchmarks/)
- **Streaming a chunk's missing experts** through three card slots (RustingStrata, DeepSeek V4.1, without CPU share): 83.3 -> 345.1 tok/s at 3.5K — [benchmarks](https://rustingstudio.com/strata/docs/benchmarks/)
- **CPU share, Strata.** `STRATA_PREFILL_CPU_SHARE_NT=32` lets the CPU take experts with up to 32 instead of 8 tokens. MEASURED, RTX 5090 on PCIe 4.0 x8 with 32 threads: 4,096 tokens 4,272 -> 1,828 ms, 8,192 tokens 4,455 -> 3,244 ms, slower from 16K — [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md)
- `STRATA_MTP_ROOM_MIN=TOKENS` lends the draft layer's 512 experts (about 675 MiB) to long prompts. Its author measured +17 to +23% on an RTX 2060 SUPER 8 GB — [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md). The maintainers' own note says "within noise" — [settings register](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/data/settings-register.json)
- **WiSP** (Jun 2026): for single-user *writing*, prefetching by prediction brought little and can hurt, because the bus is full; the authors call streaming natural when a batch needs nearly all experts. RTX 3090, up to 2.0x decode over static offload — [arXiv 2606.21868](https://arxiv.org/abs/2606.21868)
- **Fewer experts per prompt token** (Oct 2026): Qwen3-30B-A3B on an H100 at half the experts: first token 14% earlier at about 11K tokens, no gain at 2K. Quality stays within one F1 point only if about 4% of the tokens (instruction, question, template) keep all experts. On Qwen3.6-35B-A3B it was slower for short prompts and 2-8% faster at 32K — [arXiv 2610.22454](https://arxiv.org/abs/2610.22454)
- Abstract only: Layered Prefill says that cutting a prompt into chunks makes a MoE load the same experts again and again — [2510.08055](https://arxiv.org/abs/2510.08055); Ferry coordinates caching and prefetching for batches — [2612.14885](https://arxiv.org/abs/2612.14885); TideKV walks all chunks through one layer before the next, on the GPU — [2610.24499](https://arxiv.org/abs/2610.24499)

### Inferences
- The project starts 6 GB cards at `--chunk 512`. By the C2075 numbers that is the costly end. 2,048 lost only 3% of reading speed against the larger default on a GTX 1660 SUPER, while 512 is not in that table. So 1,024 and 2,048 should be tried first (`rusting tune` does).
- Strata's proposal for RTX 20 had five switches; the table in 0.2.44 holds `BF16_TC`, `SELECT_SIMT`, `PA_V2T` and three others, but not the two for the CPU share. On an RTX 2060 they can be set by hand: `STRATA_PREFILL_CPU_SHARE_MAX=6144 STRATA_PREFILL_CPU_SHARE_NT=32`. In the proposal that step took 20.08 s to 19.13 s.
- The CPUs in these reports have 16 cores or run 32 threads. The target PC has a Ryzen 7 5800X (8 cores), the tester's PC a Ryzen 5 2600 (6 cores), so expect less from the CPU share. The two switches of rank 2 that keep experts in RAM (`--arena`, `--pin`) are not for 16 GB.
- Layer-by-layer reading of the whole prompt (load each layer once) is the logical end of "bigger chunks". For Qwen4 it would need the activations of the whole prompt in memory, which is small, but also a rewrite of the prompt loop. No measurement for a 6 GB card.

### Gaps
- No paper was found that orders or groups tokens by expert to save copies on a single consumer card; engines already group by expert inside a chunk.
- Neither engine publishes the split between copying, products and attention for Qwen4 on these cards.

## What speeds up linear attention, state scans and the sparse-attention index?

### Takeaway
The GDN kernels are not the bottleneck in RustingStrata on these cards, so the many 2026 papers on them matter little here. The index search of the sparse layers grows with the length of the chat and is the better target, but only at long contexts.

### Cited Findings
- Profile of a 32K prompt in RustingStrata, GTX 1650 Max-Q, Qwen3.6: matrix products 51.4%, attention 45.0%, **GDN 1.5%** — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)
- With a plain token-by-token loop on the C2075 the GDN took 31% — [arXiv 2606.24031](https://arxiv.org/abs/2606.24031)
- **cuDNN Linear Attention** (Nov 2026, NVIDIA, [code](https://github.com/NVIDIA/cudnn-frontend)): one fused kernel, chunks of 64 tokens, blockwise 64 x 64 inverse from 8 x 8 blocks, K and Q stacked into one product. Up to 7.1x over the Triton reference on GB200. **Blackwell only** — [arXiv 2611.36424](https://arxiv.org/abs/2611.36424)
- The same paper explains why a chunk of 64 is chosen for GDN: larger ones need too many registers and the inverse grows quadratically — [arXiv 2611.36424](https://arxiv.org/abs/2611.36424)
- **SparseGDN** (Oct 2026): keeps about 29% of the state updates. GDN part 1.50-1.94x faster from 4K to 128K, RULER score +0.02 and -0.12 points on average (Qwen3.5-4B and 9B). Lossy; layers and projections around it not included — [arXiv 2610.41420](https://arxiv.org/abs/2610.41420)
- **Turing trap in Strata:** the chunked GDN kernel asked for 66,048 bytes of shared memory, Turing allows 65,536. Every prompt of 64 tokens or more ended the engine; with the workaround `STRATA_Q4_NO_CHUNK=1` an RTX 2060 6 GB read only about 100 tok/s. Fixed in 0.2.29 — [issue 8184](https://github.com/Niko1221/Strata/issues/8184). One reporter found chunking not faster than the fallback on sm_75 — [issue 8125](https://github.com/Niko1221/Strata/issues/8125)
- **LiteTopK / LiteDSA** (Jul 2026, [code](https://github.com/Heisenberg-Yin/LiteTopK)): scores and selection in one kernel with a running threshold, exact. H100, chunk 8,192: 2.90x at 256K, 3.38x at 1M; neighbouring tokens share their selected rows for another 1.7-1.81x on the attention itself — [arXiv 2607.11976](https://arxiv.org/abs/2607.11976)
- Strata's FP32 scorer for the index (`STRATA_SELECT_SIMT=1`) added about 6% at 32K on a Quadro RTX 8000 on top of `STRATA_BF16_TC=1` — [OLDER_GPUS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/OLDER_GPUS.md)
- With the cache in RAM, RustingStrata copies one layer's cache at a time into a VRAM pair for reading; if that pair does not fit, it reads over PCIe and says so at load — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- Abstract only, same topic: AttnEx, fewer index heads per layer — [2612.01233](https://arxiv.org/abs/2612.01233); LeanSparse, history read one layer at a time while reading prompts — [2611.04671](https://arxiv.org/abs/2611.04671); HiSparse, exact cache hierarchy — [2608.07009](https://arxiv.org/abs/2608.07009); PSA, predicts keys one layer ahead to prefetch them from RAM — [2612.40067](https://arxiv.org/abs/2612.40067)

### Inferences
- Even after the products and the attention became about twice as fast, the GDN would be around 3% of GPU time. Making it 1.9x faster would save under 2% (INFERENCE, from a Qwen3.6 profile).
- LiteTopK selects single tokens (DeepSeek's scheme). Qwen4's index works on blocks, so there are fewer candidates and probably less to gain. The transferable idea is "score, filter against a threshold and write only candidates", which also saves memory traffic on 192 GB/s.
- Check the RustingStrata load message about the VRAM pair on both cards; without the pair reading depends on PCIe.

### Gaps
- LiteTopK's text gives three different end-to-end factors (1.34, 1.35, 1.39) and still has a placeholder "XX"; treat its numbers with care. Its licence was not checked.
- No published numbers for RustingStrata's `STRATA_CUDA_QSA_GATHER` were found; its guide calls it experimental.
- No GDN or index paper reports a Turing card.

## Prefix caching, prompt compression and token dropping: what is reported for agents and code?

### Takeaway
On a slow-reading card the rule is: add, never rewrite. Keeping the prefix unchanged saves far more than deleting old tool output. Compressing before text enters the chat is the safe form; compressing history costs success in most tests.

### Cited Findings
- **Physical Cost of Context** (Oct 2026), mini-SWE-agent, 100 SWE-bench Verified tasks: keeping only the last five tool outputs cut prompt tokens by 33.3% but raised tokens that really had to be read by **608.5%** (10.0K -> 70.8K per task) and wall time by 36.9%; solved tasks 26 instead of 29 of 100. Break-even is near 55% prefix hits — [arXiv 2610.34763](https://arxiv.org/abs/2610.34763)
- Same paper: switching prefix caching on cut uncached reading by 67.7%. Giving the agent ten retrieved code blocks at the start cut model calls by 35.7% and wall time by 29.4%, with quality inside the set margin — [arXiv 2610.34763](https://arxiv.org/abs/2610.34763)
- **Beyond Token Savings** (Sep 2026), nearly 35,000 agent runs, among them Qwen3.5-35B-A3B. SWE-bench: the best policy used 0.57x the tokens and 0.79x the time at about equal success; plain summaries with similar savings lost 11 points. Terminal-Bench: 11 of 12 policies lost 5-13 points and most took 1.05-1.8x as long — [arXiv 2609.32961](https://arxiv.org/abs/2609.32961)
- Compressing later helped: raising the trigger from 10K to 20K tokens improved success for every method — [arXiv 2609.32961](https://arxiv.org/abs/2609.32961)
- State snapshots on a 6 GB card: a repeated prompt of 1,871 tokens fell from 78.4 s to 0.5 s; chat templates that rewrite earlier turns miss — [arXiv 2606.24031](https://arxiv.org/abs/2606.24031)
- RustingStrata 1.9.0 can reuse part of a prompt after an edit near its end (one slot): up to eight checkpoints within `--cache-ram`, about every 4,096 tokens. It keeps earlier think blocks by default, because dropping them forces a full read — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- Abstract only: Squeez, a 2B model that cuts tool output before the agent sees it, removes 92% of the tokens at 0.86 recall — [2604.04979](https://arxiv.org/abs/2604.04979); Compact-Bench, stable damage from summaries in 5-64% of tasks that the full history solved — [2610.31710](https://arxiv.org/abs/2610.31710); TokenGate, learned token dropping, needs training — [2610.26754](https://arxiv.org/abs/2610.26754)

### Inferences
- At 343-366 tok/s each rewritten 10,000 tokens cost about 28 seconds. So an agent should compact rarely and in one go, late, not a little on every turn.
- Shortening tool output with plain rules (last N lines, only matching lines) before it enters the chat keeps the prefix intact and needs no second model on a 6 GB card.
- An agent's `--cache-ram` should be large enough for its side requests (titles, summaries), otherwise the main chat is read again.

### Gaps
- Both agent studies ran on other hardware; the passages read do not name a card like these.
- No quality test of any compressor with Qwen4-35B-A3B in 3 bits was found.

## What do the RustingStrata and Strata repositories say about GTX 16 and RTX 20?

### Takeaway
For the GTX 16 almost all speed came from two pull requests (134 and 152, plus 169). For the RTX 20 Strata has had a tuned default table since 0.2.37; RustingStrata has no comparable work yet.

### Cited Findings

**RustingStrata** ([licence](https://github.com/RustingStudio/RustingStrata/blob/main/LICENSE.md): use and change allowed, keep the credit, do not sell it)

| Version | What matters for Turing |
|---|---|
| 1.8.2 | IQ2_XXS tables in shared memory for single-token products |
| 1.8.3 | better occupancy on sm_75; index gather while reading, opt-in |
| 1.8.8 | `STRATA_PLE_TILE`, less prompt memory for models with an n-gram table |
| 1.8.9 | **broken on GTX 16 and RTX 20**: kernels do not compile ([issue 636](https://github.com/RustingStudio/RustingStrata/issues/636), fix [PR 617](https://github.com/RustingStudio/RustingStrata/pull/617)) |
| 1.9.0 | compiles again on both; partial prompt reuse after an edit |
| 1.9.1 (27 Dec) | several copy threads ([PR 650](https://github.com/RustingStudio/RustingStrata/pull/650)); GPU memory ledger; the rest is mainly Gemma 4, RPC and fixes |

Source of the table: [releases](https://github.com/RustingStudio/RustingStrata/releases), [1.9.0...1.9.1](https://github.com/RustingStudio/RustingStrata/compare/v1.9.0...v1.9.1).

- On the GTX 1660 SUPER one draft (`--mtp 1`) gave +16% decode on Qwen4 IQ2_XXS (46.8 -> 54.1 tok/s); more drafts gained less — [SUPPORTED_GPUS.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/SUPPORTED_GPUS.md)
- `--vram-margin 256` instead of the default: +1-2% reading on a card without a display; 128 ran out of memory — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- n-gram table from the SSD: 400 instead of 424 tok/s on a 28K prompt, GTX 1660 SUPER, `--chunk 2048` — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md)
- `STRATA_MMQ` compares type names exactly; a lower-case list silently turns the int8 path off for every type — [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)

**Strata** (MIT)
- Default table for Turing with tensor cores in 0.2.44: `BF16_TC`, `SELECT_SIMT`, `PA_V2T`, `DQ_FAST`, `Q8_V70`, `HMMA_GROUPED`. GTX 16 cards are excluded by name — [nv_defaults.cpp](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/core/nv_defaults.cpp)
- `STRATA_BF16_TC=1` alone took the RTX 2060 SUPER from 24.36 to 20.08 s — [issue 10236](https://github.com/Niko1221/Strata/issues/10236). On a Quadro RTX 8000 it gave +20-34% reading and changed 3 of 9 replies — [OLDER_GPUS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/OLDER_GPUS.md)
- 2x RTX 2080 Ti, Flash-Next IQ3_XXS, 77K tokens: 1,791 -> 2,614 tok/s from 0.1.43.1 to 0.1.45 with `BF16_TC`, `SELECT_SIMT` and `SM75_PERF`; `SM75_PERF` alone +6.7% and byte-identical in 30 of 30 replies — [issue 3056](https://github.com/Niko1221/Strata/issues/3056)

### Inferences
- For the RTX 2060 Strata looks like the stronger starting point today, because its Turing work was measured on an RTX 2060 SUPER. With Strata the user should not set the table's switches again, only the two for the CPU share.
- The RTX 2060 may be the card with more unused speed in RustingStrata: PR 6 calls its own path "not the fastest thing on earth", and no later release note names an RTX 20 kernel.
- `STRATA_SM75_PERF=0` must not be set on an RTX 2060: it also removes the default table.

### Gaps
- Issues and pull requests were searched, not read one by one; the GitHub API was closed for this repository in this session. Forks were not searched.
- [Issue 468](https://github.com/RustingStudio/RustingStrata/issues/468) names an RTX 2070 SUPER with a GTX 1660 SUPER and exactly this file (UD-IQ3_XXS); only its hardware list was seen, not the problem.
- About 32 web calls were used, slightly over the limit.
