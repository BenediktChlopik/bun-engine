# Faster writing by drafting when most experts are outside VRAM (researched 2026-12-27)

Reading depth is marked on each entry. **[read]** = method and result passages of the paper opened through the Firecrawl paper reader (not every page).
**[abstract]** = abstract only, so treat the number as the authors' headline. "Exact" = the authors state that the output matches the target model.
"This card" = GTX 1660 6 GB or RTX 2060 6 GB. No source below was measured on either card, and no paper below reports a Turing card (sm_75).
Speed factors come from different models, baselines and engines. They do not multiply.

## Which papers help most in this situation, ranked?

### Takeaway
Best fit: drafting with the experts that already sit in VRAM (CCAMoE), a draft length chosen by expert cost (SpecFit, EVICT), and, if small quality changes are acceptable, pruning only experts that are not in VRAM (LuckySpec CoPrune-Cost, AcceptMoE). Before any of that, check where the MTP head's own experts are computed: two independent llama.cpp reports on the same model found that this alone decided whether MTP helped.

### Cited Findings

**0. First check, not a paper: placement of the MTP head** (independent user measurements, Qwen4-35B-A3B, llama.cpp)
- 16 GB Pascal card, UD-Q5_K_M, `--cpu-moe` plus a 7,168 MiB expert cache: built-in MTP at depth 2 gave 17-21 tok/s against 17.4-21.6 without MTP, so no gain. With the MTP head loaded as a separate file (and `-ub 2048`) it gave 21-26, against 16-19 for the same setting without that file. Acceptance was the same (about 0.60). The poster's reading: `--cpu-moe` also sends the experts of the built-in head to the CPU — [llama.cpp discussion 33910](https://github.com/ggml-org/llama.cpp/discussions/33910)
- 2x RTX 3060, old 6-core CPU without AVX2, DDR3 at about 25.6 GB/s, Vulkan backend, 3.62 bpw file: MTP drafter on the CPU cost 20-50 % speed. Drafter (Q4_K_M, 1.18 GiB) in VRAM with `--spec-draft-p-min 0.5`: 12.77 against 10.73 tok/s (+19 %, paired) — [llama.cpp issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- The same reporter later measured a paired case with 10 layers on the CPU where MTP lost 7.2 % although the drafter was in VRAM, and warns that runs from different sessions are not comparable — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- The posts are user reports; the author of the issue says the text is AI-assisted, and the commenter says an agent posts for the operator — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)

**1. CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE** (Nov 2026) **[read]**, exact. (The README already has a short entry, section 5 of "Research ideas"; the numbers below are the detail.)
- Idea: the model drafts for itself using only experts already in VRAM; the draft pass also shows which experts the check will need, and these are loaded while drafting continues; the draft length follows cost. No draft model in VRAM — [arXiv 2611.28550](https://arxiv.org/abs/2611.28550)
- Hardware: RTX 4090 (PCIe 4.0) and **RTX 3080 10 GB on PCIe 3.0 x16** with a Xeon Gold 5218R, 16 CPU threads, batch 1. Models Qwen3-30B-A3B and DeepSeek-V2-Lite in 16 bit — [arXiv](https://arxiv.org/abs/2611.28550)
- RTX 3080: 1.34x over KTransformers on Qwen3-30B, 1.20-1.24x on DeepSeek. RTX 4090: 1.78-2.33x over the best baseline — [arXiv](https://arxiv.org/abs/2611.28550)
- Few experts resident still draft usefully: with 12.5 % resident, 2.28 accepted tokens per round out of 8 proposals; with 31.25 %, 4.75 — [arXiv](https://arxiv.org/abs/2611.28550)
- At a 12 GB budget the best fixed length on Qwen3-30B is **one** draft token; going from 1 to 4 makes each token 26.0 % slower. Token acceptance there is 77.5 % — [arXiv](https://arxiv.org/abs/2611.28550)
- Ablation: cache-only drafting without CUDA graphs was slower than no drafting. Graph replay then cut time per token by 62.4 %, draft-guided loading by a further 56.8 %, the length controller by only 1.1 % (Qwen, RTX 4090) — [arXiv](https://arxiv.org/abs/2611.28550)
- Code: no link seen in the passages read.

**2. LuckySpec, new facts beyond the README** (Dec 2026) **[read: appendix C]**, lossy
- Closest published match to this case: Strata, Qwen4-35B-A3B, VRAM expert cache cut to 5,120 slots (about half of all experts) on a 24 GB L4. Plain decoding 58.3 tok/s; unpruned drafting 84.2; pruning that spares resident experts (CoPrune-Cost-Hi) 89.7 with PCIe misses per layer down from 1.20 to 0.24, GSM8K 96 % as before — [arXiv 2612.19204](https://arxiv.org/abs/2612.19204)
- Pruning that ignores residency was faster (95.0) but dropped GSM8K from 96 to 86 % — [arXiv](https://arxiv.org/abs/2612.19204)
- Strata's own tail skip (rank 7) reached 86.6 tok/s with 98 % GSM8K and left the misses at 1.22 — [arXiv](https://arxiv.org/abs/2612.19204)
- The file was UD-Q4_K_M, not IQ3_XXS; the L4 is sm_89 with 300 GB/s — [arXiv](https://arxiv.org/abs/2612.19204)
- The official MTP head (2.01 GB) fell below plain decoding from 6 drafts on (52.4 against 59.6 tok/s at 7) — [arXiv](https://arxiv.org/abs/2612.19204)
- Code: [larryllr/LuckySpec](https://github.com/larryllr/LuckySpec), Apache-2.0, with a Strata patch named for sm_89 (state taken from the project's own notes, not re-checked today).

**3. AcceptMoE** (Aug 2026) **[read]**, lossy
- Idea: like expert pruning, but weighted by how likely each draft position survives, with an expert count that sets itself, and removing non-resident experts first — [arXiv 2608.02989](https://arxiv.org/abs/2608.02989)
- RTX 5090, 48 expert slots per layer, SGLang, batch 1: 2.06x over EAGLE-3 with the same offload, 73.6-77.1 % less host-to-GPU traffic. Average accuracy 0.27 points lower than unpruned drafting — [arXiv](https://arxiv.org/abs/2608.02989)
- The residency part alone gave 4.6-15.1 % throughput; single task pairs moved by -1.83 to +1.22 points — [arXiv](https://arxiv.org/abs/2608.02989)
- Code: none seen in the passages read.

**4. SpecFit, new facts beyond the README** (Oct 2026) **[read]**, exact
- The gain grows as the cache shrinks: 21.6 % over EAGLE-3 with 48 slots per layer, 29.2 % with 12 slots (of 128 experts; summarization, A100 40 GB) — [arXiv 2610.15417](https://arxiv.org/abs/2610.15417)
- RTX 4090, 32 slots, GSM8K: plain 4.24 tok/s, EAGLE-3 6.05, SpecFit 6.70, all with the cache — [arXiv](https://arxiv.org/abs/2610.15417)
- **Important limit:** the measured runs took each draft token's experts from a list recorded beforehand, outside the timer. The repository says this does not establish end-to-end speed with a real predictor — [GitHub](https://github.com/Chlience/SpecFit)
- A simulated predictor with 60 % accuracy lost almost nothing (2.26x instead of 2.27x over plain decoding) — [arXiv](https://arxiv.org/abs/2610.15417)
- Code: Apache-2.0, own Python engine — [GitHub](https://github.com/Chlience/SpecFit)

**5. EVICT: Making Every Verified Token Count** (May 2026) **[read]**, exact
- Idea: cut the draft before the check where expected gain per measured check time peaks. Needs only drafter scores plus a cost table profiled once, no expert prediction — [arXiv 2605.00342](https://arxiv.org/abs/2605.00342)
- Qwen3-30B-A3B: 74.7 % fewer tokens checked, 32.5 % fewer experts, 26.6 % less check time; average 1.21x over EAGLE-3 across models — [arXiv](https://arxiv.org/abs/2605.00342)
- Confidence-only cut-offs were consistently worse than the cost-aware one. In eager mode without CUDA graphs EVICT was slightly slower than EAGLE-3, because its CPU arithmetic ate the gain — [arXiv](https://arxiv.org/abs/2605.00342)
- All-in-GPU serving in SGLang, not offload. Code: none seen in the passages read.

**6. S2-MoE** (Aug 2026) **[read]**, exact mode possible, expert reuse is lossy
- Idea: the model drafts for itself with 1-3 experts per token instead of 4-8, shares its KV cache with the draft, grows the draft tree only where it pays for its experts, and can steer the check towards experts already loaded — [arXiv 2608.15018](https://arxiv.org/abs/2608.15018)
- Jetson Orin 1.3-5.3x and RTX 4090 with offload 1.2-2.9x over plain decoding — [arXiv](https://arxiv.org/abs/2608.15018)
- Code: llama.cpp fork, MIT, branches for Orin (sm_87) and RTX 4090 (sm_89). Experimental support for **Qwen3.5-MoE** and Qwen3-Next with their hybrid memory, with exact and approximate modes; GPU comparisons so far cover only 32-64 output tokens — [GitHub](https://github.com/angerybob/S2-MoE)
- The same repository reports that DFlash and Domino drafts often did not beat plain decoding under offload (Jetson: DFlash 1.23-1.32x, Domino 0.82-0.87x) — [GitHub](https://github.com/angerybob/S2-MoE)

**7. MoE-SpAc** (Mar 2026, updated Oct 2026) **[read]**
- Idea: uses the drafted tokens to decide which experts the GPU computes and which the CPU computes — [arXiv 2603.09983](https://arxiv.org/abs/2603.09983)
- **RTX 4060 8 GB**, Qwen3-30B-A3B with Qwen3-1.7B as drafter: 15.46 tok/s; llama.cpp 11.36 without and 11.70 with drafting — [arXiv](https://arxiv.org/abs/2603.09983)
- Code: llama.cpp fork; Qwen, GLM and Kimi models; the README names no licence and requires editing the model loader — [GitHub](https://github.com/lshAlgorithm/MoE-SpAc)

**8. Expert Bytes, Kernel Bandwidth and the Best Draft Length** (Oct 2026) **[read]**, analysis plus kernel choice
- Reading a shared expert only once per check is not automatically faster: that kernel had lower effective bandwidth on every engine and model tested, so it paid off only from 5-8 tokens per check or never — [arXiv 2610.34440](https://arxiv.org/abs/2610.34440)
- llama.cpp CUDA (RTX 4070 Ti SUPER named for the gpt-oss runs) uses the matrix-vector kernel for 2-8 tokens and the shared-read kernel from 9 — [arXiv](https://arxiv.org/abs/2610.34440)
- One author, manuscript drafted with AI agents; code only on request — [arXiv](https://arxiv.org/abs/2610.34440)

**9. AdaSpark** (Oct 2026) **[read]**
- Idea: learns while running how long a check of each width takes and how likely each draft is, and lets n-gram drafts compete for the same slots. No profiling step — [arXiv 2610.05774](https://arxiv.org/abs/2610.05774)
- On its MoE target (32 experts, 4 active, model in memory) it only ties the best fixed width (8); other widths from 4 to 16 were 5-14 % slower. The acceptance model and n-gram drafts together added 1.8 % there — [arXiv](https://arxiv.org/abs/2610.05774)
- One device only; the text points to an Apple laptop. Code: [zeraix/imparo](https://github.com/zeraix/imparo) (licence not checked).

**10. BigMoMo** (Sep 2026) **[read]**, lossy, only for the case that experts come from the SSD
- Phones, experts in flash: pruning draft branches cut time per token by 18 %, pruning experts as well by 23 % in total; GSM8K, HumanEval and MMLU-Pro fell by 0.05-0.18 points — [arXiv 2609.14643](https://arxiv.org/abs/2609.14643)
- No code link seen in the passages read.

**11. DraftExpert, new facts beyond the README** (Jul 2026) **[read]**, exact, needs training
- RTX 4090 with experts on the CPU: 1.36x (2.19 to 2.99 tok/s) and 1.29x (1.94 to 2.50). The 1.45x average includes a phone — [arXiv 2607.24434](https://arxiv.org/abs/2607.24434)

**Not a fit, so ranked last**
- SpecMoEOff (Aug 2025) **[read]**: built for many requests at once on 24 GB cards with 190-250 GB of RAM, Mixtral-8x7B; more VRAM hardly helped — [arXiv 2508.21706](https://arxiv.org/abs/2508.21706)
- Specter **[abstract]**: keeps a quantized copy of the model on the GPU; 1.50x average over the prior system; [code](https://github.com/wwwwwf/specterasplos) — [arXiv 2511.14102](https://arxiv.org/abs/2511.14102)
- MoE-Suika **[abstract]**: sends only the difference between a resident quantized draft and the full weights; 1.07-1.51x — [arXiv 2612.32217](https://arxiv.org/abs/2612.32217)
- RIVET **[abstract]**: self-drafting with fewer experts, exact, up to 1.55x; offload not mentioned in the abstract — [arXiv 2612.01990](https://arxiv.org/abs/2612.01990)
- SpecMoE **[abstract]**: training-free self-drafting with CPU offload, up to 4.30x throughput, aimed at large batches — [arXiv 2604.10152](https://arxiv.org/abs/2604.10152)
- SP-MoE **[abstract]**: loads predicted experts while drafting, 1.07-3.5x — [arXiv 2510.10302](https://arxiv.org/abs/2510.10302)

### Inferences
- Carry-over by card (my judgement; the ideas are scheduling and selection, so none needs tensor cores or BF16):

| Idea | GTX 1660 | RTX 2060 | Why |
|---|---|---|---|
| MTP head placement and confidence cut-off | yes, check first | yes, check first | costs VRAM: a 1.18 GiB head displaces about 9 % of all experts |
| Cache-only drafting (CCAMoE) | plausible, unproven | plausible, more likely | needs no VRAM, but every draft token runs all 40 layers on the GPU |
| Cost-aware length (SpecFit, EVICT) | yes | yes | mostly protects against loss; best length is likely 1-2 |
| Residency-aware pruning (LuckySpec, AcceptMoE) | yes, lossy | yes, lossy | saves exactly the slow experts |
| S2-MoE code | needs an sm_75 build, untested | same | llama.cpp fork, not RustingStrata |
| Separate draft model (MoE-SpAc) | no | no | takes VRAM that experts need |
| Quantized full copy in VRAM (Specter, MoE-Suika) | no | no | about 14 GB of experts at 3 bit do not fit in 6 GB |

- About 14 GB over 40 x 256 experts is about 1.4 MB per expert, so 1 GiB of VRAM holds roughly 7-8 % of them.
- CCAMoE's 1.34x on the RTX 3080 compares whole engines (expert cache, CUDA graphs and drafting against KTransformers). RustingStrata already has a cache, so the drafting share will be smaller.
- LuckySpec's half-cache test suggests the size to expect from exact-quality pruning: 84.2 to 89.7 tok/s is about +6.5 %. With far fewer resident experts the effect could be larger or smaller; nobody has measured it.

### Gaps
- No paper found that measures drafting on a GTX 16, RTX 20 or any 6 GB card.
- No licence check was possible for imparo, Specter and MoE-SpAc beyond what is stated. The GitHub API was not available in this session.

## Why does drafting gain so little here, and which papers address exactly that?

### Takeaway
Checking several tokens at once needs the union of their experts, and the added experts are mostly the rare ones that are not in VRAM. For Qwen4-35B-A3B the published union is 16.9 experts per layer at 2 drafts and 24.2 at 4, against 8 for one token. Unless many drafts are accepted, the extra expert work eats the gain.

### Cited Findings
- Distinct experts per layer and check on Qwen4-35B-A3B: 16.94, 24.22 and 30.87 for 2, 4 and 6 drafts — [LuckySpec](https://arxiv.org/abs/2612.19204)
- With offload on an RTX 5090, unpruned drafting moved 2,394 MiB per output token against 888 for plain decoding (Qwen3-30B), the cache hit rate fell from 81.0 to 73.0 %, and 65-78 % of the time went into waiting for experts. Drafting was slower than plain decoding in 7 of 8 Qwen cases — [AcceptMoE](https://arxiv.org/abs/2608.02989)
- EAGLE-3 without an expert cache reached 0.90x of plain decoding on summarization. It checked seven drafts per round and 1.54 were accepted — [SpecFit](https://arxiv.org/abs/2610.15417)
- Checking a fixed block of drafts cost 2.35-2.55x one normal step on an RTX 4090 with offloaded experts; with cost-aware truncation 1.48-1.52x, with early loading as well 1.25-1.28x — [DraftExpert](https://arxiv.org/abs/2607.24434)
- Experts, not tokens, set the check time: adding a term for distinct experts raised the fit of a cost model from 0.78 to 0.92 **[abstract]** — [Routing the Speculation](https://arxiv.org/abs/2612.32635)
- An offline oracle study finds a simple local rule: keep a draft only while its added cost is justified by its added expected progress **[abstract]** — [The Limits of Speculation](https://arxiv.org/abs/2609.22156)

| Approach | Papers | Exact? |
|---|---|---|
| Draft length by cost | [EVICT](https://arxiv.org/abs/2605.00342), [CCAMoE](https://arxiv.org/abs/2611.28550), [AdaSpark](https://arxiv.org/abs/2610.05774) | yes |
| Drafts chosen by shared experts | [SpecFit](https://arxiv.org/abs/2610.15417), [S2-MoE](https://arxiv.org/abs/2608.15018) | yes |
| Pruning experts during the check | [LuckySpec](https://arxiv.org/abs/2612.19204), [AcceptMoE](https://arxiv.org/abs/2608.02989), [MoE-Spec](https://arxiv.org/abs/2602.16052) (10-30 % over EAGLE-3, abstract), [BigMoMo](https://arxiv.org/abs/2609.14643) | no |
| Drafting with resident experts only | [CCAMoE](https://arxiv.org/abs/2611.28550) | yes |

### Inferences
- Simple break-even model (mine). A step has a share *f* that grows with the number of distinct experts; the rest is fixed. Acceptance *a* per token is constant, drafting is free, and the added experts cost the same as the others. The last two assumptions are too kind, so real gains are lower. Expert counts from LuckySpec:

| Drafts | a = 0.6, f = 0.5 | a = 0.6, f = 0.7 | a = 0.6, f = 1.0 | a = 0.8, f = 0.7 | a = 0.9, f = 0.7 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.26x | 1.10x | 0.93x | 1.37x | 1.52x |
| 4 | 1.14x | 0.95x | 0.76x | 1.39x | 1.69x |
| 6 | 1.00x | 0.81x | 0.63x | 1.32x | 1.74x |

- So "next to nothing" for MTP is what this model gives at about 60 % acceptance when expert work dominates. Long drafts pay only on very predictable text. One or two drafts is the sensible default here.
- The useful measurement is *f* on the card itself: the share of a step spent on experts outside VRAM.

### Gaps
- *f* and the hit rate for RustingStrata on these cards are not known. The union counts are for UD-Q4_K_M text on an L4, not for IQ3_XXS.

## Which cheap drafters cost no VRAM, and what acceptance do they report?

### Takeaway
Text lookup (n-gram) costs no VRAM and is excellent for near-copies, weak otherwise. The MTP head costs 1.2-2 GB of VRAM; on Qwen4-35B-A3B about 60 % of its drafts are accepted at depth 2 and 42-50 % at depth 3. Published gains on prose are close to zero.

### Cited Findings
- **MTP on Qwen4-35B-A3B:** 62 % acceptance and 1.22x with up to 2 drafts, 50 % and 1.14x with 3 (UD-Q4_K_M, Apple M4 Pro) — [model page](https://ollama.com/pierreprudh/qwen4-35b-a3b-mtp)
- About 0.60 at depth 2 and 0.42 at depth 3 on a 16 GB Pascal card; depth 3 was slower (15.6-16.7 tok/s) — [discussion 33910](https://github.com/ggml-org/llama.cpp/discussions/33910)
- 63 % on a V100 16 GB with IQ3_XXS and a 3,456 MiB expert cache: 30.7 to 41.2 tok/s (+30 %), at 1.67 GB of VRAM. There the GPU computed all experts — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- A cut-off at 0.5 drafter confidence raised acceptance from 37 to 67 % and speed from 6.25 to 6.80 tok/s; 0.3 and 0.7 were both worse than 0.5 — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- Quantizing the drafter from BF16 to Q4_K_M did not lower acceptance (36.2 to 37.1 %) — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- **Code against prose, MTP:** on Qwen3.6-35B-A3B gains on code and rewrites with up to 3 drafts; prose +3 % with 1 draft, +0.3 % with 3 (a fork's documentation) — [llama-tq docs](https://llama-tq.com/docs/speculative-decoding)
- **Code against prose, EAGLE-3** on Qwen3-30B-A3B, accepted tokens per round: HumanEval 4.57, GSM8K 4.64, MT-Bench 3.46, question answering 3.07, summarization 2.95 — [EVICT](https://arxiv.org/abs/2605.00342)
- **N-gram lookup:** once a match exists, the first token is accepted at 0.88 on code edits (0.76 on a general benchmark), rising to 0.97 (0.96) by the fifteenth. Speed 7.42x on near-copies, 1.80x on heavy rewrites. Qwen3-4B, a dense model fully on the GPU, 4 requests — [Hybrid Spark](https://arxiv.org/abs/2611.05611) **[read]**
- **N-gram on an MoE:** drafts from text alone accepted at 40 %, from the neural drafter alone 46 %, from both agreeing 72 % — [AdaSpark](https://arxiv.org/abs/2610.05774)
- **Memory-based CPU drafter** (Olifant): under 0.3 ms per prediction on the CPU, no VRAM, 38.1 % acceptance on legal text it was built for, 1.25x with a KV-cached target **[abstract]** — [arXiv 2611.16714](https://arxiv.org/abs/2611.16714)
- **Graft** fills pruned draft positions with looked-up text, training-free and exact, up to 21.8 % over EAGLE-3 on Qwen3-235B **[abstract]** — [arXiv 2605.20104](https://arxiv.org/abs/2605.20104)
- **Self-drafting with fewer experts:** 1 expert per token gives 22 % acceptance, 3 give 44-46 % — [DraftExpert](https://arxiv.org/abs/2607.24434)

### Inferences
- "Both agree" is a cheap signal: extend the draft only when the MTP head and the text match propose the same token, otherwise stop at one. The project's DraftBridge patch is the natural place to test it.
- N-gram drafts should start only after a long match and then be long, because the first token is the weakest and the later ones are the safest.
- The MTP head competes with experts for VRAM. On 6 GB a distilled or smaller-vocabulary head matters more than on 24 GB.

### Gaps
- No acceptance figures found for agent sessions on Qwen4-35B-A3B at 3 bit.
- No paper found on MTP drafting computed on a modern AVX2 CPU next to CPU experts. The one measured case (old CPU, no AVX2) was negative.

## Which results were measured on consumer or low-VRAM cards with offload?

### Takeaway
The smallest card in any paper is an RTX 4060 8 GB (MoE-SpAc: 15.46 against 11.36 tok/s). The closest link speed is an RTX 3080 10 GB on PCIe 3.0 (CCAMoE: 1.34x over KTransformers). Nothing was measured at 6 GB.

### Cited Findings

| Source | Card, link | Model, weights | Plain or baseline | With the method |
|---|---|---|---|---|
| [MoE-SpAc](https://arxiv.org/abs/2603.09983) | RTX 4060 8 GB | Qwen3-30B-A3B, drafter 1.7B | llama.cpp 11.36 tok/s (11.70 with drafting) | 15.46 |
| [CCAMoE](https://arxiv.org/abs/2611.28550) | RTX 3080 10 GB, PCIe 3.0 x16 | Qwen3-30B-A3B, 16 bit | KTransformers | 1.34x |
| [CCAMoE](https://arxiv.org/abs/2611.28550) | RTX 4090 held to 12 GB | the same | KTransformers | 1.33x |
| [SpecFit](https://arxiv.org/abs/2610.15417) | RTX 4090, 32 of 128 experts per layer | Qwen3-30B-A3B | 4.24 tok/s; EAGLE-3 6.05 | 6.70 (experts known beforehand) |
| [DraftExpert](https://arxiv.org/abs/2607.24434) | RTX 4090, experts on the CPU | DeepSeek-V2-Lite, BF16 | 2.19 tok/s | 2.99 |
| [AcceptMoE](https://arxiv.org/abs/2608.02989) | RTX 5090, 48 of 128 experts per layer | Qwen3-30B-A3B, BF16 | EAGLE-3 | 2.06x (mean over three models) |
| [LuckySpec](https://arxiv.org/abs/2612.19204) | L4 24 GB, half of the experts | Qwen4-35B-A3B, UD-Q4_K_M, Strata | 58.3 tok/s; drafting 84.2 | 89.7 |
| [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485) (user) | V100 16 GB | Qwen4-35B-A3B, IQ3_XXS | 30.7 tok/s | 41.2 with MTP |
| [discussion 33910](https://github.com/ggml-org/llama.cpp/discussions/33910) (user) | Pascal 16 GB | Qwen4-35B-A3B, UD-Q5_K_M | 16-19 tok/s | 21-26 with a separate MTP file |

### Inferences
- Several baselines are slow in absolute terms (2-6 tok/s, 16-bit weights over PCIe). RustingStrata already writes 28-32 tok/s with 3-bit experts, so its expert transfers are much smaller and the published factors will not carry over in full.
- The 28-32 tok/s baseline comes from a Ryzen 5 2600 with 31 GiB of RAM (README, "User reports" 1.1), not from the Ryzen 7 5800X with 16 GB. The expert share of a step will differ on the target PC.

### Gaps
- CCAMoE gives no share of resident experts for its 10 GB and 12 GB runs in the passages read.

## What is the code state?

### Takeaway
Only LuckySpec has a Strata implementation. S2-MoE and MoE-SpAc are llama.cpp forks. No paper with a RustingStrata implementation was found; the project's own SpecFit and DraftBridge patches appear to be the only ones, and they have never run on a card.

### Cited Findings

| Paper | Code | Engine | Licence |
|---|---|---|---|
| LuckySpec | [repo](https://github.com/larryllr/LuckySpec) | Strata patch (sm_89) and others | Apache-2.0 (from project notes) |
| S2-MoE | [repo](https://github.com/angerybob/S2-MoE) | llama.cpp fork (sm_87, sm_89) | MIT |
| MoE-SpAc | [repo](https://github.com/lshAlgorithm/MoE-SpAc) | llama.cpp fork | none named in the README |
| SpecFit | [repo](https://github.com/Chlience/SpecFit) | own Python engine, Docker | Apache-2.0 |
| AdaSpark | [repo](https://github.com/zeraix/imparo) | own engine (imparo) | not checked |
| Specter | [repo](https://github.com/wwwwwf/specterasplos) | not checked | not checked |
| CCAMoE, AcceptMoE, EVICT, BigMoMo | no link seen in the passages read | custom or SGLang | - |
| Expert Bytes | on request from the author | modified llama.cpp, MLX | - |

- llama.cpp has the switches needed to test the placement question today: `--spec-draft-ngl`, `--spec-draft-device`, `--spec-draft-p-min`, `--spec-draft-n-max`. A pull request that only adds a warning is open (34774) — [issue 34485](https://github.com/ggml-org/llama.cpp/issues/34485)
- An open Strata feature request asks for loading experts during MTP drafting; it notes that sm_75 has no `cp.async` and that the fused MoE prompt kernels ship for sm_86, 89 and 120 only — [Strata issue 11146](https://github.com/niko1221/strata/issues/11146)

### Inferences
- Cheapest order to try on the GTX 1660: (1) log acceptance, distinct experts and misses per check; (2) MTP with 1 draft against 2, and the head's experts on the GPU against the CPU; (3) the existing `--specfit` and `--bridge` switches; (4) residency-aware pruning, opt-in; (5) cache-only drafting, only if (1) shows that misses dominate.

### Gaps
- Whether RustingStrata 1.9.0 computes the MTP head's experts on the GPU or the CPU was not checked. Its source is not in this checkout (empty submodule folder).
- A llama.cpp proposal on draft stopping (discussion 33229) was seen by title only.

## What negative results and limits are reported?

### Takeaway
Drafting on offloaded MoE models often loses. It fails with long fixed drafts, a drafter on a busy CPU, self-drafting that loads extra experts, and pruning that ignores what is in VRAM.

### Cited Findings
- Self-drafting with 1-3 experts per token was slower than plain decoding with experts loaded over PCIe (1.19 against 2.19 tok/s, RTX 4090) — [DraftExpert](https://arxiv.org/abs/2607.24434). S2-MoE reports gains from a related design with shared KV cache and cost control — [arXiv](https://arxiv.org/abs/2608.15018). The two disagree and use different engines and setups.
- Qwen3-30B-A3B drafted by a 0.6B model on llama.cpp Metal: plain decoding was fastest on 33 of 37 prompts; median 0.877x with 1 draft, 0.517x with 8 — [Expert Bytes](https://arxiv.org/abs/2610.34440)
- Loading predicted experts early did not help single-request decoding on an RTX 3090, because PCIe itself was the limit **[abstract]** — [WiSP](https://arxiv.org/abs/2606.21868). CCAMoE reports a large gain from loading during drafting on PCIe 4.0 — [arXiv](https://arxiv.org/abs/2611.28550)
- Fixed expert budgets do not transfer: the best budget for one model cost another 9.1 points on the same task — [AcceptMoE](https://arxiv.org/abs/2608.02989)
- Several requests at once make it worse: in Strata on the L4, unpruned drafting lost 7.5 % with 4 and 10.9 % with 8 requests — [LuckySpec](https://arxiv.org/abs/2612.19204)
- Selection logic on the CPU can cancel its own gain when CUDA graphs are not used — [EVICT](https://arxiv.org/abs/2605.00342), [CCAMoE](https://arxiv.org/abs/2611.28550)

### Inferences
- WiSP and CCAMoE probably differ because early loading helps only while the link would otherwise be idle. On PCIe 3.0 with misses already queued, expect little from it.
- Any lossy pruning needs its own quality test at 3 bit. The accuracy checks on Qwen models that I read used 4-bit (LuckySpec on Strata) or 16-bit weights (AcceptMoE).

### Gaps
- No long-session (256K window) results for any of these methods were found in the passages read.
