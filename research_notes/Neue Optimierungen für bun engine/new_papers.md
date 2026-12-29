# New papers for faster MoE on a 6 GB card with 16 GB of RAM (as of 29 December 2026)

How this was read: 14 web calls (6 searches, 8 pages opened), Firecrawl not used. Each page was read through WebFetch, whose answer is an extract made by a small model, not the page's own text. Check a number at its source before it goes into a README.
"Whole page" means the extract had no cut; "first part" means only the first 100,000 characters were seen. Nothing was downloaded or run. "Estimate" always means mine.

**Result in one line:** six papers and one engineering report are new to the project. None promises a large gain on this PC. Only one paper (EStream) is from the September to December window; the other five are older ones that the project had not listed.

## What does the project already know?

### Takeaway
The README, `reports/` and `research_notes/` name 467 different arXiv numbers. Most of what the searches returned for this topic was already there, so the new list is short.

### Cited Findings
- Search hits left out because the project has them: 2510.08055 (Layered Prefill), 2612.13878 (Myla), 2606.10493 (Cloud-Grade SLOs, the same paper as the OSDI '26 PDF), 2610.15417 (SpecFit), 2602.16052 (MoE-Spec), 2511.14102 (MoE-SpeQ), 2508.21706, 2608.02989 (AcceptMoE), 2607.24434 (DraftExpert), 2610.38981, 2601.17063 (FlashMoE), 2602.03495 (DALI), 2609.18063 (Edge0), 2512.16473, 2601.21198 (ZipMoE), 2611.27604 (IsoMoE), 2612.16084 (APRO-MoE) — local grep over `README.md`, `reports/`, `research_notes/`
- Also known from the README's own paper tables: 2611.28550 (CCAMoE), 2605.00342 (EVICT), 2612.19204 (LuckySpec), 2612.15161 (Expert Tiering), 2609.18110 (SSD-LLaMA), 2611.20119 (CECAR), 2610.34721 (PSR), 2611.15842 (Fewer Expert Transfers), 2612.40067 (PSA), 2602.03921 (SpecMD), 2612.22935 (BigRabbit), 2603.10342 (AgentServe), 2611.26020 (FrontierReplay), 2610.41508 (HiState), 2611.11533 (Ostinato), 2611.04794 (Bevy), 2610.39216 (PDScope), 2610.24499 (TideKV), 2609.33477 (Suffix Replay), 2609.13537 (VAMP) — local, `README.md` lines 1712-1810
- Offload papers known from the notes: 2611.03173 (PagedMoE), 2612.15529 (Capacity-Law Serving), 2608.12103 (Who Should Own the Expert Cache), 2610.23006 (Apex) — local, `research_notes/RustingStrata schneller auf 1660 und 2060/expert_offload.md`
- New by number and by name (no hit in the project): 2609.06551, 2605.02960, 2512.06443, 2508.06753, 2509.23638, 2509.08342, and the SGLang expert pack report — local grep

### Inferences
- The project's paper search on offloaded experts is close to exhausted. More is probably to be gained by measuring what is built.

### Gaps
- Six searches do not prove that nothing else exists. arXiv listings by month were not walked through.

## Prompt processing with offloaded experts: what is new?

### Takeaway
EStream is the one new paper that fits the question directly, and its answers stay close to the original. Its main ideas (sort tokens by expert, copy before the routes are known) are already in RustingStrata; what it adds is a measured reason to finish the early copying on NVIDIA cards.

### Cited Findings

**1. EStream: Fast and Memory-Efficient MoE Prefill through Expert Virtualization on Mobile NPUs** (arXiv 2609.06551, September 2026 by its number; whole page)
- What it does: sorts the tokens of a prompt by expert into one gapless list (counts plus prefix sums), and streams experts from storage through a small ring of buffers. Loading starts while the layer's attention still runs, before the routes are known; groups that nobody needs are skipped after routing — [EStream](https://arxiv.org/pdf/2609.06551)
- Experts are packed offline in groups of several and read with `O_DIRECT` — [EStream](https://arxiv.org/pdf/2609.06551)
- Stock model: yes, no training described. The Q4_0 weights and the routing rule stay, the order of the arithmetic changes. Largest change: perplexity of Qwen3-30B-A3B on C4 from 31.41 to 33.14 (+5.51 %), so not the same bits — [EStream](https://arxiv.org/pdf/2609.06551)
- Hardware: a OnePlus 15 phone (Snapdragon 8 Elite Gen 5, 15.1 GiB of RAM, UFS 4.1), experts on the phone's neural processor. Extends llama.cpp — [EStream](https://arxiv.org/pdf/2609.06551)
- Time to the first token 2.25 to 27.57 times shorter than the fastest baseline without offloading, with 6.45 to 12.29 times less peak memory, over 18 settings — [EStream](https://arxiv.org/pdf/2609.06551)
- Qwen3-30B-A3B: about 212 to 599 tok/s depending on the prompt length. **The extract calculated this from the paper's times; the paper does not print it** — [EStream](https://arxiv.org/pdf/2609.06551)
- The useful part, idle time in the pipeline (OLMoE): 34.41 % when experts are loaded on demand, 21.36 % when loading starts after routing, 9.05 % when it starts during the attention before it — [EStream](https://arxiv.org/pdf/2609.06551)
- Grouping and buffering against simple streaming: 1.18 to 1.73 times faster for 2.7 to 14.1 % more memory. Queue depth 2 reached 95 % of the peak read speed — [EStream](https://arxiv.org/pdf/2609.06551)
- Limits: writing is not improved; below 66 to 80 tokens a CPU engine is faster — [EStream](https://arxiv.org/pdf/2609.06551)
- Code and licence: none named on the page — [EStream](https://arxiv.org/pdf/2609.06551)

**2. MoE-Prefill: Zero Redundancy Overheads in MoE Prefill Serving** (AsyncEP; arXiv 2605.02960, May 2026 by its number, v2 read; whole page). Overlooked so far, but a poor fit
- What it does: a server for prompts only (one output token). Expert weights are fetched in the background while the layers before compute, instead of sending activations between cards; optionally the full set lies in pinned RAM and is prefetched over PCIe — [MoE-Prefill](https://arxiv.org/html/2605.02960v2)
- Stock model: yes, one flag on vLLM 0.11.0. Logits equal to vLLM's up to rounding — [MoE-Prefill](https://arxiv.org/html/2605.02960v2)
- Gain: 1.35 to 1.37 times the best baseline on a real mix of work with Qwen3-235B-A22B; hardware 8 x A100, H100 or H200. No figure for the PCIe mode alone — [MoE-Prefill](https://arxiv.org/html/2605.02960v2)
- No decoding, not meant for interactive use. No code link or licence on the page — [MoE-Prefill](https://arxiv.org/html/2605.02960v2)

**What RustingStrata 1.9.1 has of this** (read in the source here)
- Token-expert pairs are sorted by expert and computed as grouped products; missing experts are copied in groups of 16 through three rotating buffers, beside the computing of the group before — local, `third_party/rustingstrata/src/gpu_model/prefill.rs` lines 1-3 and 24-50
- Early copying during the attention exists, but `STRATA_STAGE_EARLY` has its own copy queue and per-group waits only on AMD. The author measured +5 % reading with 448 and `_SCALE`, and 4 to 6 % less without `_SCALE` at pieces of 4,096 — local, `third_party/rustingstrata/docs/USAGE.md` line 778
- On NVIDIA the first step that needs one early expert waits for all of them; the marks to fix it exist in the CUDA code — local, `research_notes/rustingstrata_three_cards/04-input-speed.md` row 25. `rusting tune` already tries 96 and 192

### Inferences
- **What EStream means here (estimate): 0 to 5 % faster reading** from per-group waits for early copies on CUDA, same bits. The +5 % on AMD is the only measurement near our case. EStream's 34 to 9 % idle time is a phone's and does not carry over, because the engine already overlaps copying and computing. Small change, worth doing only if `STRATA_PF_PROF=1` shows the card waiting for copies.
- Larger pieces and our patch 20 (`STRATA_PF_WAVE`) attack the same copying more strongly than either paper: they remove copies, the papers only hide them. The single tries on the laptop's RTX 2060 point the same way: the long prompt was read at 416 tok/s with the settings kept, at 605 with pieces of up to 4,096 tokens (but writing fell from 36.0 to 29.0) and at 531 layer by layer (local, `README.md` section 1.1b; one start each, 6 to 8 % noise, swap in use).
- EStream's grouped reads help a prompt only where experts come from the SSD. In a GGUF the gate, up and down matrices of all experts of a layer already lie in three long runs, so a prompt that uses most experts reads almost in sequence anyway (estimate: little gain).
- MoE-Prefill: nothing to build here. It confirms that background weight loading can leave the logits as they are.

### Gaps
- No new paper was found that computes rare experts on the CPU during a prompt, reuses copied experts between pieces, or skips experts for prompt tokens. The engine has the first (`--prefill-cpu`), patch 20 does the second.
- No paper here measured a prompt on a card with 6 GB and PCIe 3.0.

## Choosing and swapping experts on the card while writing: what is new?

### Takeaway
Two overlooked papers from September 2025, both built around loading missing experts over PCIe. RustingStrata computes them on the CPU instead, which the project's notes count as faster on PCIe 3.0, so neither is worth building.

### Cited Findings

**3. MoEpic: Accelerating Mixture-of-Expert Inference with Adaptive Expert Split Mechanism** (arXiv 2509.08342, September 2025; whole page)
- What it does: cuts each expert in two. The card keeps the top parts of the hot experts, so more of them fit, and loads only the bottom part before it is needed. The next layer's experts are guessed by feeding the current activation into that layer's own router — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Stock model: yes, no training for the guess. The paper gives no accuracy figures and does not state that answers are equal — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Hardware: Xeon Platinum 8358P, RTX A6000 48 GB cards, 512 GB of RAM, PCIe 4.0. Models Qwen1.5-MoE (16 bits) and Mixtral-8x7B (experts in 2 bits) — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Gain: time per written token 37.51 to 65.73 % lower than four baselines. Mixtral with room for 160 experts: 85 ms against 136 ms for the best of them (MoE-Infinity). None of the four is an engine that computes misses on the CPU as RustingStrata does — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Its cache rule (use count, fading with a window of 128 tokens), hit rate with 10 of 60 experts per layer cached: 25.56 %, against 24.36 % for plain counting (LFU), 19.11 % for LRU, 16.41 % at random — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Without the split 174 ms per token instead of 132 (Mixtral) — [MoEpic](https://arxiv.org/html/2509.08342v1)
- Code and licence: none named on the page — [MoEpic](https://arxiv.org/html/2509.08342v1)

**4. PreScope: Unleashing the Power of Prefetching for Resource-Constrained MoE Inference** (arXiv 2509.23638, September 2025; **first part only, without the evaluation chapters**)
- What it does: a small learned predictor per layer guesses the next experts; a scheduler weighs loading against CPU work over several layers; copies are cut into chunks and run beside the computing — [PreScope](https://arxiv.org/html/2509.23638v1)
- Stock model: the model itself stays as it is, **but the predictor has to be trained** on recorded activations and goes on learning while it runs — [PreScope](https://arxiv.org/html/2509.23638v1)
- Gain by its introduction: throughput +141 % over Klotski and +70.8 % over HybriMoE, time per written token 74.6 and 42.1 % lower. The hardware behind it was not in the part read — [PreScope](https://arxiv.org/html/2509.23638v1)
- Answers: "without sacrificing accuracy", no figure in the part read. No code link seen — [PreScope](https://arxiv.org/html/2509.23638v1)

**What speaks against both here**
- Over PCIe 3.0 even perfect guesses took 1.65 times as long as computing the experts on the CPU — [Myla](https://arxiv.org/abs/2612.13878), as the project's README reports it (not opened again)
- Copying an expert of 1.2 MB takes about 0.1 ms on PCIe 3.0 x16, computing it on the CPU about 0.05 ms (derived from another user's PC with DDR5) — local, `research_notes/RustingStrata schneller auf 1660 und 2060/engine_gaps.md` line 60

### Inferences
- **MoEpic here (estimate): no gain.** The split pays when the other half has to come over the bus anyway. With CPU experts, two halves of two experts save the CPU no more than one whole hot expert does.
- Its cache rule is 1.2 points better than plain counting at a sixth of the experts, about our share on 6 GB. The project already notes that RustingStrata does something similar (README, "Fewer Expert Transfers"), so expect at most about 1 % faster writing (estimate).
- **PreScope here: outside the rules** (needs training) and on the wrong side of the PCIe comparison.

### Gaps
- Nothing new was found on co-activation groups as a cache rule.
- PreScope's hardware, prompt results and ablations were not read.
- Two hits on the same theme were seen in the result list only and not opened, so nothing is claimed about them: Dynamic Expert Quantization, 2511.15015, and 2510.12357.

## Experts on an SSD with less RAM than the model: what is new?

### Takeaway
One new source, and it is an engineering report, not a paper: SGLang's expert pack, which stores each expert as one aligned block and reads it past the page cache. Its gains come from models five to thirty times larger than the RAM; for our file they would be far smaller.

### Cited Findings

**5. SGLang SSD expert pack** (LMSYS blog, 29 August 2026 by its address; whole page; **not a paper**)
- What it does: gate, up and down of one expert lie side by side in one padded block, aligned to 4,096 bytes and found by a formula. Missing experts are read with `O_DIRECT` straight into pinned memory and copied to the card, which keeps a cache of whole experts (LFU/LRU) — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- It credits SSD-LLaMA for the idea (known here) and leaves out its CPU experts and its compression — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- Stock model: yes. Every routed expert is computed, none replaced. Answers "semantically equivalent" to Ollama's, not shown to be the same bits — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- Hardware: RTX 5090 32 GB, 32 GB of RAM, Intel Ultra 5 230F, a PCIe 5.0 SSD — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- DeepSeek-V4-Flash (155 GB) against Ollama: writing 0.288 → 1.992 tok/s (6.92 times) on Alpaca and 0.282 → 1.846 on MMLU; reading 1.108 → 2.532 and 1.223 → 4.141. Five requests per data set — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- The share of layout, direct reads and cache is **not** measured one by one. The authors say direct reads do not raise the SSD's own bandwidth but save one copy in RAM — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- Still 1.66 to 2.04 GB read from the SSD per written token, at a hit rate of 46 to 54 % — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- Code: a branch and commit of SGLang are named, no link to a pull request, no licence on the page — [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)

**State here**
- RustingStrata reads missing experts through the mapped file (`MADV_WILLNEED` threads). It has an `O_DIRECT` reader, but its comment describes it for rows of a mapped table (the `--ple-rows` option), not for experts — local, `third_party/rustingstrata/src/weights.rs` lines 568, 692-723, 946
- About 12 GiB of the 17 GB file stay in RAM beside a 6 GB card, and the server's SSD is a SATA one at about 0.5 GB a second — local, `README.md`, "bottlenecks" table

### Inferences
- **Layout (estimate): small.** One expert is about 1.35 MB (14.2 GB of experts, 10,496 of them). On a SATA SSD the transfer alone takes about 2.7 ms; one read instead of three saves perhaps 0.1 to 0.3 ms of it, so 5 to 10 % per miss, and only while the SSD is the limit. It costs another 14 GB of disk.
- **What counts more is how many experts miss the RAM.** At 2.7 ms a miss, ten misses in a token cost about 27 ms, as much as a whole token takes today at 28 to 36 tok/s. A smaller file, less swap or a window in 4 bits remove misses; a new layout only makes each one a little cheaper.
- Direct reads need a cache of their own and take that RAM from the page cache; the project's notes on 2608.12103 say the page cache does about as well if several threads read. `STRATA_EXPERT_TIERING=1` and `STRATA_CPU_PREFETCH=1` are built. On the laptop's RTX 2060 they brought no visible gain, but that run had 3.9 to 4.9 GiB of swap in use and 6 to 8 % noise (local, `README.md` section 1.1b), so it does not settle the question. Repeat it with empty swap before building anything new.

### Gaps
- Layout by experts that are used together: again no paper with a measured gain for reading from an SSD.
- Lossless compression of 2 to 3 bit experts: no measured source found. Seen in the result list only, not opened: Huff-LLM 2502.00922, Unweight (Cloudflare, 2026), Statistically-Lossless Quantization 2605.02404, Delta Decompression 2502.17298, Benchmarking Composable Compression in MoE 2608.21693.
- "SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency" (2508.06978) is new to the project too, but was not opened.

## Speculative decoding for hybrid models and with offloaded experts: what is new?

### Takeaway
Nothing. Everything recognisable that the one search on this question returned is already in the project.

### Cited Findings
- Returned and known: SpecFit, MoE-Spec, MoE-SpeQ, 2508.21706, AcceptMoE, DraftExpert, 2610.38981 — local grep, see the first section
- The project also has notes on drafting for models with recurrent or linear layers (for example SpecLA 2607.16673 and HybridSpec 2611.04055) — local, paper links in `reports/` and `research_notes/`

### Inferences
- The open point is measurement, not literature. On the laptop's RTX 2060, SpecFit wrote 43.0 and two drafts 41.4 tok/s against 36.0 for the settings kept, each a single try with 6 to 8 % noise (local, `README.md` section 1.1b). That is a stronger lead than any new paper here and worth a repeat. `--draft-min-p 0.5` (patch 40) and the DFlash2 window (patch 46) came after that run; no figure for them on a GTX 1660 or RTX 2060 was seen in the README parts read.

### Gaps
- Only one search was spent here, so this is weak evidence of absence, above all for draft trees on Gated DeltaNet.

## CPU kernels for 2 to 3 bit matrices on AVX2: what is new?

### Takeaway
Two overlooked papers, both for 1 to 2 bit weights, neither for the 3-bit codebook format of our file. Vec-LUT is the more interesting one, because it helps when several tokens share an expert (prompts), but it would need another model file.

### Cited Findings

**6. Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices** (arXiv 2512.06443, v2 of April 2026, MobiSys '26; **first part only**)
- What it does: one lookup table shared by all tokens that are computed together, so one lookup gives the results of many tokens, with a matching layout and blocks that fit the cache — [Vec-LUT](https://arxiv.org/html/2512.06443v2)
- For several tokens at once (prompts, checking drafts, several users). No gain is claimed for one token at a time — [Vec-LUT](https://arxiv.org/html/2512.06443v2)
- Weights with three values, packed in 1.6 or 2 bits (BitNet, Llama 3, Falcon models). No 3-bit version in the part read — [Vec-LUT](https://arxiv.org/html/2512.06443v2)
- Gain: up to 4.2 times (1.6 bits) and 2.6 times (2 bits) over T-MAC, bitnet.cpp and llama.cpp. Tested on phones, an ARM board, an Intel PC and a rented CPU server; the table per processor was not in the part read — [Vec-LUT](https://arxiv.org/html/2512.06443v2)
- Answers: the packing is called lossless, no figure in the part read — [Vec-LUT](https://arxiv.org/html/2512.06443v2)
- Code: [OpenBitSys/vlut.cpp](https://github.com/OpenBitSys/vlut.cpp), built on llama.cpp (link from the paper, repository not opened, licence not checked) — [Vec-LUT](https://arxiv.org/html/2512.06443v2)

**7. Pushing the Envelope of LLM Inference on AI-PC and Intel GPUs** (Intel; arXiv 2508.06753, v2 of 23 January 2026; **first part only**)
- What it does: 1-bit and 2-bit matrix kernels for AVX2 processors. Weights are interleaved in advance and unpacked with byte shuffles, then multiplied with `vpdpbssd` — [Intel](https://arxiv.org/html/2508.06753v2)
- Gain: 2-bit models up to 2.2 times faster than bitnet.cpp on PC processors; close to what the memory allows, by the abstract. Processor names were not in the part read — [Intel](https://arxiv.org/html/2508.06753v2)
- 3 bits are not covered in the part read. No code link or licence seen there — [Intel](https://arxiv.org/html/2508.06753v2)

**State here**
- RustingStrata's AVX2 kernels do 16.1 billion weights a second and thread for IQ3_XXS, and 28 to 40 for Q2_K, Q3_K and Q4_K — local, `research_notes/rustingstrata_three_cards/08-files-and-machine.md` line 80
- A Ryzen 5 5600X read experts from RAM at 42.2 GB/s with 6 threads; the note's conclusion is that the RAM decides — local, the same file
- Patch 12 (`STRATA_IQ3_FAST=1`, `STRATA_ROW_PF`) already unpacks a row once for two or three tokens, same bits — local, `patches/rustingstrata/12-cpu-experts.patch`

### Inferences
- **Intel's kernels do not run as written on a Ryzen 5000 or 2600:** `vpdpbssd` belongs to AVX-VNNI-INT8, which these processors lack (my knowledge, not from the page). Without it the instruction must be replaced by two or three older ones, and part of the gain goes.
- **IQ3_XXS is a codebook format, not weights with three values,** so Vec-LUT's table does not fit it. It would need a ternary or plain 2-bit file of Qwen4, with other answers and an unknown loss.
- **Upper limit for any CPU kernel (estimate):** a token uses 320 experts (40 layers, 8 each). If half are not on the card, that is 160 x 1.35 MB = 216 MB, about 5 ms at 42 GB/s. The arithmetic itself, 160 x 3.1 million weights at 16.1 billion a second on 8 threads, is about 4 ms if it scales perfectly. A written token takes 28 to 36 ms today. So a perfect kernel saves a few ms at most, and less once the RAM is the limit; the rest is waiting, handing over and the card.
- That also questions the starting point "writing is limited by experts on the CPU". `STRATA_CPU_STATS=1` with `rusting load` shows the CPU's real share. If it is far below half, kernels are the wrong place to look, and SSD misses or the hand-over are the better suspects.

### Gaps
- No paper was found with an AVX2 kernel for 3-bit codebook formats (IQ3_XXS, IQ3_S).
- Vec-LUT's x86 figures and Intel's processors and roofline percentages were in the parts not read.
- Seen in the result list only, not opened: 2511.13676.

## What should be tried, in order?

### Takeaway
Nothing in these seven sources beats measuring what is already built. One small code change follows from them.

### Cited Findings
- All facts behind this list are cited above.

### Inferences

| Order | What | From | Expected here (estimate) | Same answers | Effort |
|---|---|---|---|---|---|
| 1 | Measure first: `STRATA_PF_PROF=1` for a prompt, `STRATA_CPU_STATS=1` and `vmstat 1` for writing | the limits calculated above | decides whether 2 to 4 are worth it | yes | none |
| 1b | Repeat SpecFit and two drafts on the RTX 2060 with empty swap | local single tries: 43.0 and 41.4 against 36.0 tok/s | open; not from a new paper | yes | none |
| 2 | On CUDA, wait for each group of early copies instead of all (`STRATA_STAGE_EARLY`) | EStream, +5 % by the engine's author on AMD | reading 0 to 5 % | yes | small |
| 3 | One block per expert in a file of its own, read directly | SGLang expert pack, SSD-LLaMA | 5 to 10 % less time per SSD miss, nothing without misses | yes | medium, 14 GB of disk |
| 4 | One table for all tokens of a prompt in CPU experts | Vec-LUT | not for IQ3_XXS; only with a ternary or 2-bit file | no, other file | large |
| - | Not worth building: split experts, trained prefetching, AsyncEP | MoEpic, PreScope, MoE-Prefill | none | - | - |

### Gaps
- No source measured a GTX 1660, an RTX 2060, PCIe 3.0 with 6 GB, or Qwen4-35B-A3B.
