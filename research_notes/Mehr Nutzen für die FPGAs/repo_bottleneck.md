# Repo bottleneck analysis: why the FPGA boards add so few tok/s, and what could change that

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Scope and status (applies to everything below)
- Setup assumed: Qwen4-35B-A3B, RTX 2060 + GTX 1660 (6 GB each, presumed), up to 4 Microsoft FPGA 1768 boards.
- **Nothing in this fork has run on a real GPU together with boards.** The README states it has "so far run only in simulation: no real GPU, FPGA or model file" ([README](../../README.md)). Board cycle counts were measured by the upstream authors on ONE board (Windows host); GPU profile numbers were measured by Bantam's author on ONE GTX 1660 SUPER.
- "ESTIMATE" marks my own arithmetic. Arithmetic was run with plain python; no repo file was modified.

## Q1. Where does the time per token go, and what is the bound if expert time were zero?

### Takeaway
The token time is dominated by the GPU, which is limited by kernel launch count, not by anything the boards compute. Experts on boards are only about 5-9 ms of a roughly 30-37 ms token; with infinitely fast experts the two-GPU system would gain only to about 37-43 tok/s (ESTIMATE).

### Cited Findings
- Division of work: the GPU computes attention, delta-net layers, hyper-connections, router, shared expert, KV, lm_head and sampling; boards compute only routed experts - [docs/bun-engine.md](../../docs/bun-engine.md).
- "GPU and boards take turns within a layer (the experts need the attention result), so their times add up." Per layer and token 8 KB go out and 64 KB come back - [docs/bun-engine.md](../../docs/bun-engine.md).
- Speed model (repo): single RTX 2060/1660S + boards with ternary experts: GPU 20.0 ms + experts 7.1 / 6.6 / 5.3 / 4.7 ms (1-4 boards) + handoff 4-8 ms = 28-32 / 29-33 / 30-34 / 31-35 tok/s. Ordinary quant (IQ3 on Q4_K engine, 4 boards): experts 7.3 ms, 28-32 tok/s. GTX 1660: GPU 24.7 ms - [scripts/estimate_tps.py](../../scripts/estimate_tps.py) (output of running it).
- The handoff (40 layers x 0.1-0.2 ms) and the other-GPU scaling are declared assumptions, "nobody has measured this combination" - [scripts/estimate_tps.py](../../scripts/estimate_tps.py).
- Same model, 2 GPUs, UD-IQ3_XXS, 16K: cluster + 1 board 30-32 tok/s (GPUs 23.1 + board 6.7 ms); no board, shared expert cache 34-36; + MTP 37-46; newer engine 37-43 / 40-54; boards computing cache misses: Bantam engine 33-37 (38-47 with MTP), newer patched engine 38-45 (44-57) - [scripts/estimate_tps.py](../../scripts/estimate_tps.py).
- README table (256K window, fresh/full): 2 GPUs newer engine + MTP 37-47 / 30-38 without FPGA, 45-57 / 35-45 with FPGA; the FPGA path there needs a patch that "has never run"; 1-3 boards are estimated the same - [README](../../README.md).
- GPU profile (1660 SUPER, UD-IQ2_XXS): wall 28.5 ms/token; kernels 19.0 ms in 2,552 launches (avg 7.4 us); expert uploads 6.55 ms (UD-Q3_K_XL: 39.5 / 19.5 / 17.8 ms); matvec total about 40 % of what the bandwidth would allow, i.e. launch-bound; output head 1.33 ms - [Bantam lab notebook 5.20](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md).
- GPU ~90 % busy, memory utilisation ~35 %; hypothesis "per-layer host sync dominates" rejected (for GPU-only) - [Bantam lab notebook 5.18](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md).
- Network variant: trunk on a remote GPU costs about 24 ms/token transfer on 1 Gbit/s, 2.5 ms on 10 Gbit/s - [docs/bun-engine.md](../../docs/bun-engine.md).

### Inferences
- ESTIMATE, zero expert time, one RTX 2060: 1/(20 ms + 4..8 ms handoff) = 36-42 tok/s. Without any handoff the hard ceiling is 50 tok/s. GTX 1660 alone: about 31-35 tok/s with handoff.
- ESTIMATE, zero expert time, both GPUs with 19 board layers (cluster.py split used by the estimate script): GPU time 23.1 ms + 1.9-3.8 ms handoff = 37-40 tok/s (43 with no handoff). Compare 30-32 with the real board time, and 34-36 with no board at all (shared cache). So in that split the board is worse than the GPU cache.
- In the "boards compute misses" mode the board time is assumed hidden behind the GPU. The boards can then only remove the miss uploads, ESTIMATE 320 x miss rate x 1.25 MB / 8.4 GB/s = 1.9-3.8 ms at 4-8 % misses, partly given back as handoffs. That is why the gain is a few tok/s and why the board count does not matter in the script's model.
- The "tiny" contribution has three causes: (1) experts are a small share of the work; (2) strict GPU/board alternation inside every layer, so nothing overlaps except in miss mode; (3) the GPU's own time is per-kernel overhead that no amount of external bandwidth reduces.

### Gaps
- Real handoff cost, real RTX 2060 / GTX 1660 profile, and two-GPU timing are all unmeasured.
- The GTX 1660 model (non-Super) scaling is bandwidth-only in the script.

## Q2. Board resources, and which trunk work could move to the boards?

### Takeaway
A board has a lot of memory bandwidth for its age (about 36 GB/s, 4.5 GiB) but roughly a tenth of an RTX 2060's bandwidth, and its engines are token-serial for BF16/F32. Moving trunk matmuls to the boards is unlikely to help a GPU system; it would add handoffs without removing many GPU launches.

### Cited Findings
- Per board: 427,200 ALMs, 1,518 DSPs, 8.4 MiB SRAM, 4.50 GiB DDR4, 36.4 GB/s - [fpga/README.md](../../fpga/README.md).
- Final fit: clk_core 175 MHz, 280,661 ALMs (66 %), 1,017 DSPs (67 %), 637 M20K (23 %). Doubling the FOR-32 / Q4_K engines was not included: estimated 76-85 % ALMs - [reports/m4-wp22-rtl-fit.md](../../reports/m4-wp22-rtl-fit.md).
- Measured on silicon: DDR read 36.47 GB/s (Q6_K lm_head); Q4_K ~24 GB/s, BF16_RAW 23.6, FOR-32 11.7-14.5 (B=1), ~1 GB/s at B=16; fused ternary expert FFN 5,614 cycles (B=1), 9,647 (B=4), 34,989 (B=16); PCIe 7.1 GB/s; NOP round trip 2.7 us - [reports/m4-gate-g4-onboard.md](../../reports/m4-gate-g4-onboard.md).
- B>4 on the integer engines scales about linearly in cycles (engine-bound, 4 tokens per weight pass) - [reports/m4-gate-g4-onboard.md](../../reports/m4-gate-g4-onboard.md).
- Upstream prefill: K-quant device rate 0.164 TMAC/s vs host ~0.19; expert FFN ~0.25 vs ~0.25 TMAC/s; BF16/F32 engines token-serial, >=9x slower than the i7-5820K host - [reports/m5-prefill-adr0007-g5.md](../../reports/m5-prefill-adr0007-g5.md).
- Capacity, ternary: one board holds 6,988 of 10,240 experts (68 %), two or more hold all. IQ3 quants run on the Q4_K engine (4.5 bit): 1/2/3/4 boards hold 10/21/31/40 of 40 layers; with a CPU share 2+ boards serve all 40 - [docs/bun-engine.md](../../docs/bun-engine.md).
- The GPU reads about 2.1e9 bytes of trunk per token (script constant) - [scripts/estimate_tps.py](../../scripts/estimate_tps.py).
- Trunk composition (ternary release): 1.71 GB trunk + 0.417 GB lm_head + 0.220 GB routed experts per token - [configs/models/qwen4-35b-a3b-mote.yaml](../../configs/models/qwen4-35b-a3b-mote.yaml).

### Inferences (all ESTIMATES)
- Aggregate board bandwidth: 4 x 36.4 = 146 GB/s, vs 336 GB/s (RTX 2060) and 192 GB/s (GTX 1660) as used in estimate_tps.py.
- lm_head (398 MiB = 417 MB): on the GPU about 1.3-1.9 ms (notebook). Split over 4 boards: 104 MB / 36.4 GB/s = 2.9 ms plus activation/Top-K transfer. Slower. On 2 boards 5.7 ms.
- Whole trunk (1.71 GB) on 4 boards, ideal DDR-bound: 1.71/146 = 11.7 ms, before engine limits, serialization of dependent matmuls and hundreds of host round trips. GPU matvecs today take 13.3 ms of which part is experts. So even ideally there is almost no gain, and GDN/QSA/KV have no RTL at all.
- Moving only router + shared expert: removes a few of the ~64 launches per layer and could ride on the existing per-layer handoff (router output selects the experts, so router on board would still precede expert compute on the same board). At 5-7 us per small kernel, removing ~4-5 kernels x 40 layers = ~1 ms. Small but possibly positive; needs engine work in the plugin, and the board F32 engine time (router 1 MiB, ~93 us at B=4) eats part of it: 40 layers x ~30 us = 1.2 ms. Net about zero.
- DSP headroom: 501 DSPs free but ALMs (66 %) and routing were the binding limit per the fit report, so "use the spare DSPs" is not a quick win.
- Expert compute per board per token (40 layers x 8 experts, 175 MHz): ternary B=1 10.3 ms; ternary with 4 tokens per expert 4.4 ms (B=16: 4.0); Q4_K with full 4-token tiles 5.6 ms; Q4_K single token 23.9 ms. Experts-only ceilings per board: ~97 tok/s (ternary B=1), ~230-250 (ternary batched), ~180 (Q4_K batched). Times N boards if load is balanced.

### Gaps
- No split of GPU time into the part caused by each trunk op type on a 2060; no measurement of board router/shared-expert latency inside llama.cpp.
- DSP/ALM headroom for a redesigned engine was not analysed beyond the fit report.

## Q3. Which uses could give big gains?

### Takeaway
Single-stream decode cannot be raised drastically by any board-side change (ceiling about +10-20 %). Large gains are only in aggregate throughput: (a) an independent second instance on the boards alone, (b) batched/parallel requests; long-prompt prefill is a speculative third option that needs new scheduling and a measurement first.

### Cited Findings
- Boards-only engine (no GPU): measured 20.85 tok/s at 64k and 20.44 at 128k on 1 board + i7-5820K (AitherZeal, upstream Windows) - [reports/m6-128k-and-hardening.md](../../reports/m6-128k-and-hardening.md).
- Boards-only, N boards, model only: 1/2/3 cards ~22 / 26-30 / 33-38 tok/s on an R630 (~50 GB/s host) - [docs/multicard.md](../../docs/multicard.md); README: 21 / 25-29 / 32-37 - [README](../../README.md). Multi-card is Linux/VFIO, forces prefill map off and MoE host share 0; "Not tested: real boards, real model, tok/s" - [docs/multicard.md](../../docs/multicard.md).
- On 1 board + 5820K, host and FPGA each do about half the trunk; after rebalancing every class is host/device balanced, so the host CPU is essential - [reports/m5-live-heterogeneous.md](../../reports/m5-live-heterogeneous.md).
- B=4 n-gram speculation on a live board: 30.35 tok/s on copy-heavy text (100 % acceptance), 26.95 on code, 0.94-0.98x on ordinary text; B=4 verify costs 2.69x B=1 - [reports/m5-live-heterogeneous.md](../../reports/m5-live-heterogeneous.md).
- Board-only prefill: 98.5 tok/s for 32k (5.49 min) vs host-only 9.05 min - [reports/m5-wp33-prefill-opt.md](../../reports/m5-wp33-prefill-opt.md).
- GPU prefill (1660 SUPER): 435-444 tok/s at 16K, 356 at 32K, 253 at 64K, 81 at 256K without expert cache; an earlier 213K-token read took ~14 min - [Bantam lab notebook 5.19/5.20](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [README](../../README.md).
- Repo expectation: prompt processing with boards "slower than Bantam's GPU-only prefill numbers" - [docs/bun-engine.md](../../docs/bun-engine.md).
- MTP: on a 6 GB card a net loss (-20..-30 %) with draft experts on CPU despite 74-93 % acceptance; +4..+15 % with draft experts on GPU at equal cache - [Bantam lab notebook 5.10](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md). The repo can put the MTP layer's experts (blk.40) on boards; untested on hardware - [docs/bun-engine.md](../../docs/bun-engine.md).
- DFlash2 draft model sits on the main GPU and takes VRAM from the expert cache; never run with the real model - [docs/bun-engine.md](../../docs/bun-engine.md).
- The plugin's expert server handles batches (B up to 32 per expert job in the K-quant path) - [host/src/bun_engine/kquant_experts.cpp](../../host/src/bun_engine/kquant_experts.cpp).
- A GPU plus 3 boards needs 4 PCIe slots - [README](../../README.md).

### Inferences (all ESTIMATES; assumptions stated)

A. Two independent services (biggest gain available with existing code)
- GPU pair serves one stream without boards (34-54 tok/s estimated), boards run the TritFabric engine as a second AitherZeal server (~21 tok/s with 1 board measured upstream; 33-38 modelled with 3). Aggregate could be ~60-90 tok/s.
- Conditions: a CPU with ~40-50 GB/s memory bandwidth that is mostly free; PLE table (13 GiB) on SSD/RAM; extra RAM (upstream decode peak ~5 GiB plus page cache) on top of the GPU server's pinned experts (~18 GiB); slots for 2 GPUs + N boards. CPU/RAM contention between the two is unquantified and could be severe. Only helps if there is a second request/agent; does not speed up one chat. AitherZeal answers are weaker than IQ3. The Linux boards-only path is untested.

B. Parallel requests / batching on GPU + boards
- Model: GPU time(B) = 20 ms + 9 ms x (B-1), derived from the script's "2-token step ~1.45x" (1 GPU, weak basis, extrapolated far beyond its data); 6 ms handoff per step; board time per token not shared between tokens at decode batch sizes (few tokens per expert).
- Aggregate tok/s, 4 boards, ternary: B=1 35, B=2 50, B=4 63, B=8 73, B=16 79. 4 boards with IQ3/Q4_K: 31 / 43 / 52 / 58 / 62. (Zero-cost experts: 38 / 57 / 75 / 90 / 99.)
- So 1.8-2x aggregate at B=4-8, per-request speed falls. But GPU-only batching with expert cache also benefits, so this is not a board-specific gain; larger batches touch more experts and hurt the GPU cache, which is where boards could matter. Not modelled.
- VRAM for extra KV slots limits B on 6 GB.

C. Pipelining two streams (repo/engine change)
- Alternation wastes the idle side. With 2+ streams, stream A's experts on boards while stream B runs on the GPU would give throughput ~1/max(GPU, board) instead of 1/(GPU + board + handoff): at best ~43-50 tok/s aggregate instead of ~30-35, i.e. +40-50 %. Requires llama.cpp scheduler changes; not a plugin-only change.

D. Prefill of long prompts
- Why it might help: GPU-only prefill probably pays heavily for expert uploads. A 512-token ubatch touches nearly all 256 experts per layer: up to ~12.8 GB (40 x 256 x 1.25 MB) of uploads at 8.4 GB/s = ~1.5 s if nothing is cached, i.e. a few hundred tok/s, same order as the measured 250-440. This is my inference, not a profiled split.
- Boards holding all experts avoid uploads: experts-only ceiling with 4 boards ~710 tok/s (Q4_K) to ~1000 (ternary), needing ~16 tokens per expert (ubatch 512 gives that on average) and balanced load. PCIe: 72 KB per layer-token = 2.9 MB/token = ~0.4 ms at 7 GB/s if not overlapped.
- But GPU trunk time for prefill is unmeasured; if it is 1 ms/token and sequential with 1.4 ms board time, result ~400 tok/s, no better than today. Realistic range: 0.8x-1.5x. Verdict: unproven; measure GPU prefill with experts excluded first. 3 boards cannot hold all IQ3 layers (31 of 40).

E. Draft model / speculative verification
- Boards holding the MTP layer's experts frees ~690 MiB VRAM versus the GPU variant (notebook figure), which is the variant that gave +4..15 %. Already in the repo (--mtp with boards). Expected gain: tens of percent at most; estimate script gives e.g. 38-47 vs 33-37 (Bantam engine, miss mode).
- A full draft model (DFlash2 or a small LLM) on the boards is not possible as is: boards have matmul engines only, no attention/norm; the host would compute those with a round trip per matmul group. Draft quality/size unknown. Speculation gain is bounded by GPU verify cost anyway (2 tokens = 1.45x). Not recommended.

F. Boards-only mode instead of GPUs: slower than the GPU pair (33-38 with 3 boards vs 37-54). Only interesting as case A.

G. Single-stream RTL / code speedups
- Faster expert engines or higher clock: at most the 5-9 ms expert share, and in miss mode nothing. Not a "drastic" lever.
- The levers that actually raise single-stream tok/s are GPU-side and unrelated to the boards: newer engine with in-graph cache lookup, MTP, CPU/boards taking misses, fewer kernel launches (fusion).

### Gaps
- No GPU prefill time split (trunk vs expert upload); this decides whether prefill offload is worth building.
- No batched-decode measurement for Qwen4 on a 6 GB card.
- CPU model, RAM, PCIe slot count of the user's machine unknown.
- Whether llama.cpp's scheduler could overlap two sequences across GPU and plugin was not examined in source (the Bantam submodule is empty in this checkout).
