# FPGA architectures for Qwen4-35B-A3B: single-chat tok/s and multi-user total tok/s (and Muse)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Date 2026-12-25. Labels: **[measured]** by others on their hardware, or on one 1768 board where stated; **[simulated]** repo RTL in Verilator; **[estimated]** arithmetic. Nothing in this fork has run on a real GPU, board or model file ([README](../../README.md)). All estimates are UD-IQ3_XXS, RTX 2060 + GTX 1660, 16K window unless stated, as "low-high".

How the new estimates were made: throwaway scripts that import `benchmarks/estimate_newcore.py`, `estimate_strata.py` and `muse.py` without editing them (they were in /tmp/arch_est and are not part of the repo).
- U users on the new core: one pass, 8/U tokens each. `step(N,8)` plus (U-1) x (states DDR4 + sparse attention), experts x (distinct share / 0.70), share 0.80 / 0.85 / 0.90 for U = 2 / 4 / 8 (0.80 is the repo's, the others assumed). Accepted tokens per user = the repo's geometric acceptance; drafts off if that is faster.
- Low end: repo LOW assumptions **plus** the GDN unit time of the extra users not hidden behind matrices (3.0 ms per state on 4 boards, 4.0 on 3). High end: repo HIGH, hidden.
- Drafting for U users is assumed to cost the same as for one (the repo's assumption).

## Which architectures raise tok/s for one chat?

### Takeaway
Only one candidate raises single-chat speed beyond software: the new core (shared pass, 8 tokens) with the GPUs computing hot experts, and only for predictable text. Layer pipeline, expert-parallel split, mixed board roles and 16 tokens per pass are all equal or worse.

### Cited Findings
- [simulated] New core, 4 boards: 17.6 ms experts + 13.6 ms rest per 8-token step at 200 MHz; the DDR4 model matches 36.47 GB/s measured on one board. Sparse attention, output, sequencer and shell are not built; DSP use about 1,427 of 1,518 (counted by yosys or hand, not Quartus) — [fpga/rtl/nc/README.md](../../docs/new-fpga-core.md)
- [estimated] Software baseline, Strata, 2060+1660, one chat: prose 55-79, code 69-98 — `python3 -B benchmarks/estimate_strata.py`
- [estimated] New core, one chat — `python3 -B benchmarks/estimate_newcore.py`

| Setup | no drafts | prose | code | math |
|---|---:|---:|---:|---:|
| 4 boards, GPU only drafts | 39-48 | 45-57 | 82-101 | 121-150 |
| 2 boards + GPU hot experts | 25-30 | 35-44 | 71-90 | 105-134 |
| 3 boards + GPU hot experts | 35-44 | 46-60 | 93-121 | 138-179 |
| 4 boards + GPU hot experts | 45-56 | 56-73 | 112-146 | 166-217 |

- [estimated] Today's bitstream (experts only): the boards do not make a Strata chat faster; Strata has no FPGA path — [README](../../README.md), [bericht.md](<../Mehr Nutzen für die FPGAs/bericht.md>)
- [estimated] Rejected variants (code tok/s unless stated, low / high assumptions):

| Candidate | Result | Limit |
|---|---|---|
| 16 tokens per pass, same DSPs (256 instead of 512 weights per cycle, matrix speed about 0.48-0.55 of DDR4) | 56 / 66 vs 82 / 101 at 8 tokens (prose 23 / 27 vs 38 / 47) | DSP |
| 16 tokens if DSPs were free (not possible: about 90 of 1,518 left) | 93 / 115; math 176 / 218 | draft acceptance |
| Layer pipeline, one chat, 2 or 4 boards | 23 / 27 (each step uses one board's DDR4 at a time) | DDR4 of one stage |
| Mixed roles, 2 trunk + 2 expert boards | 46 / 56 vs 82 / 101 | stages run in turn, half the bandwidth each |
| Expert-parallel (whole experts per board), 45 distinct experts | busiest board 1.12x / 1.22x / 1.31x the mean on 2 / 3 / 4 boards (Monte Carlo); 4 boards 72 / 89 vs 82 / 101 | load imbalance |

- [measured, other hardware] TerEffic's large FPGA throughput from pipelining is a multi-batch figure — [TerEffic](https://arxiv.org/html/2502.16473v1)
- [measured, U280] DFX, 4 FPGAs on a QSFP ring, gets its gains on GPT-2 up to 1.5B with HBM-class cards — [DFX](https://arxiv.org/pdf/2209.10797)

### Inferences
- "Mixture of speeds": the new core pays only with 3-4 boards and code/math. With 1 board, or for prose, Strata alone is as good or better.
- QSFP cabling buys little: the exchange is already mostly hidden (10 us longer: 94 -> 89 tok/s in the repo's what-if), and no verified card-to-card QSFP link on the 1768 was found ([published_work.md](<../FPGA uses in the inference engine/published_work.md>)).
- Expert-parallel would help only if DDR4 per board were not the limit (it is).
- 2 and 3 boards cannot hold the weights (7.9 / 5.3 GiB per board vs 4.5), so they depend on the unwritten GPU program.

### Gaps
- Tree or multi-candidate drafting on the core was not modelled (it needs per-branch GDN state).
- The GPU resident kernel for hot experts does not exist; its speed (80 % of choices, 40-57 % of GPU bandwidth, 12 us per layer) is assumed.

## Which architectures raise total tok/s for several users, and how do they compare with software?

### Takeaway
Batching users into the shared pass is the best FPGA use for sharing: 4 boards give an estimated 2-3x the no-draft single-chat total at 4-8 users (prose), against about 1.5-2x for Strata `parallel` in software. Code gains much less, because one user already fills the 8 slots with accepted drafts.

### Cited Findings
- [estimated] New core, several users, 16K each: per user / total tok/s

| Setup, text | 1 user | 2 users | 4 users | 8 users |
|---|---|---|---|---|
| 4 boards, prose | 45-57 / 45-57 | 31-40 / 61-80 | 21-30 / 83-119 | 11-18 / 89-144 |
| 4 boards, code | 82-101 / 82-101 | 50-66 / 101-132 | 25-36 / 102-146 | 11-18 / 89-144 |
| 3 boards + GPU experts, prose | 46-60 / 46-60 | 34-48 / 67-95 | 21-34 / 85-136 | 11-19 / 84-156 |
| 3 boards + GPU experts, code | 93-121 / 93-121 | 56-79 / 111-157 | 26-42 / 105-167 | 11-19 / 84-156 |
| 4 boards + GPU experts, prose | 56-73 / 56-73 | 41-58 / 82-116 | 26-42 / 106-167 | 14-25 / 108-197 |
| 4 boards + GPU experts, code | 112-146 / 112-146 | 68-96 / 135-191 | 33-51 / 130-205 | 14-25 / 108-197 |

- [estimated] Limit found beyond the repo's model: the single GDN unit does one state at a time, 2,491 cycles per head, about 3.0 ms per user per step on 4 boards (4.0 on 3) ([nc README](../../docs/new-fpga-core.md)). With 8 users that is about 24 ms; if the sequencer cannot overlap it, totals stop rising after 4 users (the low ends above). A second GDN unit needs about 150 DSPs that are not free (about 90 left).
- [estimated] Users that fit in 4.5 GiB per board (0.2 GiB reserve assumed; one user = KV, one GDN state, index). More than 8 users must take turns (8 tokens per pass).

| Setup | weights per board | per user 16K / 64K / 256K (GiB) | users 16K / 64K / 256K |
|---|---:|---|---|
| 4 boards | 3.91 | 0.062 / 0.198 / 0.742 | 6 / 1 / 0 |
| 3 boards + GPU experts | 2.42 | 0.082 / 0.264 / 0.989 | 22 / 7 / 1 |
| 4 boards + GPU experts | 1.82 | 0.062 / 0.198 / 0.742 | 40 / 12 / 3 |
| 2 boards + GPU experts | 3.63 | 0.124 / 0.396 / 1.483 | 5 / 1 / 0 |

- [measured] Strata has had concurrent slots since 0.1.39 (opt-in `parallel`): each window carries one token per chat, shared weights are read once; on RTX 5070 12 GB (Q2_0, 4 requests) total 63 vs 71 tok/s one after another, single request 11-24 % slower, but the last request starts after 1.8 s instead of 11.2 s — [Strata #465](https://github.com/Niko1221/Strata/issues/465)
- [measured] Qwen3.6-35B-A3B (256 experts, top-8, like Qwen4) on RTX 3060 12 GB hybrid, no drafts: Strata 64.0 / 85.1 / 99.3 total for 1 / 2 / 4 requests; llama.cpp `-np` 41.1 / 52.5 / 63.0. R9700 32 GB: Strata 83.9 / 173.5 / 252.0 / 325.4 for 1/2/4/8, llama.cpp 73.8 / 107.4 / 165.0 / 208.1 — [Strata QWEN36.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)
- [measured] Against one-at-a-time **with** drafts, 3060 12 GB 8K gets only 0.99x / 1.15x / 1.10x for 2 / 4 / 8 slots; A4000 and P100 16 GB at 32K get 0.76-1.03x — [same page](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)
- [measured] Qwen4-35B-A3B (q4_lite, v3 Compact), RTX 4090 held to 12 GB, 1K prompts: total 106 / 117 / 122 for 2 / 3 / 4 chats (per chat 71 / 54 / 42); at 16 GB 145 / 163 / 181; no single-chat figure in the same table — [Strata QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md)
- [measured] Strata docs: on 12/16 GB cards where experts run on the CPU, slots mainly buy waiting time; each slot costs about 0.56 GiB VRAM at 32K — [BATCHING.md](https://github.com/Niko1221/Strata/blob/main/docs/BATCHING.md). Open or past crash reports exist for some multi-GPU batch setups — [#2068](https://github.com/Niko1221/Strata/issues/2068), [#5194](https://github.com/Niko1221/Strata/issues/5194)
- [estimated, own extension of estimate_strata.py, rougher than the original] Strata on 2060+1660, no drafts while batched: 1 / 2 / 4 users total 34-48 / 56-81 / 66-100 (per user 34-48 / 28-41 / 17-25); one user with drafts 55-79 prose, 69-98 code. The ratios (about 1.0x / 1.2x over drafted prose) match the 3060 measurements.
- [estimated] `dual --strata`, today's bitstream, 1-3 boards as a second server: +20 to +38 tok/s for a second request, unmeasured CPU/RAM contention — [README](../../README.md)
- [measured, other hardware] Batched multi-FPGA decoding scales with batch: CD-LLM, V80 master + 8 U250, Llama-3.1-70B 2,721.79 tok/s at batch 256 — [CD-LLM](https://dl.acm.org/doi/10.1145/3771288)
- [estimated] Layer pipeline with N independent steps in flight (needs at least N users): 4 boards 90 / 108 code, 52 / 62 prose, vs width split 82 / 101, 45 / 57 for one step: the difference is within model error, and the GPU would have to draft N times as often.
- [estimated] Prefill/decode split: the boards would read prompts at about 100-245 tok/s on 2-4 boards (all 8 tokens per pass kept), 67-81 s for 16K on 4 boards; a GPU is far faster, so prefill belongs on the GPU. Moving state afterwards (about 70 MB GDN state plus about 190 MB KV at 16K) takes roughly 35-40 ms at 7 GB/s.

### Inferences
- Effort, risk, limit per candidate (effort is a judgement, not a plan):

| Candidate | Extra effort on top of the finished new core | Risk | Limit |
|---|---|---|---|
| New core itself | very large (months; open blocks, Quartus, board bring-up) | high: DSP nearly full, never synthesised | DDR4 |
| Users in one pass (2-4) | medium: per-slot state addressing, sequencer masks, host scheduler; matrix unit unchanged | medium: GDN unit and sparse attention unit become serial | DDR4, then GDN unit |
| 8 users | same | higher | GDN unit, attention, memory above 16K |
| GPU computes hot experts | large: resident CUDA kernel, mailboxes (board side simulated) | high: GPU latency assumed; GPU also drafts and prefills in 6 GB | exchange latency, VRAM |
| Layer pipeline / mixed roles / expert-parallel / 16 tokens | medium to large | not worth building | see above |
| Prefill on GPU, decode on boards | medium: state export/import both ways | medium: GPU needs trunk weights in VRAM too | VRAM, PCIe |
| Strata `parallel` (software) | hours: `strata run --parallel 2` already passes it through ([strata.py](../../scripts/launchers/strata.py)) | low | 6 GB VRAM, CPU experts |

- Ranking for sharing: (1) Strata `parallel 2` today, mainly for latency; (2) `dual --strata` for a second independent request with one board; (3) if the new core is built, design multi-user state slots in from the start; 4 slots is the sweet spot.
- The repo's README line "Two people today: Strata --parallel 2, gain not known" can now cite published numbers; the gain on 6 GB cards is still unmeasured.
- The new core's per-user speed at 4 users (21-36 without GPU experts) is about the same as or slightly above software's (17-25); the advantage is in total, roughly 1.2-1.5x over batched Strata at 4 users, before any hardware risk.

### Gaps
- No Strata or llama.cpp batch measurement on RTX 2060 / GTX 1660 or any 6 GB card was found.
- The new core has no multi-user support and was never simulated with mixed users; whether the sequencer can hide extra GDN passes is unknown.
- Sparse attention cost per extra user is the repo's calculation for a unit that does not exist.

## What about Muse Glimmer 1.5 30B?

### Takeaway
Muse is where FPGA sharing is cheapest and relatively largest: today's bitstream already computes 1-4 tokens in the same time, so up to 4 users could share a board pass without new RTL, about 3x total by estimate.

### Cited Findings
- Dense, 52 layers, 15.7 GB Q4_K; the boards compute feed-forward layers and "a board computes 1 to 4 tokens in the same time"; `--dflash` not estimated — [docs/muse.md](../../docs/muse.md)
- [simulated] 5 real-size layers with 1, 2, 4 boards gave 16 of 16 tokens equal to llama.cpp — [docs/muse.md](../../docs/muse.md)
- `scripts/launchers/muse.py` starts the server with `-np 1` — [muse.py](../../scripts/launchers/muse.py)
- [estimated, own, rough: boards without CPU share, GPU time x1.2-1.6 for a batch of 4, CPU-only layers x2] total tok/s 1 user -> 4 users: 1 board 3.0-3.5 -> 8.8-11.7; 2 boards 5.5-5.6 -> 18.8-21.1; 3 boards 7.1-7.3 -> 23.3-27.0; 4 boards 8.4-8.5 -> 26.5-31.4 (per user 6.6-7.8).
- [estimated, very rough] All of Muse on a new-core-like design, 4 boards: one pass over 15.7 GB takes about 108 ms (15.7e9 / (4 x 36.3e9)), so about 9 tok/s alone and at most about 70 total with 8 tokens per pass. Needs about 3.7 GiB per board for weights before KV, and a dense-attention unit that nc does not have.

### Inferences
- First step: `-np 4` with the existing plugin, plus a test with simulated boards. Effort small to medium; risk: the plugin's batched path with several sequences is untested, and the CPU row share should be recomputed for 4 tokens (CPU cost grows with tokens, board cost does not).
- Software batching also helps a dense model where CPU memory reads limit it, so the board advantage over `llama-server -np 4` without boards is smaller than the 3x above suggests; that comparison was not estimated.

### Gaps
- No Muse batch measurement on any comparable setup was searched for or found; Strata support for Muse was not checked.
- GPU time per batched Muse step on these cards is assumed.
