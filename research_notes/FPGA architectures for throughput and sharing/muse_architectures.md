# FPGA architectures for Muse Glimmer 1.5 30B (RTX 2060 + GTX 1660 + up to 4 Microsoft 1768 Arria 10)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Labels: [M] measured, [S] simulated, [E] estimated, [P] published by others (not on this hardware). No speed for Muse on this hardware has been measured. Repo paths are relative to /home/claude/tritfabric-linux.

## What are the model facts (layers, sizes, weight bytes, draft models)?

### Takeaway
Muse is dense (52 layers, 6,656 wide, FFN 19,968): every token reads about 15 GB of weights, and feed-forward weights are about 78 % of them. Official and third-party draft models exist, with published acceptance lengths far above the repo's 3-token draft setting.

### Cited Findings
- 52 layers, hidden 6656, SwiGLU FFN 19,968, 32 query / 2 KV heads of dim 128, attention Local-Local-Local-Global, window 2048, gated attention, vocabulary 202,048, about 29.6B parameters including the vision encoder (ViT about 1.8B) — [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- KV cache: 13 global and 39 local (SWA-2048) layers. Variants: INT4 (INT4 weights, INT8 activations) and NVFP4. DFlash2 drafter about 2.8B, 5 layers. Meta states 2.0 % (INT4) and 1.3 % (NVFP4) average accuracy loss — [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- Files: Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf 15.7 GB, dflash-...-INT4-Q4_K.gguf 1.88 GB, mmproj 1.66 GB — [GGUF file list](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main)
- Meta's own throughput runs verify 16 tokens per step (8 on M5 Max) with DFlash2, batch size 1 — [Meta blog](https://research.meta.ai/blog/muse-glimmer-1-5)
- [P] Mean acceptance length at block 16, default sampling: official DFlash 4.44 (3.5 MT-Bench to 5.4 math), community DSpark 4.48, DFlash 2 (incoai) 5.70. The table is labelled "Muse Glimmer" with drafter repo "Muse-Glimmer-30B", so it may be the 1.0 model, not 1.5 — [Inco AI](https://inco.ai/blog/dflash2/)
- [P] Third party, 24 GB GPU: DFlash-2 gave 1.77x for one user (15.6 to 27.6 tok/s) and, per the article's title line, was 1.9x slower for 32 clients — [A. Aleinikov blog](https://www.alekseialeinikov.com/en/blog/topics/ai/muse-glimmer-1-5-30b-24gb-gpu-benchmark-vram-speed-quality) (only the search excerpt read)
- [P] DGX Spark, vLLM: 14.6 to 32.6 tok/s single, 110 to 188 tok/s 8-way with DFlash-2; llama.cpp GGUF gained much less at 8-way (117) — [Classmethod](https://dev.classmethod.jp/en/articles/dgx-spark-muse-glimmer-1-5-first-touch/) (search excerpt only)

### Inferences
Bytes computed from the shapes at 4.5 bit per weight [E] (the GGUF header was not read):

| Part | Formula | Bytes |
|---|---|---:|
| FFN per layer | 3 x 6656 x 19968 x 0.5625 | 224 MB |
| FFN, 52 layers | | 11.66 GB |
| Attention incl. gate, 52 layers | 52 x (3x6656x4096 + 2x6656x256) x 0.5625 | 2.49 GB |
| Output matrix | 6656 x 202048 x 0.5625 | 0.76 GB |
| Total | | 14.9 GB (file: 15.7 GB) |

- Board capacity: (2^25 - 8) words x 144 B = 4.83 GB = 4.5 GiB, so 21 FFN layers without padding, about 18 with today's padding to 8192 / 20480 columns. Whole model: 4 boards hold 19.3 GB; 3 boards (14.5 GB) do not hold it.
- KV per user at 16K, f16 [E]: 13 x 16384 x 1 KiB + 39 x 2048 x 1 KiB = 0.30 GB.

### Gaps
- No acceptance figure specific to 1.5 with 3 drafted tokens (the repo's DFLASH_N default) was found. Meta's spec-decode doc page could not be scraped (site unsupported by the scraper).
- Exact tensor byte split of the GGUF not verified. Whether the output matrix is tied to the embedding was not checked.

## What is today's path and what limits it?

### Takeaway
Today the GPUs do attention, KV, output and 28 FFN layers; the boards do the other 24 FFN layers with rows split over all boards. The Q4_K core runs at 1 word per cycle and channel (25 GB/s per board, not the DDR4's 36.47), pads 16 %, and llama-server is started with one slot (`-np 1`).

### Cited Findings
- Boards hold FFN layers only; all boards work on the same layer, each on its rows; CPU computes a share — [docs/muse.md](../../docs/muse.md)
- Core limits: at most 4,096 columns, rows in steps of 2,048; padding costs 16 % of board time and memory; kTile = 4: 1 to 4 tokens take the same time, more take proportionally longer — [dense_ffn.hpp](../../host/include/tritfabric/dense_ffn.hpp)
- `muse.py` passes `-np 1`; with `--dflash`, 3 tokens are drafted — [muse.py](../../scripts/muse.py), [launchlib.py](../../scripts/launchlib.py)
- [M] DDR4 sustained read 36.47 GB/s per board, 175 MHz — [on-board report](../../reports/m4-gate-g4-onboard.md)
- [E] 0 / 1 / 2 / 3 / 4 boards: 3.1-5.3 / 3.2-3.6 / 5.5-5.6 / 7.1-7.3 / 8.4-8.5 tok/s boards only; with CPU share at 15 GB/s: 4.9-5.0 / 6.7-6.8 / 8.0-8.2 / 9.1-9.3 — [estimate_tps.py](../../scripts/estimate_tps.py) (re-run 2026-12-25)
- [S] dense_ffn is tested against simulated boards only; no real model, CUDA, board, --dflash or speed test — [docs/muse.md](../../docs/muse.md)
- [E] A 2-words-per-cycle Q4_K engine gives +12-14 % over best software (+19-27 % over boards-only) for Muse; 8-12 weeks, about 75 % ALMs, "tight" — [docs/bitstream-decision.md](../../docs/bitstream-decision.md)

### Inferences
- [E] 4 boards, 1 token: GPUs 52 ms + boards 63 ms + handoff about 4 ms = 119 ms = 8.4 tok/s. DDR4-limited ideal for the same 24 layers: 5.38 GB / (4 x 36.47 GB/s) = 37 ms. The gap (26 ms) is clock-limited engine plus padding.
- [E] Several users need no new bitstream: the boards already take 4 tokens in the time of one. What is missing is slots (`-np`), KV VRAM (0.3 GB per user, which pushes about 1.3 FFN layers per user onto the boards; ignored in the tables below) and a measurement of GPU time per batch.

### Gaps
- GPU time for a batched decode step on a 2060 + 1660 is unmeasured. It dominates the multi-user figures.
- Board round trip and per-layer handoff with llama.cpp on this PC are unmeasured.

## Which architectures raise tok/s or shared use, and by how much?

### Takeaway
Order of value [E]: (1) batching users on today's bitstream (4 boards: 8.4 to 21-24 aggregate at 4 users); (2) speculative decoding (13-15 single user today, 16-19 with a new engine); (3) an 8-tokens-per-pass DDR-limited FFN engine (10.8 single, 31-40 aggregate at 8). Putting the whole model on the boards shares best (about 67 aggregate at 8 users) but barely helps one user and needs the most new RTL.

### Cited Findings
- [S] New core (NC): 8 tokens per pass, Q4_K at 512 weights per cycle and 37.0 GB/s at 200 MHz on the DDR4 model; matrix unit uses 1,104 of 1,518 DSPs; total about 1,427 DSPs; no Quartus run, no board; sparse attention, output, sequencer and shell are open. It is designed for Qwen4, not Muse — [fpga/rtl/nc/README.md](../../fpga/rtl/nc/README.md)
- [S]/[E] NC also computes IQ3_XXS (3.09 bit) natively — same file
- [E] Repo assumption for GPU step cost: 1.45x for 2 tokens (derived), +0.30 to +0.45 per extra token — [estimate_bitstream.py](../../scripts/estimate_bitstream.py)
- [P] A single-FPGA LLaMA2-7B decoder reached about 85 % of theoretical DDR4 bandwidth — [arXiv 2502.10659](https://arxiv.org/abs/2502.10659)
- [P] CD-LLM is a published multi-FPGA batched-decoding system for 70B+ models on U250-class cards — [ACM TRETS](https://dl.acm.org/doi/10.1145/3771288) (search excerpt only; the author PDF returned 403, so no figures are used)

### Inferences
All [E]. Model (mine, extends estimate_tps.py):
- GPU time g(B) = 52 ms x (1 + k(B-1)), k = 0.30 to 0.45 (extrapolated beyond 4 tokens).
- Today's engine: board time = 24 x (words/175 MHz + 4000/175 MHz + 5.4 us), words = 4*64 + 1*160 per layer /board count as in muse.py (63 ms at 4 boards), x ceil(B/4) passes, x1.066 for 2-4 tokens.
- New DDR-limited engine (NC-style, unpadded): board time = 24 x 224 MB / (n x 36.47 GB/s) = 74 / 49 / 37 ms for 2 / 3 / 4 boards, for 1 to 8 tokens.
- Handoff 24 x 0.15 ms = 3.6 ms. No CPU share. tok/s = tokens / (g(B) + board + handoff).
- Worked example, 4 boards, new engine, B = 8: GPU 52 x 3.1..4.15 = 161..216 ms; + 37 + 3.6 = 202..257 ms; 8 / that = 31..40 tok/s.

**A and B: batching on today's bitstream vs. shared-pass engine** (aggregate tok/s, per user = aggregate / users)

| Users | today, 2 / 3 / 4 boards | 8-token engine, 2 / 3 / 4 boards |
|---:|---|---|
| 1 | 5.5 / 7.2 / 8.5 | 7.7 / 9.5 / 10.8 |
| 2 | 9.4-9.8 / 11.9-12.5 / 13.7-14.5 | 13-14 / 16-17 / 17-19 |
| 4 | 16-17 / 19-21 / 21-24 | 20-23 / 23-26 / 25-29 |
| 8 | 17-19 / 20-23 / 23-27 | 27-34 / 30-37 / 31-40 |

One board cannot hold 24 layers; see estimate_tps.py for 1 board (3.2-3.6).

**C: speculative decoding with batched verify.** Drafter (1.88 GB) takes about 8 layers of VRAM: 20 FFN layers on GPUs (GPU part 42 ms), 32 on the boards (3.6 / 2.4 / 1.8 GB per board at 2 / 3 / 4: fits). Assumed accepted tokens per step tau = 2.7 for 3 drafts (1+p+p^2+p^3 with p about 0.75) and 3.5 for 7 drafts (below the published 4.44 at block 16); draft time 8-15 ms (not measured). tok/s = tau / (42 ms x (1+k(B-1)) + board(32 layers) + draft + 32 x 0.15 ms).

| Variant, 1 user | 2 boards | 3 boards | 4 boards |
|---|---:|---:|---:|
| today's engine, 3 drafts (B=4) | 9-10 | 11-13 | 13-15 |
| 8-token engine, 3 drafts | 12-14 | 15-17 | 16-19 |
| 8-token engine, 7 drafts (B=8) | 12-15 | 13-17 | 14-18 |
| 8-token engine, 2 users x 3 drafts (aggregate) | 18-22 | 20-25 | 21-27 |

- 7 drafts do not beat 3 here because GPU verify cost is assumed to grow with batch. If a dense GPU step is mostly weight reading, k is lower and longer drafts win. Measure k first.
- With many users, drafting loses to plain batching (compare 2u spec 21-27 with 4-user batching 25-29).

**D: layer pipeline over boards** (each board holds 6 whole FFN layers). Same bytes and bandwidth as row split, so aggregate equals row split only when at least as many batches are in flight as boards. One token alone: 5.38 GB / 36.47 = 148 ms on the boards instead of 37 ms (4x worse). Capacity 4 x 21 layers. No gain; reject. Its only advantage is fewer host round trips.

**D2: pipeline between GPU stage and board stage** (two batches alternate, so neither side idles). Upper bound 2 / max(GPU stage, board stage) for 2 users: today 16 / 23 / 31, new engine 26 / 37 / 37 at 2 / 3 / 4 boards, against 9.6 / 12 / 14 with plain 2-user batching. Needs llama.cpp scheduler work, FFN layers regrouped so the stages are contiguous, and two GPUs counted as one stage. No single-user gain. Highest uncertainty; not verified that llama.cpp can do this for decode.

**E: GPU / board layer split.** Already optimal in kind: GPUs read faster (336 + 192 GB/s) than 4 boards (146 GB/s), so they keep as many layers as fit and the boards take the rest. Levers: q8_0/q4_0 KV to free VRAM, keep the drafter's cost in view, remove the 16 % padding (task 087 in docs/agent-tasks.md), CPU share for single chats. With batching the CPU share helps less, because CPU cost grows with tokens while board cost does not.

**F: whole model on the boards** (GPUs idle or drafting). Bytes per pass = 14.9 GB + 0.30 GB KV per user, DDR-limited on 4 boards: 1 user 104 ms = 9.6 tok/s; 4 users 110 ms = 36 aggregate; 8 users 119 ms = 67 aggregate. Ignores exchange, attention compute and norms, so it is an optimistic bound. Capacity: 19.3 - 14.9 = 4.4 GB left, enough for 8 users' KV at 16K (2.4 GB). Needs exactly 4 boards. Needs attention (local + global, gated), RoPE, norms, output top-k, sequencer and peer-to-peer exchange in RTL; none exists for Muse.

**G: lower-bit format (IQ3_XXS, 3.09 bit) in the FFN.** Bytes x 0.69: GPUs would hold about 41 FFN layers, boards 11 (1.7 GB total). With the 8-token engine: 1 user 13 / 14 / 15 tok/s at 2 / 3 / 4 boards; 8 users 33-43 / 34-45 / 35-46. Today's bitstream cannot do this for dense FFNs; NC's decoder can [S]. Quality risk is high: Meta's weights are distilled for INT4, and a 3-bit re-quantization has no quality measurement here.

**Effort and risk** (effort figures are rough guesses, not synthesis results)

| Option | Effort | Risk |
|---|---|---|
| A: `-np N`, KV in the plan, measure | days | low; GPU batch cost unknown; dense mode untested on hardware |
| C: `--dflash` on today's bitstream | exists (flag), needs measurement | medium; acceptance and draft time unknown; drafter costs VRAM |
| Padding removal (087) | 1-2 weeks software | low |
| Q4_K 2 words/cycle (4 tokens) | 8-12 weeks (repo) | timing/ALMs tight |
| B: NC matrix unit as Muse FFN engine behind today's shell | a few months | high; no Quartus run, DSP 1,104/1,518, timing at 200 MHz failed before on the old core |
| D2: GPU/board pipelining | weeks to months in llama.cpp | high |
| F: whole model on boards | many months | very high |
| G: 3-bit FFN | after B | quality |

**Recommended order:** first A and C on real boards (measure k, acceptance, draft time, handoff), then padding, then decide on B. Skip D. F only if sharing among about 8 users is the main goal.

### Gaps
- No published or measured figure for an Arria 10 running a dense 30B FFN offload. All tok/s above are model output.
- NC at 37 GB/s for Q4_K was simulated for Qwen4 matrix shapes, not Muse's; Muse's 6,656 columns may need padding in NC too (block granularity not checked).
- GPU-only multi-user throughput on this PC (without boards) was not modelled for B > 1, so the boards' share of the multi-user gain is not isolated.
- DFlash support for muse-glimmer in the repo's llama.cpp build is assumed from the repo docs, not tested.
