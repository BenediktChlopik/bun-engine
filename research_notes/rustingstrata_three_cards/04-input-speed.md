# Input tok/s: reading prompts faster when a part of the experts is not on the card

Notes of 28 December 2026. "Local" = read in the local copy (RustingStrata 1.9.1 = 5090dc56, Strata 464a7bd of 25 December). Strata and llama.cpp numbers are not RustingStrata's.
**E** = my own estimate, arithmetic under "How the estimates were made". Nothing was run here.

## Short answer

Three limits follow each other. In pieces of 512 tokens it is the copying of experts; from about 2,048 tokens on it is the card's own computing; behind a certain length it is the sparse attention, which in RustingStrata gets
slower with every token already read. For that last limit 1.9.1 has a switch that is off: `STRATA_CUDA_QSA_GATHER=65536` took an RTX 3060 with Qwen4 from 781 to 950 tok/s at 128K, and a later run with the gather read 250K at 913 tok/s. Used from the start of a prompt it is slower up to about 64K.
Missing in RustingStrata and in our patches are (1) a tensor-core version of that attention, as Strata has it, (2) reading missing experts from the SSD past the page cache together with a fixed set of experts in RAM, which counts on
16 GB, and (3) a few small savings. On a GTX 1660 the switch is probably worth much more than on the RTX 3060, and from about 16K on (E, nobody has measured it).

## Corrections to what we had

| We wrote | Now |
|---|---|
| "No CUDA figure for the sparse-attention gather was found" (kernels_and_prefill, engine_gaps) | There are two sets, both on an RTX 3060 with Qwen4, in PR 377 (rows 9-11) |
| RTX 3060 12 GB: only upstream's own docs (known.md) | PR 377 and PR 400 add Qwen4 with RustingStrata: 64K 1,064, 128K 781-1,048, 194K 520-599, 250K 913 tok/s (rows 9, 9a, 10) |
| Qwen4's hyper-connection matrices are BF16, so plain cores on a GTX 1660 (engine_gaps) | True for the GSQ-RCO files. Unsloth's UD files carry them as Q8_0, which takes the int8 path (row 24) |
| Our tuner decides about the gather | It reads 22,500 tokens. Its first try `auto` means 2,048 x 50 = 102,400 tokens and can never switch on there; the second, 16384, covers only the last 6,000 tokens. **For this switch use `rusting tune --fill 65536` on a GTX 1660 (a fair test of 16384) and `--fill 131072` on an RTX card** (with 65536 tokens `auto` still never switches on). 65536 as a threshold is not among its tries; compare it by hand: `rusting run --set STRATA_CUDA_QSA_GATHER=65536` |

## Findings

### 1. What limits the reading

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 1 | **Copying, llama.cpp, almost our PC.** RTX 5060 Ti 16 GB on PCIe 4.0 x8, Ryzen 7 9700X, 16 GB of RAM, b12977, Qwen4-35B-A3B Q4_K_M, experts of 22 layers in RAM, 13,190 tokens in micro-batches of 512: 218.5 GB copied, 78-82 % of the time blocked in copies, 462 tok/s. 512 tokens use about 201 of a layer's 256 experts. With the CPU computing them instead (`--no-op-offload`): 19.9 GB, **786 tok/s** | [discussion 31450](https://github.com/ggml-org/llama.cpp/discussions/31450) | 6 Dec 2026 | primary, a user, 3 runs | high for that PC; llama.cpp does not overlap copying and computing, RustingStrata does |
| 2 | **Copying, RTX 3060 12 GB**, PCIe 4.0, Ryzen 5600X, 32 GB of RAM, an old llama.cpp (b6xxx), Qwen3.6-35B-A3B Q4_K_M, `-ncmoe 26`, 2,048 tokens at once: the card idles about 42 % of the time. Page-locked weights alone +21 %; with copies beside the computing 1,143 -> 1,880 tok/s; same text at temperature 0. At 2,048 tokens nearly all 256 experts of a layer are used, so asking the router first saves nothing | [issue 25859](https://github.com/ggml-org/llama.cpp/issues/25859) | 18 Jul 2026 | primary, a user | high for the finding, the build is old |
| 3 | **Computing, no tensor cores, pieces of 512.** Tesla P4 8 GB (sm_61, PCIe 3.0 x16, 11.9 GB/s measured), Strata 0.1.41, Flash-Next IQ3_XXS, 252 GB of RAM, 8K tokens, 78.9 tok/s: waiting for copies 6 %, sorting/unpacking/issuing experts 30 %, expert products 24 %, other projections 30 %, hyper-connections 5 %, attention 4.5 %, DeltaNet recurrence 1 %, n-gram table 0.2 %. 263 GB copied, of them only 31 GB different. Pieces of up to 1,792: 114.8 tok/s, 193 GB | [P4 report](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-10-09-community-p4-prefill-roofline) (local), shares added up by me | 9 Oct 2026 | primary | high; other model, other engine |
| 4 | **Nearly all experts on the card.** Tesla P40 24 GB (no tensor cores), Strata 0.1.43.1, Flash-Next IQ3_S, 98 GB of RAM, 7K tokens: projections 36 %, experts 28 %, hyper-connections 13 %, attention 12 %, DeltaNet recurrence 3 %, table 0.5 %, copies 0.2 % | [P40 profile](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-10-12-p40-sm61-kernels) (local) | 12 Oct 2026 | primary | high; other model |
| 5 | Already known, fits: GTX 1650, Qwen3.6, 32K in RustingStrata: products 51 %, attention 45 %, DeltaNet 1.5 % | [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152), earlier notes | 2026 | primary | high |
| 6 | **Speed against piece size is a straight line** in ms per token: `a + b / piece`. RTX 3060 Laptop 6 GB: a = 0.65 ms, b = 495 ms per pass (predicts 881 at 1,024, measured 894). RTX 2060: a = 0.94, b = 922. GTX 1660 SUPER at 1,300 MHz: a = 3.0, b = 410 | my fit to [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222), the x-Pepsy fork and USAGE.md (figures in known.md) | - | E on primary data | medium: two or three points per card |
| 7 | **SSD, the experts do not fit in RAM.** RTX 3060 *Laptop* 6 GB, Ryzen 7 5800H, 27 GB of RAM, PCIe 3.0 NVMe, Strata 0.1.39, Flash-Next Q2_0: 12.9K tokens in pieces of 512 moved about 509 GB of experts, 95 tok/s | [Strata issue 1670](https://github.com/Niko1221/Strata/issues/1670) | 9 Oct 2026 | primary, a user | high; the model is far larger than Qwen4 |
| 8 | n-gram table: 16 rows a token, read from the drive (local, `src/model.rs`). GTX 1660 SUPER, 28K tokens: 400 tok/s from the SSD, 424 from RAM. Not a main limit | [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/docs/USAGE.md) (known) | Dec 2026 | primary | high |

### 2. Attention at depth

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 9 | RustingStrata 1.8.1, sm_86, Qwen4 GSQ file (the tester's card is an RTX 3060; his usual settings: q8 window on the card, pieces of 4,096). Default / gather from the start / gather from 65,536 on: 64K 1,063.9 / 1,030.5 / - ; 128K **781.3 / 933.6 / 950.0** tok/s | [PR 377](https://github.com/RustingStudio/RustingStrata/pull/377) | 11 Dec 2026 | primary | high; RAM not stated |
| 9a | Same author, RTX 3060 12 GB, GSQ IQ3_XXS, q8 window on the card with room for 262,144 tokens, `--mtp 1`, six CPU threads, his gather patch on (threshold not stated): **128K 1,047.7, 250K 913.4 tok/s**. No run without the gather | [PR 400](https://github.com/RustingStudio/RustingStrata/pull/400), read in the copy this research run had saved | 12 Dec 2026 | primary | high; build and RAM not stated |
| 10 | Second tester, one RTX 3060, UD-Q5_K_M, q8, pieces of 4,096, gather from the start: 16K -18 %, 32K -14 %, 64K -7 %, 100K -1 %, 194K +15 %. With the switch near 100K: 194K 520 -> 599; four RTX 3060 at 497K 1,372 -> 2,444 | same | 11 Dec 2026 | primary | high |
| 11 | Not the same bits: greedy text parts after about 50-100 characters, as with every change of rounding. Needle tests at 10/50/90 % depth pass with both | same | 11 Dec 2026 | primary | high |
| 12 | The CUDA gather computes one token per block, in FP32, without tensor cores, and loads every chosen cell again for the next token. Only the AMD backend has a matrix-core version (+12-14 % at 16-32K) | `src/cuda/kernels.cu`, `docs/HIP.md` (local) | 1.9.1 | primary | high |
| 13 | Strata has it on tensor cores. Tesla V100 32 GB, UD-IQ4_XS of Flash-Next, int8 window: one piece's attention 38.1 -> 13.4 ms, prompts of 7K / 29K / 114K +15 / +18 / +15 %. Needles 15 of 15 with both; the outputs move about as much as with another piece size | [V100 report](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-10-03-v100-prompt-attn/README.md) (local) | 3 Oct 2026 | primary | high |
| 14 | So Strata hardly slows down with depth on an **RTX 3060 12 GB** (i7-12700, 64 GB, Windows, 0.1.41, Flash-Next IQ3_XXS): 884 / 894 / 867 / 806 tok/s at 32K / 64K / 128K / 260K | [RTX 3060 report](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-10-09-community-rtx-3060-0141/README.md) (local) | 9 Oct 2026 | primary | high |
| 15 | Search for the cells: `STRATA_SELECT_TWO_PASS` scores roughly first and exactly only at the cut-off, same cells. RTX 3090: 256K +5.2 %, 128K +2.2 %, 32K nothing. RTX 30 and newer | [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md) (local) | Dec 2026 | primary | medium |
| 15a | **Window in RAM** (`--kv-host all`, what `rusting run` sets on 6 GB cards from a 64K window on): for every piece the engine first copies all earlier rows of each attention layer to the card, gather or not; only a wave (patch 20) copies them once for several pieces. The gather runs there too and asks for no tensor cores | `src/gpu_model/prefill.rs`, `src/cuda/mod.rs`, `scripts/launchers/rusting.py` (local) | 1.9.1 + patches | primary, code read, not run | high for the code. Cost (E) for 256K: 0.06 ms a token in pieces of 2,048, 0.23 in pieces of 512 |

### 3. Copying and the SSD: what others do

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 16 | **Layer by layer** (our patch 20 is the same idea) on the PC of row 7: 12.9K 95 -> 443, 51.5K 62.5 -> 415 tok/s, 223.7K in about 520 instead of 2,500 s; 509 -> 79 GB moved; writing unchanged. RX 7800 XT 16 GB, IQ3_XXS, 60K: 897 -> 1,177 | [issue 1670](https://github.com/Niko1221/Strata/issues/1670) | 9-18 Oct 2026 | primary, two users | high there; the first case waited for the SSD |
| 17 | It loses where big pieces fit. Strata's code: 8 GB RTX 3060 Ti / 3070 cards with pieces of 5,376-6,912 read 16K prompts 23-38 % slower with it, because at 4,096 and more the wait for copies is 0.2 % or less. Its opt-in set for RTX 30 therefore takes the walk only below 4,096 | `engine/src/program/generate.cpp` (local) | Dec 2026 | primary, maintainers' comment | medium: numbers without a report |
| 18 | **SSD past the page cache.** llama.cpp reads missing experts with direct I/O, 8 threads, into 32 pinned buffers of 2 MiB, each uploaded as soon as it is full, and does so by itself when the experts exceed 1.2 times the free RAM | [llama.app](https://llama.app/docs/moe-cache), [PR 33698](https://github.com/ggml-org/llama.cpp/pull/33698) | Dec 2026 | primary | high |
| 19 | Its gain for prompts: RTX 5060 Ti, Qwen3-30B-A3B Q6_K, PC held to 16 GB (experts 1.42 x RAM) 106.5 -> 146.2 tok/s, 8 GB 42.9 -> 140.3, 20 GB (1.13 x) no gain. Second PC with 14.7 GB of RAM, ratios 1.40-3.86: +24 to +67 %. Same output | [PR 33698](https://github.com/ggml-org/llama.cpp/pull/33698) | 5-8 Dec 2026 | primary, two testers | high |
| 20 | Same effect in Strata: RTX 4070 SUPER, 32 GB of RAM, Q2_0, 17K tokens: 442 -> 630 tok/s by unbuffered reading alone, 45,079 -> 343 page faults. A check per expert (in RAM: copy, else direct I/O) gave +3-27 % reading and +11-17 % writing, as prompts no longer push out the experts that writing needs | [issue 1670](https://github.com/Niko1221/Strata/issues/1670) | 9-14 Oct 2026 | primary | high |
| 21 | **Fixed RAM set plus a planner** that takes the piece size with the fewest bytes from the drive. RTX 3060 12 GB, 20 GB of experts in RAM, drive slowed to 450 MB/s: 20.4K tokens 334 -> 822 tok/s, 26.1 -> 2.7 GB read. With a real NVMe and 32 GB it changes nothing | [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md) (local) | Oct 2026 | primary | high |
| 22 | RustingStrata 1.9.1 reads missing experts through the memory-mapped file (`MADV_WILLNEED`, then a copy into a 64 MB pinned ring by up to 4 threads). No direct I/O, no check what is in RAM, no fixed set. No open pull request brings them (titles checked) | `src/weights.rs`, `src/cuda/mod.rs` (local) | 1.9.1 | primary | high |
| 23 | KTransformers with SGLang: from a set length on (1,024-4,096 suggested) whole layers go to the card for reading, below it CPU and card share. Needs room for one layer. No speed on 6-12 GB cards there | [kt-kernel](https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel) | read 28 Dec 2026 | primary | high |

### 4. Small savings that are missing

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 24 | On CUDA the hyper-connection step rounds the same 8,192 numbers a token to int8 twice; the AMD path reuses them. One flag (`SAME_X` for `inject` in `hc_read`), same bits. UD files carry these matrices as Q8_0 | `src/gpu_model.rs`, `src/cuda/mod.rs`; Strata's `settings-register.json` (local) | 1.9.1 | primary | high that it is there, gain about 1 % (E) |
| 25 | `STRATA_STAGE_EARLY` (our tuner tries 96 and 192) has its fine waits only on AMD. On CUDA the first step that needs one early expert waits for all of them. `mark` and `wait_mark` exist in the CUDA code and could be used | `src/backend.rs`, `src/cuda/mod.rs` (local) | 1.9.1 | primary | high |
| 26 | The n-gram rows of a piece are unpacked just before it starts, so the card runs dry for that time. Strata did it beside the computing: RTX 5070, 762 -> 790 tok/s, same bits | `src/model.rs`; [report](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-09-28-prefill-speed/README.md) (local) | Sep 2026 | primary | medium |
| 27 | Our patch 20 copies a layer's experts once per wave but computes them per piece; Strata puts the rows of all pieces into one product. 2,048 tokens give an expert 64 rows on average, a tile holds 128 | patch 20, `prefill.cpp`, `backend.rs` (local) | - | primary | gain 4-7 % (E, weak) |

### 5. Papers that are not in known.md

| Paper | What it brings here | Measured on |
|---|---|---|
| [QUILT, 2610.11134](https://arxiv.org/abs/2610.11134) (8 Oct 2026) | Neighbouring tokens choose mostly the same cells (two neighbours share at least 78-86 %, GLM-5.3). Loading them once: attention 17-54 % shorter on average, first token up to 36.8 % sooner. A part drops weak cells, the sharing itself is exact | Ascend 910C, no GPU |
| [PageWeaver, 2610.11201](https://arxiv.org/abs/2610.11201) (8 Oct 2026) | Eight neighbours per block: the attention call 1.70 x as fast as FlashInfer, whole prompts +7.9 to +14.4 %. Sorting tokens by similarity adds under 1 % | H200, MiniMax-M3 |
| [DeepInfer-Mac, 2610.36564](https://arxiv.org/abs/2610.36564) (Oct 2026) | Reads experts from the SSD past the page cache; prompts stay slow (3,764 tokens in 309 s) | MacBook Air M4, 24 GB |
| [Profile of a 552B MoE, 2612.38926](https://arxiv.org/abs/2612.38926) (Dec 2026) | 128 tokens in 10.07 s: experts on the CPU 5.58, attention 4.04. Pieces of 128 instead of 16 tokens up to 14 % faster. Nothing to take over | two Tesla P40, 448 GB of RAM |

DeltaNet papers found, abstract only: FlashQLA 2611.32039 (several GPUs), 2612.12960 (Intel AMX CPUs), DeltaFlow 2612.06791 (own hardware), BLoCS-GDN 2612.27978. No consumer card in what I saw, and the recurrence is only 1-3 % of the time (rows 3-5): leave it.

## How the estimates were made

- **Piece size:** row 6. For IQ3_XXS on the RTX 2060 I took b x 0.72 (1.2 instead of 1.67 MB per expert) = 664 ms.
- **Depth, RTX 3060:** from row 9, with d = thousands of tokens already read: default 0.600 + 0.0106 d, gather 0.870 + 0.0032 d ms per token, equal at 36K. Check: switching at 64K gives about 940 tok/s at 128K, measured 950. PR 400 is 10 % faster at 128K; scaled to that, the formula gives 884 tok/s at 250K, measured 913. For the second tester's larger file it is too high (194K: +40 %, measured +15 %).
  So attention at depth is about 36 % of the time of a 64K prompt, 53 % at 128K and 69 % at 256K.
- **Depth, GTX 1660:** PR 152 (1660 SUPER, 1,200 MHz, Qwen3.6: 560.8 / 419.4 / 312.6 at 4K / 16K / 32K) gives 0.10 ms per 1,000 tokens of depth; at 1,785 MHz 0.067. That is six times the RTX 3060's. The gather itself I took as 2.0-2.5 times the
  RTX 3060's cost (192 against 360 GB/s, 5.0 against 12.7 TFLOP/s). Check: 1.25 + 0.067 x 11.25 + 410 / 512 = 2.80 ms = 357 tok/s for 22.5K tokens in pieces of 512; measured on the user's card 343-366.
  From 64K on: pieces of 2,048 (410 / 2,048 = 0.20 ms for copying), window in RAM, gather from 16,384 on. The two ways cost the same at 9-11K.
- **Window in RAM:** 85 MB per 8,192 tokens with `--kv q8` (comment in `scripts/launchers/rusting_tune.py`), 11.9 GB/s (row 3): on average 120 ms a piece for a 256K prompt.
- **SSD, 6 GB card, 16 GB of RAM:** while a prompt is read 997-1,482 of 10,496 experts are on the card (our simulation), so about 11 GB are not. The page cache has 10-12.5 GB (assumed: system 2-2.5, engine 1, window 0.2-2.7).
  It just fits or just does not. If Linux drops what is needed next, one pass reads up to 11 GB: 7-11 s at the 1.0-1.6 GB/s that one tester of PR 33698 saw through mmap, about 4 s at his 2.5-3 GB/s with direct I/O. In pieces of 2,048 a GTX 1660
  would fall from about 420 to 130-170 tok/s. **Worst case, not observed.**

## What to do on which card

**First, on every card:** one 64K prompt with `STRATA_PF_PROF=1` (prints the time per part and piece), and `iostat 1` beside it. If the SSD reads more than a few hundred MB/s after the first pieces, the RAM is the limit and the SSD row below comes first.

| Card | Step | Effect | Answers | Effort |
|---|---|---|---|---|
| **GTX 1660**, PCIe 3.0 | pieces of 2,048 instead of 512 (patch 16, set by `rusting run`) | about 334 -> 417 tok/s at 28K (E); 4,096 only +5 % more | same | done |
| | **`STRATA_CUDA_QSA_GATHER=16384`**, tested with 64K or more | E: 22.5K +6-9 %; 64K 273 -> 425-470; 128K 170 -> 375-435; 256K 97 -> 310-380 tok/s. Nobody has run it without tensor cores or with the window in RAM; the code allows both | rounding | a setting |
| | then: a gather that loads shared cells once for 4-8 neighbours and uses packed FP16 | no figure for such a card | rounding | large, new kernel |
| **RTX 2060**, PCIe 3.0 | bigger pieces or waves: `STRATA_CHUNK_MAX=4096`, `STRATA_PF_WAVE=1` | measured with IQ4_XS: 1,024 -> 4,096 tokens 542 -> 855. IQ3_XXS (E): 2,048 / 4,096 / waves of 8,192 = 790 / 900 / 975. Copying weighs most here: fast kernels, slow link, few experts on the card | same | settings |
| | int8 tensor cores (patch 06) | not measured | rounding | done |
| | gather from 65,536 on; crossing point between 25K and 70K (E) | unknown on this card | rounding | a setting |
| **RTX 3060**, PCIe 4.0 | **`STRATA_CUDA_QSA_GATHER=65536`** and `--chunk 4096` | measured +22 % at 128K, +15 % at 194K; 250K 913 tok/s with it (row 9a), without it no figure (E: 520-580) | rounding | a setting |
| | gather on tensor cores after Strata (MIT), then the two-pass search | E: another 15-20 % at 128-250K (0.27 ms / 2.8 = 0.10 ms, factor from the V100): 128K 1,048 -> 1,250, 250K 913 -> 1,060 | rounding | large, one kernel |
| | waves (patch 20): leave off with pieces of 4,096 or more | no gain or a loss (row 17) | same | - |
| **All, 16 GB of RAM** | keep a fixed set of the most used missing experts in RAM and let the others go right after use (`MADV_PAGEOUT`), so a pass reads 1-2 GB from the SSD instead of up to 11 | only if the SSD is busy: up to 2-3 x in the worst case (E); row 21 measured 2.5 x on a slow drive | same | medium, no new kernel; my idea after rows 20-21 |
| | direct I/O into the pinned ring for experts that are not in RAM | row 19: +24-67 % at 1.4 x the RAM and more, nothing at 1.13 x. Qwen4 UD-IQ3_XXS lies near 1, larger files gain more | same | medium |
| | `--prefill-cpu` for additions up to about 1,000 tokens | RTX 3060 Laptop: 512 tokens +25 %, 1,024 +10 %, 2,048 nothing (known) | rounding | a setting |
| | rows 24-26 | about 1 % + a little + up to 3 % (E) | same | small |

**Order I would take:** gather thresholds (a setting; measured on the RTX 3060 only) -> look at the SSD -> RAM set if it is busy -> tensor-core gather for the RTX cards.

## Contradictions

- **Layer by layer:** four to six times as fast on a 6 GB laptop that waited for the SSD, and two RTX A4000 read 32K in 27.7 instead of 141.8 s (`release-notes-0.2.7.md`, local); but two RTX A6000 read 32K 37-55 % sooner without it
  (`sm120_series.hpp`, local; off by default since 2 November) and 8 GB RTX 30 cards lose 23-38 %. It helps where copies or the SSD are not hidden behind computing.
- **Where the gather pays on an RTX 3060:** one tester -3 % at 64K and +19.5 % at 128K, the other -7 %, -1 % at 100K and +15 % at 194K (larger file). AMD's default is 8K.
- **Copy or let the CPU compute, pieces of 512:** RTX 5060 Ti on PCIe 4.0 x8: CPU 1.7 x as fast. Two R9700 on PCIe 5.0 x8 with a Ryzen 9 9950X: copying 25 % faster (both in discussion 31450).
- **Copies beside computing:** most of +64 % for one tester (row 2), no gain or a loss for another with small experts (issue 25859).
- **Direct I/O near the RAM limit:** at 1.42 x prompts +37 % but writing -31 % (a virtual machine); at 1.40 x prompts +24 % and writing faster too (real PC).
- **`STRATA_KV_PREFETCH`:** its author measured 4-5 % faster prompts from 32K on (two RTX 3080, window in RAM), Strata's maintainers 4-5 % slower on an RTX 5070 (`KV_PREFETCH.md`, `settings-register.json`, local).

## Not found

- A time split for Qwen4 on a GTX 1660, RTX 2060 or RTX 3060 in RustingStrata, at any length.
- The gather on a card without tensor cores, on an RTX 20 or with the window in RAM; any prompt above 32K on a GTX 1660; 250K on an RTX 3060 without the gather.
- Whether UD-IQ3_XXS on 16 GB of RAM reads the SSD during a prompt. The only RustingStrata report with 16 GB (issue 656) is Windows, bench text, 4K.
- A 2026 paper outside known.md that speeds up prompts for MoE models with experts in RAM or on SSD and measured a 6-12 GB card. New ones are about the sparse attention, on data-centre chips.
- Prompt speeds of KTransformers or SGLang on 6-12 GB cards.
- Not read: Strata PR 3976 itself, Strata PR 8 (source of row 17), LiteTopK's shared rows on small cards.
