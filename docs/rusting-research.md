# RustingStrata on small cards: what was researched

What to use is in [rustingstrata.md](rustingstrata.md).

## All three cards: best settings, several users, window

Researched on 28 December 2026 with ten agents, about 120 web pages: [full report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/Qwen4%20in%20RustingStrata%20on%20three%20small%20cards.md), [notes](https://github.com/BenediktChlopik/bun-engine/tree/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/rustingstrata_three_cards).
**Nobody has published these steps for UD-IQ3_XXS with 1.9.1, and we have run none of them on a card.** All rows are for a window of 256K and 16 GB of RAM.

| | GTX 1660, 6 GB | RTX 2060, 6 GB | RTX 3060, 12 GB |
|---|---|---|---|
| window | 4 bits, in RAM | 4 bits, in RAM | **8 bits, on the card** |
| drafts per step | 1 | 1 | 1, then try 2 |
| tokens of a prompt read at once | 2,048 | 4,096 | 4,096 |
| `STRATA_CUDA_QSA_GATHER=65536` for long prompts | try it, small gain likely | try it, never measured | yes: 781 → 950 tok/s at 128K ([#377](https://github.com/RustingStudio/RustingStrata/pull/377)) |
| users at once | 1, the others wait; [2 in the pool](pools.md#several-chats-at-once) | 1, the others wait; 2 in the pool | 4, with 64K each on the card, with 256K each in RAM; a chat that writes alone drafts |
| long windows | | tensor cores for the search: `rusting tune` tries them | |
| experts on the card, simulated | 1,722 of 10,496 (16 %) | 1,681 (16 %) | 4,200 (40 %) |
| time to read a full window | about 20 minutes, estimated | not measured | about 5 minutes, with a similar file |

**`bin/bun-engine start rusting` now sets all of this by itself** (`--dry-run` shows it), except several users: `start rusting --users 4 --ctx 65536` on an RTX 3060. The window is in 4 bits only on a 6 or 8 GB card in a PC with less than 24 GB of RAM;
`--kv q8` keeps it in 8. `--plain` leaves everything out. `rusting tune` compares each of these settings on your card, and says at the end whether several chats at once write more in total than a queue.

The chapters below hold what the ten agents found: [measured speeds](#what-others-measured), [experts on the card](#how-much-of-the-model-lies-on-the-card), [the window](#the-window-256k-in-8-or-4-bits),
[reading](#reading-long-prompts), [writing](#writing), [16 GB of RAM](#with-16-gb-of-ram), [several users](#several-users-on-one-card), [preserved thinking](long-chats.md#preserved-thinking), [chats on the SSD](long-chats.md#chats-on-the-ssd), [replies in circles](long-chats.md#replies-that-go-in-circles), [a program hangs up](long-chats.md#a-program-hangs-up), [early exit, router, reading ahead](#early-exit-router-reading-ahead-what-works-without-training), [what we built](#what-we-built-from-it), [open questions](#open-questions). For two PCs see [below](two-pcs.md#rusting-two-pcs).

### What others measured

All from December 2026, by other people with other files. Read them as sizes, not as a race. "940 → 2,071" means before and after a change. The figures of a GTX 1660 with our file are [above](rustingstrata.md).

| Card, RAM of the PC | Engine and file | Window | Reads, tok/s | Writes, tok/s |
|---|---|---|---|---|
| RTX 3060, 29 GB | RustingStrata 1.6.1, **our file**, 1 draft | 128K, 8 bits | | 64-72 with 6,000 to 120,000 tokens in it ([video](https://www.youtube.com/watch?v=3n3b53zAclI)) |
| RTX 3060, 32 GB | a [fork](https://github.com/nzxl101/RustingStrata/tree/rtx3060-12gb-qwen4-35b), UD-Q4_K_XL, 1 draft | 256K, 16 → 8 bits | 374 with small pieces | 52 → 72-73 |
| RTX 3060 | RustingStrata with extra patches and the gather switch, GSQ-RCO IQ3_XXS, 1 draft ([#400](https://github.com/RustingStudio/RustingStrata/pull/400)) | 256K, 8 bits | 1,003-1,048 at 128K, 889-913 at 250K | 71-86 at 128K, 64-77 at 250K |
| RTX 3060, 32 GB | RustingStrata 1.8.4, GSQ-RCO IQ3_XXS, 2 drafts ([#456](https://github.com/RustingStudio/RustingStrata/issues/456)) | 512K, 8 and 4 bits | | 66-70, short chats |
| RTX 3060, **16 GB** | **Strata** 0.1.77, GSQ-RCO IQ3_XXS ([8](https://x.com/DogukanUrker/status/2130286285990625316) and [12 December](https://x.com/DogukanUrker/status/2131687368931369432)) | 256K, 4 bits | about 1,500 | **121-125** in short chats, 68-70 with 240,000 tokens |
| the same PC | llama.cpp, the same file | 256K | | 59 in short chats, 46 with 250,000 tokens |
| GTX 1660 SUPER, 256 GB | RustingStrata 1.8.6, UD-Q4_K_XL, 1 draft ([#565](https://github.com/RustingStudio/RustingStrata/issues/565)) | 256K, 8 bits, in RAM | 317 up to 79K, 271 up to 137K | 48, and 44 with 137,000 tokens |
| RTX 2060, 31 GB | RustingStrata 1.8.1, GSQ-RCO IQ3_XXS, no drafts ([commit](https://github.com/x-Pepsy/RustingStrata/commit/12f4e9e03afc7f26b3f326db90390ba5ca936d3b)) | 8 bits | 366, only 1,024 tokens | 54, only 32 tokens |
| RTX 2080 SUPER 8 GB, 64 GB (same generation as the RTX 2060) | a [fork](https://github.com/marcomartini97/RustingStrata/commit/a258fd47), GSQ-RCO IQ3_XXS, no drafts | 256K, 8 bits | 940 → 2,071 at 262K | 62 → 75.5 |
| RTX 3050 Laptop 6 GB, **16 GB** | [PolyStrata](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/bench-results/2026-12-18-community-rtx-3050-6gb-laptop-gpu-qwen4-35b-a3b-gsq-rco-iq2-s/README.md), GSQ-RCO IQ2_S, leaves out weak experts | 128K, 4 bits | 535-876 | 48-52 |

**For one fast chat on an RTX 3060, Strata is ahead.** What RustingStrata has over it is several chats at once with these files ([#11881](https://github.com/Niko1221/strata/issues/11881)). With 16 GB of RAM both owners took the smaller GSQ-RCO file for Strata.

### How much of the model lies on the card

Experts are the parts of the model that move between card and RAM. A few of them do most of the work: in [JetBrains' coding sessions](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/) 10 % of them served more than half of the look-ups, and 45 % served 93 %.
So the first ones that fit count most. On an RTX 3060 with a 256K window (our own simulation of the memory plan, of 10,496 experts; it says nothing about speed):

| Window | Experts on the card | with our memory switches |
|---|---:|---:|
| 16 bits, on the card (the engine's default) | 1,330 (13 %) | |
| **8 bits, on the card (our launcher)** | 3,312 (32 %) | **4,200 (40 %)** |
| 4 bits, on the card | 4,371 (42 %) | 5,176 (49 %) |
| 8 bits, in RAM | 5,150 (49 %) | 6,246 (60 %) |

Only the step from 16 to 8 bits is measured (+39 % writing). Whether the next ones pay is open: the owner of the fork gained nothing from still more experts, while in [another engine](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/research/qwen4/q3.18-gpu-resident-nvfp4-eval.md)
1.7 GB more for them brought 15 %, and a window in RAM cost 7 % writing and 15 % reading. `rusting tune` tries both ways to make room: the window in RAM it keeps if that is faster, the one in 4 bits it only reports, because answers change a little.

### The window: 256K, in 8 or 4 bits

| Stored in | Room at 256K | Distance from 16 bits | Remark |
|---|---:|---:|---|
| 16 bits (`f16`) | 5,120 MiB | 0 | too large for these cards |
| 8 bits (`q8`) | 2,720 MiB | 0.009 | two equal runs already differ by 0.004 |
| keys in 8, values in 4 bits (`--k q8 --v q4`) | 2,080 MiB | 0.013 | failed on long prompts up to 1.8.8; [repaired](https://github.com/RustingStudio/RustingStrata/commit/fa8036a7), no run published since |
| 4 bits (`q4`) | 1,440 MiB | 0.017 | [19 of 19](https://github.com/RustingStudio/RustingStrata/issues/222) test questions right, as with 8 bits |

- The distances come from [another engine](https://github.com/simplexai-labs/polystrata/pull/1219) with a similar file; lower is better. In [three filled windows](https://github.com/KyokoTanaami/strata-relic/blob/main/benchmarks/long_context_512k/SUMMARY.md) of 128K, 256K and 512K in 4 bits both hidden codes were found (Strata on an RTX 3060).
- **A long chat hardly writes slower** (48 against 44 tok/s in the first table). Only 10 of the 40 layers have a window, and each step reads just 2,048 tokens from it, however full it is; only the search for them grows ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [paper](https://arxiv.org/abs/2608.30320)).
- **More than 256K fits, but the answers are doubtful.** The model is made for 1,048,576 tokens. Its larger sibling with the same attention falls from 93 to 41 points at 512K when it must tell eight similar facts apart (same paper, table 3). Use 512K on the RTX 3060 only to look up single facts.
- **Leave alone:** `turbo2` (as large as `q4`), `turbo4` (reads 25 % slower than `q4`, [#222](https://github.com/RustingStudio/RustingStrata/issues/222)), and `STRATA_KV_GROW_MOE=1` in long chats (writes 14-15 % slower at 128K on an RTX 3060, [#400](https://github.com/RustingStudio/RustingStrata/pull/400)).

### Reading long prompts

What slows a prompt changes with its length. In pieces of 512 tokens 78-82 % of the time goes into copying experts to the card ([measured with llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/31450)). In larger pieces the card's own computing is the limit, and far into a long prompt the attention.

- **Larger pieces first.** An RTX 2060 read 855 instead of 542 tok/s with pieces of 4,096 instead of 1,024 tokens ([sweep](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2), 4-bit file). Our launcher allows 4,096 on an RTX and 2,048 on a GTX 1660.
- **`STRATA_CUDA_QSA_GATHER=65536`:** from token 65,536 on, the attention loads only the parts of the window that it has picked. A second owner of an RTX 3060 measured 15 % more at 194K. Switched on from the first token it costs 3 to 18 % on prompts up to 64K. On a GTX 1660 we expect 5 to 11 % at 128K, not more, because that card slows down less with the length.
- **RTX 2060:** the search and the reading of the picked parts on tensor cores, from the fork in the table above, are now our patch 32.
- **With 32 GB of RAM:** `--set STRATA_MLOCK_EXPERTS=1` read 937 instead of 656 tok/s on an RTX 3060 ([#380](https://github.com/RustingStudio/RustingStrata/issues/380), 32K prompt). It needs the size of the file plus 4 GB free, about 21.5 GB for ours, so it does nothing with 16 GB.

### Writing

- **One draft per step.** On a GTX 1660 SUPER it wrote 54.1 instead of 46.8 tok/s in a short chat and 48.6 instead of 45.4 behind 28,000 tokens ([#321](https://github.com/RustingStudio/RustingStrata/pull/321), 32K window). On a GTX 1660 with our file at 256K it brought 0 to 9 % ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)).
- **Two drafts only on the RTX 3060, and only after a test.** A data-centre card held to 12 GB gained 31 % with one and 42 % with two ([#592](https://github.com/RustingStudio/RustingStrata/pull/592)). The developers' own RTX 3060 fell from 61 to 37 tok/s with the second one, with an older model file ([docs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)).
- <a id="strata-for-the-3060"></a>**What Strata does on an RTX 3060, and what we took** (its source and notes at `464a7bd`, read on 29 December; the figures are its authors', with this model or its larger sibling):

  | in Strata | its figures on an RTX 3060 | in RustingStrata |
  |---|---|---|
  | up to 3 drafts, the next only while the last was 50 % sure | this model: 61 tok/s without, 71 with its small draft layer, 86 with the large one; 4 drafts only 69 | **new, patch 40:** `rusting tune` (also `--quick`) tries it and keeps it if this card writes faster with it; by hand `rusting run --draft-min-p 0.5`. Until now more than one draft was rare: only after 11 hits in 12 steps |
  | the CPU helps to read short prompts (below 1,024 tokens) | 28 % less time at 512 tokens, 20 to 26 % at 1,000 | there: `--prefill-cpu`, on by itself |
  | experts on the card preferred (`STRATA_ROUTE_PRIOR=1.5`) | stories +15 %, code +37 %, but 4.5 instead of 5.6 of 10 agent tasks solved | there, off: `--set STRATA_ROUTE_NEAR=1.5`. For chats, not for a coding agent |
  | weak missing experts left out | +10 to 24 % writing; off since its version 0.2.17, because answers change | there, off: `--tail-skip 6` |
  | the card computes a part of the missing experts from RAM | +30 % once that part fell from 55 to 20 % | there as `--host-share`, but only with the whole file in locked RAM (`--arena`), and slower in every measurement of its authors. Not taken |
  | a set of kernels for RTX 30 | +10 % together, most of them 0 to 3 % each | mostly not taken: they hang on Strata's own data layout. `STRATA_HC_FUSE` (patch 30) goes the same way as one, and **new, patch 53** (`STRATA_ROWS_IQ3=1`, off): rows of an IQ3 expert read together, as Strata reads several rows at once; **patch 54** (`STRATA_MOE_SWIGLU=1`, off): gate, up and SwiGLU of an expert in one kernel start, after `STRATA_GU_SWIGLU`. `STRATA_ATTN_DAILY` (+3.2 % there behind 30K tokens) has no counterpart to take over: it reads two cells a step, RustingStrata's attention four, and adds up the heads in the same bundled way |
  | our three Strata patches for RTX 30 (01 to 03) | none measured on an RTX 3060 | not taken: 01 does nothing for 3-bit files, 03 was only measured on an RTX 3090 |

  <a id="strata-switches"></a>**Strata's RTX 30 switches one by one** (30 December):

  | in Strata | in RustingStrata |
  |---|---|
  | `GU_SWIGLU`; several expert rows a warp | patches 54 and 53 |
  | `Q8_HOIST`, `Q80_ROWS1`, `Q8_V70`, `B6_MMVQ_ROWS` outside the experts | **new, patch 56** |
  | `PF_FUSE_COMBINE_WRITE`, `PF_FUSE_INJECT` | **new, patch 57** |
  | `HC_UPMIX`, `LFUSE`, `QFUSE`, `GR_UP75`, `HC_Q8_UP32` | patch 30 for Q8_0 (UD-IQ3_XXS), **new, patch 58** for BF16 (GSQ-RCO) |
  | `PLE_COMPACT`, `PLE_COPY_STREAM` | **new, patch 59** |
  | `ADAPT_LAG`, `CPU_IQ_ALL_EXACT1`, `SPEC_COST`, `--spec-min-p`, `ROUTE_PRIOR`, `RAM_ADAPT`, `QSA_ROWS` | patches 11, 12, 01, 40, 08, 49 with 51, 30 |
  | `ROUTE_TAIL_SKIP`, `PREFILL_CPU_SHARE` | its own `--tail-skip` and `--prefill-cpu` |
  | `I8_MMA`, `PF_FUSED_KQ`, `KQP_CUDA`, `DEQUANT_WIDE`, `DQ_FAST`; `ATTN_DAILY`, `ATTN_PF`, `QSA_SPLIT_ATTN`; `SIDE_MIXER`, `EXCHANGE_ROTATE` | nothing to do: prompts are multiplied in 8 bits without unpacking, attention reads 4 cells at once, side streams are there, nothing is copied back |
  | `PF_FUSED_SM40`, `MMVQ_IL_86Q`, `UC_SWZ`, `HC_BF16TC`, `VHEAD_BITPLANE` | not for a 3060: for bigger cards or other weights |
  | `HC_REQ8`, `EXPDEC` | not taken: slower on a 3060 (`HC_REQ8`) or with drafts (`EXPDEC`) |
  | `EMB_REUSE_ACCOUNT` | counts memory in Strata's own planner |

  <a id="strata-0248"></a>**New in Strata 0.2.48** (31 December; read, compared, nothing taken over yet). Most of it is for the RTX 50 (`sm_120`), whose kernels it joins further; its numbers are of an RTX 5090:

  | in Strata | in RustingStrata |
  |---|---|
  | `QSA_INDEX_FUSE`: the window search's key and query products, their copy, norm and rotation in one kernel start instead of five | patch 63 (`STRATA_QSA_INDEX_FUSE=1`): 1.9.1 already had the two products in one start; the other three are one now. Estimate 0.1 to 0.3 % |
  | `ROUTER_FUSE`: which experts a token needs (product, top 8, softmax, plan) in one start | **missing,** but Strata's needs all experts on the card: with UD-IQ3_XXS on 12 GB only where they fit |
  | `HC_FAST`, `HC_WIDE`: the hyper-connection read in one or two starts, four rows at once | patches 30, 56 and 58; Strata's further step is worth it from 9 tokens at once on |
  | `EXPERT_FAST`, `EXPERT_WIDE`, `Q8X`, `MMVQ_IL_75_PF` | patches 53, 54 and 56 (the last one is Strata's for a GTX 16 and RTX 20) |
  | `QSA_ATTN_FUSE`: attention loads K, V and the next piece while it computes | a part: 4 cells of K and V at once, not the next piece ahead |
  | `COPY_FAST`: no drafts of the draft layer while an answer copies text | `--bridge` does it, with its own rule |
  | `DRAFT_FUSE`: the draft layer's kernels joined | missing; matters less, one layer against 40 |
  | `PLE_FAST`, `PLE_DEDUP`: n-gram rows without a system call each, equal ones once | patch 11 asks for all rows at once; equal rows are read again, which costs microseconds |
  | `SPEC_FIT`, `FILE_CACHE_MIB`, `KV_SSD_SPILL`, `QSA_SELECT_H16` | `--specfit`, `STRATA_RAM_SET` (49), `--shelf`, `STRATA_QSA_F16` (15) |
  | several chats: a parked chat is no longer dropped as an old copy of another one with the same system prompt | does not have the fault: it drops a parked chat as old only if the new one continues it word for word |
  | `TP=2`: every layer split over two equal cards | nothing for three different PCs: it needs the cards in one PC |

  **New in llama.cpp:** a faster way to sort a prompt's tokens by expert on the CPU (for llama.cpp's own expert path), a fix for half-precision overflow in attention over long windows (RustingStrata adds up the weights in 32 bits), and drafting for HY4 Flash, which is another model.

  **Nothing of this is measured in RustingStrata,** and patches 40, 53, 54 and 56 to 59 never ran on a card. One draft stays the default until somebody has measured it.
- **Test drafts at your usual temperature.** Those runs always took the most likely word, and then more drafts are right.
- **Room on the card.** 256 instead of 512 MB kept free took a GTX 1660 SUPER from 50.1 to 54.1 tok/s ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)); `rusting tune` tries it. A desktop on the card takes 0.3 to 1 GB, room for 220 to 720 experts: use another output for the monitor, or no desktop.
- **Code.** An engine that stops drafting when it is unsure wrote 119 instead of 69 tok/s on an RTX 3060, and 93 instead of 72 in chats ([field reports](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/field-reports.md)). `--specfit` does the same here. Nobody has run it.
- **Clock.** 35 to 37 % more core clock on a GTX 1660 SUPER gave 8 to 16 % more writing ([#321](https://github.com/RustingStudio/RustingStrata/pull/321); the engine's version changed too). No measurement was found for memory clock, driver version or Resizable BAR on these cards.
- <a id="rusting-dflash"></a>**DFlash2 instead of MTP: new, `--dflash`, off unless you or the tuner turn it on.** A small model of its own guesses up to 7 tokens at once, and the big one checks them.

  ```bash
  bin/bun-engine download dflash2                    # 431 MB, once
  bin/bun-engine rusting tune                        # compares it with MTP on your card, keeps the faster one
  bin/bun-engine rusting run --dflash                # or by hand; --dflash --mtp 3: at most three guesses
  ```

  | Who measured | Where | MTP | DFlash2 |
  |---|---|---:|---:|
  | [ai-muninn](https://ai-muninn.com/en/blog/dgx-spark-qwen4-35b-a3b-vllm-dflash2), vLLM on a DGX Spark, **whole model in fast memory**, 2 MTP drafts | code | 111.2 tok/s | **171.8** |
  | | English prose | 83.5 | 83.4 |
  | | news | 88.2 | **95.3** |
  | [#456](https://github.com/RustingStudio/RustingStrata/issues/456), RustingStrata 1.8.4 on an RTX 3060, **experts on the CPU** | chat | **66 to 70** | 24 to 53 |

  - **Why it can lose here:** every guess that is checked needs its own experts, and five in six of those are on the CPU. On the DGX Spark that costs next to nothing. So how many it guesses follows its hits
    (`STRATA_DFLASH_GATE=1`), and it pauses when even one is wrong.
  - **Found and fixed on 29 December:** the engine kept this small model's memory for the whole 256K window, though it looks back at 2,048 tokens. Beside a file of 0.4 GB that took another 0.7 GB of the card (window in 8 bits).
    Now it keeps 2,048 tokens ([patch 46](../RUSTING_PATCHES.md)). What is on a GTX 1660 with 6 GB then, at 256K (simulated with the real shapes):

    | | experts on the card |
    |---|---:|
    | one MTP draft, the default | 1,706 |
    | DFlash2 before patch 46 | 698 |
    | **DFlash2 now** | **1,200** |

    It still costs about 500 experts against MTP: its file and its buffers.
  - The 2,048 are from the description of the original model; the file itself we could not open here. If it looks back further, its guesses get a little worse, the text does not. To compare: `--set STRATA_DFLASH_WINDOW=8192`.
  - The drafts are checked, so the answers stay the same. One chat on one card, not with `--parallel`, `--rpc` or `--split`. **No speed measured by us.**

### With 16 GB of RAM

- **The RAM runs out before the card.** On a 6 GB card about 11 GB of experts stay in RAM. By our count a full window then leaves 0.1 GB free in 8 bits and 1.4 GB in 4 bits. That is why the launcher takes 4 bits there.
- **See whether the SSD helps out:** run `vmstat 1` while the model writes. If the column `bi` stays high, experts come from the SSD, and a smaller file is the next step:
  `bin/bun-engine download UD-IQ2_S` (ask first), then `QUANT_NAME=UD-IQ2_S bin/bun-engine start rusting`. It has 14.0 instead of 17.2 GB and strays about 1.7 times as far from the original, with 94.7 instead of 94.8 % in Unsloth's own tasks ([copy of the table](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks)).
- **Leave off:** `--arena` and `STRATA_MLOCK_EXPERTS` (they want the whole file in RAM), `STRATA_NO_PAGEOUT`, and `--host-share` (17-27 instead of 72-79 tok/s on two cards, [#468](https://github.com/RustingStudio/RustingStrata/issues/468)).

### Several users on one card

- **6 GB: let them wait in line.** Nobody has measured chats that share a step on such a card. On an RTX 3060 that held 22 % of the experts, two chats together wrote 62-66 tok/s, and a single one with a draft wrote 61 ([hosting](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md), [benchmarks](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)).
  Strata makes them wait on a 6 GB laptop card and wrote 38, 45 and 46 tok/s in total with 1, 2 and 4 requests ([#11881](https://github.com/Niko1221/strata/issues/11881)).
- **RTX 3060: four at once.** They wrote 73-79 tok/s in total, 1.2 to 1.3 times the line. Eight gained nothing more. RustingStrata has no drafts with `--parallel`; our patch 33 adds them for a chat that writes alone.
- **Reading an old chat again costs far more.** Four agents in turn on a GTX 1660 SUPER spent 2 h 13 min of 2 h 47 min on it. A chat of 137,000 tokens took 460 s after it had been dropped, and 21-24 s from RAM ([#565](https://github.com/RustingStudio/RustingStrata/issues/565)). 1.9.1 repairs one cause: chats with the same system prompt pushed each other out.
- **`--cache-ram`:** 2 GB hold about 197,000 tokens in 8 bits or 373,000 in 4 bits, for all chats put aside together. RustingStrata stores a chat and its last reply twice and so holds half of that; our patch 31 stores them once.
- **One key for all who trust each other:** the engine then reads a common system prompt only once. With keys of their own everybody's is read anew ([roadmap](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/ROADMAP.md)).

## Early exit, router, reading ahead: what works without training

Three ideas from papers, each in the form that needs no training (29 December 2026). **None has run on a card or with the real engine; no speed is promised.**

| Idea | What is built | Switch | Answers |
|---|---|---|---|
| **Early exit.** Easy words do not need every layer | the model drafts by itself without its middle layers and with only the experts on the card; the check afterwards runs every layer ([SWIFT](https://arxiv.org/abs/2410.06916), [CLaSp](https://arxiv.org/abs/2505.24196); on Llama up to 1.7 times) | `rusting run --draft-skip 20-35` (patch 42), in place of the draft head | same |
| **A router that knows the card** | experts on the card are preferred only for the weaker places; the model's two strongest choices stay, wherever they lie ([cache prior](https://arxiv.org/abs/2412.00099)) | `--set STRATA_ROUTE_NEAR=1.5,2` (patch 42) | change |
| **Reading while a tool runs** | a small server in front of the engine lets it read the tool's result before the program sends it ([Sleep-time Compute](https://arxiv.org/abs/2504.13171), [PASTE](https://arxiv.org/abs/2603.18897)) | `rusting ahead` | same |

- **Leaving at half the layers is not possible with Qwen4:** a layer in the middle can only be read as words after training for it ([LayerSkip](https://arxiv.org/abs/2404.16710)), and no such Qwen4 was found. So the middle is
  skipped and the end stays. Qwen4's own draft head may well be faster; `rusting tune` compares both and keeps a range only where it writes faster.
- **The router** changes answers, so `rusting tune` only tells what it would give.

```bash
bin/bun-engine start rusting                                      # the engine, port 8080
bin/bun-engine rusting ahead --files ~/project                    # port 8091: point the coding agent at http://127.0.0.1:8091/v1
curl -s http://127.0.0.1:8091/ahead                               # guesses right and wrong, seconds to the first word after each
```

It listens on this PC only, answers no web page of another site and passes only the API on ([why](security.md#security)). [`diet`](long-chats.md#chats-without-an-end) reads ahead in its own way (the next, shortened version of the chat): use one of the two in
front of an engine; the two behind each other are not tried. `rusting ahead` guesses only two things: a file inside `--files`, shown the way the program showed two files before, and a tool that has so far answered the same when asked the same. A request of the program ends the reading at once.
A wrong guess is not free: the engine may have to read a part of the chat again. With fewer than half of the last 8 guesses right it pauses for 20 tool calls. Only `/v1/chat/completions`; the Messages API passes through unread.
It helps only where the tool or the program takes longer than a moment; a file that is read within milliseconds leaves nothing to gain.

## What we built from it

None of it (patches 30 to 33) has run on a real card; how it was checked is in [RUSTING_PATCHES.md](../RUSTING_PATCHES.md#what-was-checked).

| Change | Cards | What it could bring | How it is used |
|---|---|---|---|
| Each card starts with the settings of the table; the tuner also measures behind 120,000 tokens | all, most on the RTX 3060 | +39 % writing at 256K, measured by one owner for the 8 bits alone | by itself |
| [One address for two PCs](two-pcs.md#rusting-two-pcs) | laptop and server | two chats at once, about the sum of both cards | `pool add ... --url`, `pool add both --among` |
| [One model on two PCs](two-pcs.md#qwen4-as-one-model-on-two-pcs) | laptop and server | half the model in each PC's RAM; both cards read a prompt together, and write together for two chats | `cluster --rusting` (patches 29, 35, 36) |
| What was read stays: the reply with `--parallel`, the start of the last two turns, one copy of a chat put aside | all | up to several minutes less for a chat that would be read again | by itself (patch 31) |
| Two faster kernels that upstream uses on AMD cards only (1.9.3 has a part of the first on NVIDIA itself) | all | +2 to +5 % writing, estimated against 1.9.1 | the first by itself, the second if the tuner finds it faster (patch 30) |
| Drafts on a `--parallel` server while a single chat writes | RTX 3060 | what one draft brings a single chat | by itself with several users; on 6 GB `--mtp 1` (patch 33) |
| Search of the window on tensor cores | RTX 2060 | a part of 940 → 2,071 tok/s at 262K | if the tuner finds it faster (patch 32) |
| SpecFit really chooses the number of drafts | all, most on the RTX 3060 | in another engine +73 % on code over no drafts | `--specfit`, tried by the tuner |

## New in llama.cpp and Strata: what helps RustingStrata

**Worth taking over:** Unsloth's new files of Qwen4 (no code needed) and two kernels, [#90](https://github.com/BenediktChlopik/bun-engine/issues/90). The table has the rest.

Read on 30 December 2026: the 19 changes in llama.cpp since our version (b13791, up to `2bbde6c`) and everything in Strata from 0.2.44 to 0.2.46 (`60ae5d10`). By message and, where a change could matter here, by code. **Nothing was run,
and the figures are their authors'.** Most of it is for other models (Hy4.1, NemoChonk), other cards (AMD, Intel, Apple, RTX 50) and Strata's own app.

| Change | What it could bring here | Verdict |
|---|---|---|
| Strata: the CPU's share of the work comes back after a slow moment (`630ab367`) | RustingStrata measures its share for every layer all the time, and probes again | has it |
| Strata: the draft layer skips prompt rows that nothing reads (`d48f15f1`) | there it only fills its window, nothing else is computed | has it |
| Strata: experts that are on the card leave the file cache; chats go to the SSD directly; side requests spare the long chat (`e24c0394`, `0bcab671`) | `MADV_PAGEOUT`, `--shelf` (patch 37), `STRATA_KEEP_LONG` (patch 49) | has it |
| llama.cpp: saved chats readable by their owner only (`3e9bf4a`) | the shelf's files are, too | has it |
| llama.cpp: one loop less in a decode kernel (`cf8334d`) | RustingStrata has kernels of its own there | nothing to take |

**For RustingStrata nothing depends on a newer version of either.** The daily job stopped following both on 29 December ([why](https://github.com/BenediktChlopik/bun-engine/issues/77)) and follows them again since 30 December, putting each newer version that fits on main by itself.

<a id="open-questions"></a>**Where the sources disagree, and what nobody has measured:** [#86](https://github.com/BenediktChlopik/bun-engine/issues/86).

## Several users at once and faster prompts: the switches

**Built as [patches 19 to 24](../patches/rustingstrata/README.md)**, each with a switch of its own and off unless asked. **None has run on a card, and no speed is measured.**
The papers behind them, and what their authors measured: [#114](https://github.com/BenediktChlopik/bun-engine/issues/114).

**Where RustingStrata stood with 1.9.1** ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs), [its own figures](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md)):

- With `--parallel N` up to 4 chats share a step. On an RTX 3060 with Qwen4 (Q5_K_M, 30 GB of RAM) 1 / 2 / 4 / 8 chats wrote 44 / 62 / 73 / 72 tok/s in total: **more than 4 at once gain nothing.**
- Prompts are read one after the other, and between two pieces the other chats write for as long as the piece took. Bigger pieces read faster but stop the others longer: 4,096 tokens paused them for 2.2 s, 512 for 0.4 s.
- There are no MTP drafts, and the checkpoints inside a long prompt exist for one chat only. (1.9.3 keeps context checkpoints for every chat, `--ctx-checkpoints`, but does not start one chat from another's.)

**What is built, and how to turn it on:** `bin/bun-engine rusting tune` tries all of it with 2, 4 and 8 chats and keeps what is faster. By hand:

```bash
bin/bun-engine rusting run --parallel 4 --set STRATA_PF_WAVE=1 --set STRATA_CKPT=1     # check: "env     :" names them
```

| Patch | Switch | For | Compared with the paper it comes from |
|---|---|---|---|
| 19 AgentServe | `STRATA_QUEUE=1` | a short message is answered while a long prompt is being read | only the order; the card is not divided |
| 20 Layered Prefill | `STRATA_PF_WAVE=1` | faster prompts: experts are copied once for 8,192 tokens instead of once for 2,048 | the experts of a layer come over PCIe; needs about 0.6 GB more of the experts' video memory while a prompt is read |
| 21 FrontierReplay, HiState | `STRATA_CKPT=1`, `STRATA_CKPT_DIR=DIR` | another question about the same long text starts from what is already read; also for a second chat of the same key | the points are the context checkpoints of 1.9.3, every 4,096 tokens (with patch 20 every 8,192); `_DIR` needs them on |
| 22 BigRabbit | `STRATA_RIGHT_SIZE=1` | the best number of chats per step, found while running | the others take turns instead of being parked |
| 23 Ostinato | `STRATA_SHORT_CPU=1` | messages below 256 tokens: the CPU computes the missing experts, nothing is copied | one card; **answers can differ slightly** |
| 24 Bevy | `STRATA_RUN_AHEAD=1` | chats do not wait for each other's experts, layer by layer | a missing expert goes into the RAM and to the CPU, not to the card |

Uses RustingStrata by Vasyl Trefilov.
