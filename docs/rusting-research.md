# RustingStrata on small cards: what was researched

What to use is in [rustingstrata.md](rustingstrata.md).

## All three cards: best settings, several users, window

Researched on 28 December 2026 with ten agents, about 120 web pages: [full report](<../reports/Qwen4 in RustingStrata on three small cards.md>), [notes](../research_notes/rustingstrata_three_cards/).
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
  | a set of kernels for RTX 30 | +10 % together, most of them 0 to 3 % each | not taken: they hang on Strata's own data layout. `STRATA_HC_FUSE` (patch 30) goes the same way |
  | our three Strata patches for RTX 30 (01 to 03) | none measured on an RTX 3060 | not taken: 01 does nothing for 3-bit files, 03 was only measured on an RTX 3090 |

  **Nothing of this is measured in RustingStrata,** and patch 40 is compiled and unit-tested, but never ran on a card. One draft stays the default until somebody has measured it.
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
- **RTX 3060: four at once.** They wrote 73-79 tok/s in total, 1.2 to 1.3 times the line. Eight gained nothing more. 1.9.1 has no drafts with `--parallel`; our patch 33 adds them for a chat that writes alone.
- **Reading an old chat again costs far more.** Four agents in turn on a GTX 1660 SUPER spent 2 h 13 min of 2 h 47 min on it. A chat of 137,000 tokens took 460 s after it had been dropped, and 21-24 s from RAM ([#565](https://github.com/RustingStudio/RustingStrata/issues/565)). 1.9.1 repairs one cause: chats with the same system prompt pushed each other out.
- **`--cache-ram`:** 2 GB hold about 197,000 tokens in 8 bits or 373,000 in 4 bits, for all chats put aside together. 1.9.1 stores a chat and its last reply twice and so holds half of that; our patch 31 stores them once.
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
| Two faster kernels that 1.9.1 uses on AMD cards only | all | +2 to +5 % writing, estimated | the first by itself, the second if the tuner finds it faster (patch 30) |
| Drafts on a `--parallel` server while a single chat writes | RTX 3060 | what one draft brings a single chat | by itself with several users; on 6 GB `--mtp 1` (patch 33) |
| Search of the window on tensor cores | RTX 2060 | a part of 940 → 2,071 tok/s at 262K | if the tuner finds it faster (patch 32) |
| SpecFit really chooses the number of drafts | all, most on the RTX 3060 | in another engine +73 % on code over no drafts | `--specfit`, tried by the tuner |

**Not built:** a fixed set of the most used experts in RAM ([idea](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/BACKENDS.md)). It only helps while the SSD is busy, needs a higher memory-lock limit from the administrator, and Linux already keeps what is used often.

## New in llama.cpp and Strata: what helps RustingStrata

Read on 30 December 2026: the 19 changes in llama.cpp since our version (b13791, up to `2bbde6c`) and everything in Strata from 0.2.44 to 0.2.46 (`60ae5d10`). By message and, where a change could matter here, by code. **Nothing was run,
and the figures are their authors'.** Most of it is for other models (Hy4.1, NemoChonk), other cards (AMD, Intel, Apple, RTX 50) and Strata's own app.

| Change | What it could bring here | Verdict |
|---|---|---|
| **Unsloth's new files of Qwen4, "Dynamic v3.5"** (28 December; Strata moved to them in `d78904b1`). UD-IQ3_XXS has 17.30 instead of 17.21 GB, the n-gram table is the same | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) names higher accuracy and 10-20 % less thinking. Less thinking means earlier answers at the same tok/s | **take it, no code needed:** [`get LINK --new`](commands.md#a-model-from-a-hugging-face-link). Not tried with RustingStrata; measure again afterwards, the old figures are from the old file |
| **Strata's fused prompt kernels for RTX 20** (`moe_fused_iq.cu`, on by default since `2456fee3`): one kernel for an expert's three matrices | an RTX 2060's prompts. Strata measured UD-IQ3_XXS on an RTX 20 card: 16 % faster at 4K and 5 % at 16K than tensor cores in 16 bits, which RustingStrata uses there; 38-40 % faster than separate 8-bit kernels | **worth it, but days of work:** a file of 5,268 lines to adapt, and a card to measure on. It also says that our `STRATA_TURING_I8=1` (separate 8-bit kernels) is probably no gain |
| **llama.cpp's hyper-connection kernels for prompts** (`e7cf044`): a thread takes 16 bytes instead of one value | RustingStrata's `hc_mix` and `hc_write` take one value of 4 bytes a thread, too. Those reads and writes need at least 2-3 % of a prompt's time on our three cards (calculated from 12 MB a token and the cards' memory speed), so the gain is a few percent at most. Same bits | possible, small |
| Strata: the CPU's share of the work comes back after a slow moment (`630ab367`) | RustingStrata measures its share for every layer all the time, and probes again | has it |
| Strata: the draft layer skips prompt rows that nothing reads (`d48f15f1`) | there it only fills its window, nothing else is computed | has it |
| Strata: experts that are on the card leave the file cache; chats go to the SSD directly; side requests spare the long chat (`e24c0394`, `0bcab671`) | `MADV_PAGEOUT`, `--shelf` (patch 37), `STRATA_KEEP_LONG` (patch 49) | has it |
| llama.cpp: saved chats readable by their owner only (`3e9bf4a`) | the shelf's files are, too | has it |
| llama.cpp: one loop less in a decode kernel (`cf8334d`) | RustingStrata has kernels of its own there | nothing to take |

**So our versions of both stay** (`follow = off`, [why](https://github.com/BenediktChlopik/bun-engine/issues/77)): for RustingStrata nothing depends on a newer one. Moving them by hand still clashes with two of our patches: `12-tandem-ggml-cuda` with llama.cpp's hyper-connection change above, and
`04-draft-store` with Strata's `suffix_drafter`.

## Open questions

<details>
<summary>Where the sources disagree, and what nobody has measured</summary>

**The sources disagree on:**

- **Two drafts on 12 GB:** +42 % on the data-centre card, a loss of 35 % on the developers' RTX 3060. The loss was measured before the model got its new draft layer on 7 December.
- **More experts on the RTX 3060:** one owner saw no gain beyond a quarter of them. The data-centre card wrote 25 % faster without drafts when it had 12 instead of 8 GB.
- **A window in 4 bits:** it strays twice as far as 8 bits do, yet small tests found no more wrong answers. The vLLM project says the model was trained for such a window ([source](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)); Qwen's own page does not mention it.
- **Smaller files:** the makers of GSQ-RCO IQ3_XXS see no loss against the original ([source](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)). A competitor's test puts it level with the smaller UD-IQ2_S ([source](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)).

**Nobody has measured:**

- RustingStrata on a 12 GB card in a PC with 16 GB of RAM, or version 1.9 on any RTX 3060
- our file with a 256K window on an RTX 2060 in any engine, or on an RTX 3060 in RustingStrata
- the gather switch on a GTX 16 or RTX 20 card, or with the window in RAM
- several chats that share a step on a 6 GB card
- drafts at a normal temperature on these three cards, in RustingStrata

Of the 15 claims that the report rests on, one agent went back to every source: seven held, seven needed a correction (mostly a condition that had been dropped), and one is contested (two drafts on the RTX 3060). Reddit could not be opened.

</details>

## Faster on a GTX 1660 or RTX 2060: what others found

Searched on 27 December 2026: the engine's releases, issues and pull requests, its 191 forks (seven of them read closely) and users' reports.
**Every figure is its author's; none was repeated by us.** They come from different files, windows and versions, so do not add the gains up. Nobody has
published a comparison with our setup (UD-IQ3_XXS, 256K). All sources: [notes](../research_notes/rustingstrata_turing/).

**1.9.1 alone is slower than 1.9.0.** On a GTX 1660 SUPER it wrote 53.6 tok/s, and 1.9.1 wrote 51.2; both read about 715 ([#656](https://github.com/RustingStudio/RustingStrata/issues/656), IQ4_XS
file, 16K window). 1.9.1 leaves room for fewer experts on the card (442 instead of 483). Our patch 02 is meant to undo that ([version](rustingstrata.md)).

**Settings that 1.9.0 and 1.9.1 have already:**

| Setting | What was measured | Card and file | In `rusting tune`? |
|---|---|---|---|
| `--kv-host all --chunk 2048`, window in 4 bits | writes 37.6 → 44.3, reads 315 → 311 (256K) | GTX 1660 SUPER held at 1,300 MHz, UD-IQ2_XXS ([docs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)) | yes |
| `--mtp 1` | writes 51.2 → 59.6; almost nothing for gredo11dev with our file | the same ([#592](https://github.com/RustingStudio/RustingStrata/pull/592)) | yes |
| `--kv q4` instead of `q8` | writes 28.1 → 39.9 with pieces of 4096, reads the same (845, 858); answers can change | RTX 2060, UD-IQ4_XS, 128K ([sweep](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)) | late, only told |
| `--chunk 1024` against `4096` | writes 50.5 against 44.8, reads 542 against 855 | the same sweep, `--kv q4`, 8 threads | yes |
| `--set STRATA_ADAPT_EVERY=4` | writes about 3 % faster | GTX 1660 SUPER, IQ2_S ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)) | yes |
| `--set STRATA_COLD_KEEP=1 --set STRATA_NO_PAGEOUT=1`: experts stay in the file cache | no figure of their own, only with the first patch below. **With 16 GB of RAM leave `STRATA_NO_PAGEOUT` off:** what it switches off took the first prompt after a restart from 94 to 334 tok/s (RTX 3060, a larger model) | GTX 1650 | with 24 GB of RAM or more |
| `--set STRATA_GEMM_FMA=1`: prompts with integer math instead of tensor cores | nothing published; it can also be slower | RTX 2060 only; a GTX 1660 does this by itself | on an RTX 20, only told |

**Changes that 1.9.0 does not have.** Fitted to our 1.9.1 as [patches](../patches/rustingstrata/README.md), each its own switch and off by default (our own five for 6 GB cards are [above](rustingstrata.md#rusting-patches)). **The figures are the authors'; ours never ran on a card:**

| Change | What its author measured | Same answers? | Here |
|---|---|---|---|
| [helton-godoy `3f899655`](https://github.com/helton-godoy/RustingStrata/commit/3f899655): reading ahead outside the worker threads, with the two file cache settings above | GTX 1650: writes 17-21 % faster | yes | `STRATA_CPU_PREFETCH=1` |
| [eiselems `e7a31c79`](https://github.com/eiselems/RustingStrata/commit/e7a31c79): the prompt buffer holds experts between prompts | RTX 3070, up to 120K: writes 6-10 % faster | yes | `STRATA_LEND_PREFILL=1` |
| [eiselems `9c9cfa1c`](https://github.com/eiselems/RustingStrata/commit/9c9cfa1c): fewer kernel starts, expert swaps later | RTX 3070: writes 5 % faster | intended | the late swaps: `STRATA_SWAP_DEFER=1`, `STRATA_PLE_WILLNEED=1`. The rest changes kernels; 1.9.1 has them in another form, but only for AMD cards: `STRATA_HC_FUSE=1` opens that for NVIDIA ([patch 30](../patches/rustingstrata/README.md)) |
| [helton-godoy `4cfd12d8`](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8): small cache on the card for a window kept in RAM, our case at 256K | GTX 1650, toy model: writes 27.3 → 34.2 | yes, on a tiny model | `STRATA_KV_BLOCK_CACHE=64`, written anew: there it works with `--kv f16` only, and a full cache can give wrong cells |
| [st0rer `6cc03181`](https://github.com/st0rer/RustingStrata/commit/6cc03181): prompts on int8 tensor cores (RTX 2060 only) | no comparison | prompts are rounded as on a GTX 1660 | `STRATA_TURING_I8=1` |
| [marcomartini97](https://github.com/marcomartini97/RustingStrata) `33c50a62`, `6e4b2fe8`: a long window searched and read on tensor cores (RTX 2060 only) | RTX 2080 SUPER, 64 GB of RAM, together with other changes: reads 262,000 tokens at 2,071 instead of 940 | rounds a little differently | `STRATA_QSA_TC=1` |
| [initialed85 `11a7e05a`](https://github.com/initialed85/RustingStrata/commit/11a7e05a): drafts with `--parallel` | RX 9070 XT, one chat: writes 95-100 → 145-149; four chats slower than without drafts | yes | `STRATA_PARALLEL_DRAFTS=1`, only while a single chat writes |
| [upstream `85ba5282`](https://github.com/RustingStudio/RustingStrata/commit/85ba5282), new in 1.9.1: copies weights to the card with several threads | RTX 3060: first token after 8.9 instead of 10.3 s with another model; writing unchanged | yes | in 1.9.1 |

**What to leave alone:**

- [motchii709's fork](https://github.com/motchii709/RustingStrata) for a GTX 1650 advertises 44.4 tok/s. That drops experts (`--tail-skip 4`, answers change); without it a benchmark gave
  29.7 and real text 11.9. `rusting tune` tries `--tail-skip 6` and only tells what it gives.
- `STRATA_KV_GROW_MOE=1`: a [fork](https://github.com/st0rer/RustingStrata/commit/a2edc0f1) reports a crash of the card on this generation, and 1.9.0 has the same code there.
- Choosing experts because they are on the card already (`STRATA_ROUTE_NEAR`, tried by `rusting tune` and never kept): faster, but Strata itself [solved fewer tasks](https://github.com/Niko1221/strata/blob/main/docs/DETAILS.md) with it (4.5 instead of 5.6 of 10).

**A smaller file** is the other way: [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) has 14.0 instead of 17.2 GB of weights, so more of it fits.
Its makers report no loss. On an RTX 2060 with another engine it [wrote 47.6 tok/s](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip) (64K window). As published it takes about 56 GB of disk with its own n-gram table; by the source `--ple FILE` can name the 11.5 GB table of UD-IQ3_XXS instead (about 27 GB together, read in the code only). Not tried here.

## Faster on a GTX 1660 or RTX 2060: what papers add

Searched on 27 December 2026 with four questions: drafting, expert offload, kernels and prompt reading, and what RustingStrata 1.9.0 lacks (read in its source).
**No paper measured a GTX 1660 or an RTX 2060** (one used a 6 GB card, a Tesla from 2011), so nothing below is a forecast, and the factors do not multiply.
**Settings come first,** `--chunk 2048` and `--mtp 1`; no paper beats them on paper. Report in German:
[RustingStrata schneller auf 1660 und 2060](<../reports/RustingStrata schneller auf 1660 und 2060.md>); all sources: [notes](<../research_notes/RustingStrata schneller auf 1660 und 2060/>).
★ = passages of the paper read, not only the abstract.

**Writing**

| Paper | Idea | What its authors measured | Same answers? | Here |
|---|---|---|---|---|
| [CCAMoE](https://arxiv.org/abs/2611.28550) ★ | drafts only with experts that are on the card already, and loads what the check will need meanwhile | RTX 3080 10 GB, PCIe 3.0: 1.34x over KTransformers (whole engines compared); at a 12 GB budget one draft was the best length. No code seen | yes | `STRATA_CACHE_DRAFT=2`, without the early loading. By our estimate hardly better than `--mtp 1` |
| [SpecFit](https://arxiv.org/abs/2610.15417) ★, [EVICT](https://arxiv.org/abs/2605.00342) | as many drafts as pay off, counting the extra experts | SpecFit: 21.6 % over the same drafter with 48 experts per layer in the cache, 29.2 % with 12; [its repository](https://github.com/Chlience/SpecFit) says real end-to-end speed is not shown | yes | `--specfit`: chains, not trees; drafts from the context too |
| [LuckySpec](https://arxiv.org/abs/2612.19204) ★, [AcceptMoE](https://arxiv.org/abs/2608.02989) ★ | while checking drafts, leave out weak experts, **only those not on the card** | Qwen4 in Strata on an L4, half of the experts cached: 58.3 tok/s plain, 84.2 with drafts, 89.7 with this; GSM8K stays at 96 %. Leaving out experts on the card too: 86 % | **no** | `STRATA_COPRUNE=1` |
| [S2-MoE](https://github.com/angerybob/S2-MoE) (a llama.cpp fork, MIT) | drafting made for offloaded experts | 1.2-2.9x on an RTX 4090 with offload | not checked | not built |

*Why drafts gain so little here:* a check needs the experts of all its tokens, for Qwen4 on average 16.9 different ones per layer with 2 drafts and 24.2 with 4, instead of 8 (LuckySpec).
RustingStrata picks the draft length by accepted tokens only; the extra experts are not counted. So 1 or 2 drafts, not more.

**Experts that do not fit, above all with 16 GB of RAM**

| Paper | Idea | What its authors measured | Same answers? | Here |
|---|---|---|---|---|
| [Expert Tiering](https://arxiv.org/abs/2612.15161) (Strata's own, on a DGX Spark), [SSD-LLaMA](https://arxiv.org/abs/2609.18110) | read missing experts from the SSD together, and compute the ones in RAM meanwhile | 24.1 → 27.9 tok/s for computing meanwhile; SSD-LLaMA 2.6x and 4.1x over the mapped file, 16 GB of RAM, RTX 5090, much larger models. RustingStrata 1.9.0 **already asks for a layer's missing experts together** ([source](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L156-L160)); missing were the computing meanwhile and a reader outside the worker threads (fork `3f899655`, table above). So expect much less | yes | `STRATA_EXPERT_TIERING=1` |
| [CECAR](https://arxiv.org/abs/2611.20119) ★, [PSR](https://arxiv.org/abs/2610.34721) ★ | prefer experts that are loaded already | 2.8 → 12.5 tok/s with every miss from the SSD, 0.5 points lower; PSR on a Qwen with the same 256 experts: 1.25x | **no** | `STRATA_ROUTE_NEAR=1.5` |
| [Fewer Expert Transfers](https://arxiv.org/abs/2611.15842) ★ | give up the expert that was used least lately, older uses counting less | 14 % fewer copies than LRU. RustingStrata already does something like it | yes | not needed |
| [PSA](https://arxiv.org/abs/2612.40067) | keep the parts of the window on the card that the search picks again and again | see the fork `4cfd12d8` above | yes | `STRATA_KV_BLOCK_CACHE=64` |

Everything under "Here" is a [patch of ours](../patches/rustingstrata/README.md): off by default, tried by `rusting tune`. On an RTX 2060 the tuner kept none of 19 to 24; patch 20 did read a long prompt faster ([numbers](results.md#rtx-2060-measured)). Not built: LiteTopK (a faster window search). The search
takes about 1 % of the time of a 22K prompt and perhaps 10 % at a full 256K (our estimate), and Qwen4 picks blocks of the window, which the paper's method is not made for.

**Reading prompts:** the better leads are in the engines, not in papers.

- **RTX 2060:** RustingStrata has integer kernels for prompts on a GTX 1660 (`dp4a`) and on RTX 30 and newer. An RTX 2060 gets fp16, although it has integer tensor cores
  (`m8n8k16`, used by Strata and llama.cpp). `--set STRATA_GEMM_FMA=1` gives it the GTX 1660's way, `--set STRATA_TURING_I8=1` our kernel for its tensor cores, after a fork (table above). Not compared on a card.
- **Both, at 256K:** each piece of a prompt copies the missing experts again, so `--chunk 512` may be the brake: 512 / 1024 / 2048 gave 618 / 894 / 1,120 tok/s on an RTX 3060 Laptop 6 GB
  ([#222](https://github.com/RustingStudio/RustingStrata/issues/222), IQ4_XS, 2K prompt). Bigger pieces take room from the experts: on a GTX 1660 SUPER 4096 read hardly faster than 2048 and wrote slower. `rusting tune` tries it.
- **RTX 2060 with Strata:** two switches for RTX 20 cards are not among its defaults: `--set STRATA_PREFILL_CPU_SHARE_MAX=6144 --set STRATA_PREFILL_CPU_SHARE_NT=32`. On an RTX 2060 SUPER they took
  a 30K prompt from 20.1 to 19.1 s (single runs, [#10236](https://github.com/Niko1221/Strata/issues/10236)).
- **llama.cpp on an RTX 2060:** our `llama build` compiles for GTX 10 and RTX 30 (`61-virtual;80-virtual`). That is right for a GTX 1660, where a build for its own generation read about five times slower
  ([#30524](https://github.com/ggml-org/llama.cpp/issues/30524)), but an RTX 2060 then probably runs without its tensor cores. Compare `bin/bun-engine llama build -DCMAKE_CUDA_ARCHITECTURES=75`.
- **Agents:** add to the chat, never rewrite it. Deleting old tool output saved 33 % of the prompt but six times more text had to be read again, and 26 instead of 29 of 100 tasks were solved
  ([2610.34763](https://arxiv.org/abs/2610.34763) ★). Shorten tool output before it enters the chat.

**Not worth building here:** loading the next layer's experts onto the card in advance (over PCIe 3.0 even perfect guesses took 1.65 times as long as computing them on the CPU,
[Myla](https://arxiv.org/abs/2612.13878) ★); a cleverer expert cache alone (3 % to 24 % of the experts on a GTX 1660 SUPER gave 18 %, and the window moved to RAM as well); faster kernels for the linear
attention (1.5 % of the time of a 32K prompt on a GTX 1650); replacing a missing expert by a similar one (GSM8K 0.70 → 0.07, [SpecMD](https://arxiv.org/abs/2602.03921)).

**Measure first** ([commands per card](<../reports/RustingStrata schneller auf 1660 und 2060.md#testreihenfolge-für-jede-karte>)): the 28-32 tok/s come from a PC with a Ryzen 5 2600, a SATA SSD and 31 GB of RAM. Whether the CPU, PCIe or the SSD is the limit on the target PC (Ryzen 7 5800X, NVMe, 16 GB) is unknown,
and it decides which table counts. `--set STRATA_PF_PROF=1` prints where a prompt's time goes.

## Several users at once and faster prompts: which papers fit

Searched and read on 28 December 2026 (★ = passages read, not only the abstract). **The six chosen ones are built** as [patches 19 to 24](../patches/rustingstrata/README.md), each with a switch of its own and off
unless asked. **None has run on a card, and no speed is measured.** No paper measured a 6 GB card.

**Where RustingStrata stands today** ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs), [its own figures](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md)):

- With `--parallel N` up to 4 chats share a step. On an RTX 3060 with Qwen4 (Q5_K_M, 30 GB of RAM) 1 / 2 / 4 / 8 chats wrote 44 / 62 / 73 / 72 tok/s in total: **more than 4 at once gain nothing.**
- Prompts are read one after the other, and between two pieces the other chats write for as long as the piece took. Bigger pieces read faster but stop the others longer: 4,096 tokens paused them for 2.2 s, 512 for 0.4 s.
- There are no MTP drafts, and the checkpoints inside a long prompt exist for one chat only.

**What is built, and how to turn it on:** `bin/bun-engine rusting tune` tries all of it with 2, 4 and 8 chats and keeps what is faster. By hand:

```bash
bin/bun-engine rusting run --parallel 4 --set STRATA_PF_WAVE=1 --set STRATA_CKPT=1     # check: "env     :" names them
```

| Patch | Switch | For | What differs from the paper |
|---|---|---|---|
| 19 AgentServe | `STRATA_QUEUE=1` | a short message is answered while a long prompt is being read | only the order; the card is not divided |
| 20 Layered Prefill | `STRATA_PF_WAVE=1` | faster prompts: experts are copied once for 8,192 tokens instead of once for 2,048 | the experts of a layer come over PCIe; needs about 0.6 GB more of the experts' video memory while a prompt is read |
| 21 FrontierReplay, HiState | `STRATA_CKPT=1`, `STRATA_CKPT_DIR=DIR` | another question about the same long text starts from what is already read; also for a second chat of the same key | the points lie every 4,096 tokens (with patch 20 every 8,192) |
| 22 BigRabbit | `STRATA_RIGHT_SIZE=1` | the best number of chats per step, found while running | the others take turns instead of being parked |
| 23 Ostinato | `STRATA_SHORT_CPU=1` | messages below 256 tokens: the CPU computes the missing experts, nothing is copied | one card; **answers can differ slightly** |
| 24 Bevy | `STRATA_RUN_AHEAD=1` | chats do not wait for each other's experts, layer by layer | a missing expert goes into the RAM and to the CPU, not to the card |

| | Paper | Idea | What its authors measured | Same answers? | For us |
|---|---|---|---|---|---|
| **1** | [Layered Prefill](https://arxiv.org/abs/2510.08055) ★ | read the prompt layer by layer, not piece by piece: each layer's experts are loaded once for the whole prompt, and other chats write between two layers | 39 % fewer expert loads on long prompts, first token after 1.24 instead of 3.00 s, on H100s that hold the whole model. With pieces of 2,048 tokens it was no faster there | yes | **both goals at once.** Here experts come over PCIe, so repeated loading costs far more than in the paper |
| **2** | [BigRabbit](https://arxiv.org/abs/2612.22935) ★, [code](https://github.com/ProjectDMX/BigRabbit) | finds the best number of chats per step while running, and parks the newest in RAM when there are too many | up to 1.75x Strata's total, 64 sessions, RTX 4090 and larger. For Qwen3.6-35B the best number fell from 16 to 4 as chats grew from 1K to 30K tokens | not stated | small first step: measure the best number per PC. All of it is 12,900 lines |
| **3** | [AgentServe](https://arxiv.org/abs/2603.10342) ★ | new long prompts wait in their own queue, short additions go first, within a budget that follows the writing speed | first token up to 2.8x sooner, writing up to 2.7x steadier; models that fit the card (RTX A5000, 5090) | not stated; only the order changes | the queue rules only, not the splitting of the card. Smallest change of all |
| **4** | [FrontierReplay](https://arxiv.org/abs/2611.26020) ★, [HiState](https://arxiv.org/abs/2610.41508) ★ | more points from which a chat can be continued, for models with recurrent layers like Qwen4; HiState keeps them on the SSD | FrontierReplay: median first token 16-46 % sooner on Qwen3.5-9B. HiState: the slowest 1 % up to 5.73x sooner (H100) | FrontierReplay: yes, except at near ties | checkpoints for every chat, and one shared system prompt for all users of a key |
| 5 | [Ostinato](https://arxiv.org/abs/2611.11533) ★ | additions below 512 tokens: experts on the card there, the others on the CPU, nothing copied | wait after a tool call 47-55 % shorter (four RTX 4090D) | its stated aim | close to `--prefill-cpu`; new would be the limit by length |
| 6 | [Bevy](https://arxiv.org/abs/2611.04794) ★ | chats whose experts are there run ahead while the others wait for theirs | up to 3.46x llama.cpp in total, on machines with shared memory | yes | only if the SSD is the limit (16 GB of RAM); a large change |

**Why number 1 first, an estimate:** a prompt of 22,500 tokens in pieces of 512 passes all layers 44 times. If about 12 GB of experts are not on the card, that is some 500 GB over PCIe 3.0, more than 40 of the 61.5 s
that gredo11dev measured with 1.9.0. Pieces of 2,048 tokens (our patch 16) need about 11 s for it, layer by layer about 1 s, or about 3 s in three rounds as patch 20 does. The price is a buffer for the tokens between two layers; ours lies on the card (32 KB per token), so 8,192 tokens at once.
The computing itself does not get faster, so measure first with `--set STRATA_PF_PROF=1` whether loading really is the brake.

**Checked without a card,** on a stand-in for the driver with a tiny model: with 19, 20, 21 and 24 every chat gets the same bits as without them (four chats at once, half of the experts not on the card, a slow SSD imitated, also with MTP drafts for 20).
With 23 the last digits differ, as intended. Memory at 256K on 6 GB: reading layer by layer borrows more room from the experts while a prompt is read (995 instead of 1,384 of them stay on the card). **It says nothing about speed.**
The engine's server, asked by five users at once, answered the same with and without the switches; the short message came before the long prompt instead of after it.

**Next:** measure on a card, first `--parallel 1, 2, 4` without the switches, then with them. `rusting tune` does both in one night.

**Not taken:** [PDScope](https://arxiv.org/abs/2610.39216) ★ needs a predictor trained per model and was compared at 24 GB; [TideKV](https://arxiv.org/abs/2610.24499) ★ reads layer by layer too but throws parts of the window away; [Suffix Replay](https://arxiv.org/abs/2609.33477) is simpler than
FrontierReplay but lost 13-17 % on a long-text test (measured by FrontierReplay's authors); [VAMP](https://arxiv.org/abs/2609.13537) ★ moves the border between experts and window on the card, and at 256K our window is in RAM.

Uses RustingStrata by Vasyl Trefilov.
