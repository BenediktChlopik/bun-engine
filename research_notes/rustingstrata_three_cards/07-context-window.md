# The context window: longer than 256K, or 256K at a lower price

Written 28 December 2026 by agent 7. RS = RustingStrata 1.9.1 (local copy, commit 5090dc56). "On the card / in RAM" means where the window (K/V) lies.
A mark ‡ means: I read the page in the copy that another agent of this run fetched today with Firecrawl; I did not fetch it again.

## Short answer

**256K stays the sensible limit on all three cards** (512K on the RTX 3060, for look-ups only): Qwen4-35B-A3B is made for 1,048,576 tokens, but beyond 256K only the finding of single facts is shown, and its bigger sibling drops there from 93 to 41 points when eight similar facts must be told apart.
The cheapest good 256K lies in RAM with 8-bit keys and 4-bit values (`--k q8 --v q4`, 2,080 instead of 2,720 MiB) or with 4 bits for both (1,440 MiB); 4 bits are acceptable, because vLLM's recipe says the model was trained for a 4-bit window, and on a 6 GB card q4 answered 19 of 19 questions, the same as q8.
A long chat then writes about 10 to 15 % slower than a short one. Reading it again after an edit or a side request costs far more (3.5 to 8 minutes on a GTX 1660 SUPER), and there 1.9.1 has a gap that a small change closes (to-do no. 1).

## Findings

### 1. What the model can do with a long window

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| Native window 1,048,576 tokens. The published config has as many positions and no RoPE stretching (`rope_type: default`). The text of the card gives no long-context scores (its score table is a picture, not read) | https://huggingface.co/Qwen/Qwen4-35B-A3B and https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json | opened 28 Dec 2026 | primary | high: two files of the maker agree |
| How it works: 30 of 40 layers keep a state of fixed size (63 MiB together, own sum). Only 10 layers have a window. There a small search (4 query heads, one 128-wide key per 4 tokens) picks 512 blocks, so 2,048 tokens plus at most 3 at the end. **Reading K/V costs the same at any depth; only the search grows with the window** | same card; https://arxiv.org/abs/2608.30320 | Aug and Dec 2026 | primary | high |
| Sibling Qwen3.8-Flash-Next with the same attention, trained on pieces of 256K, the maker's own test. RULER: up to 128K 99.9, 128-256K 99.6, 256-512K 99.0, 512K-1M 93.0. MRCR with 8 similar needles: 128K 96.0, 256K 93.0, **512K 40.5, 1M 26.4** points | https://arxiv.org/abs/2608.30320 (table 3) | 31 Aug 2026 | primary | high for the sibling, medium for Qwen4-35B (native 1M, may be better; no such test found) |
| Qwen4-35B-A3B FP8, vLLM, H100: the needle test at 32K, 128K and 256K gives 1.00 with a 4-bit, an 8-bit and a 16-bit window (27 or more prompts each). The authors call it too easy to rank them. Writing speed is flat up to 256K | https://arxiv.org/abs/2612.17856 (section 5.6) | 11 Dec 2026 | primary | high that nothing breaks, low as a measure of quality |
| Q4_K_M, three V100, Strata, 8-bit window: one needle found in a prompt of 1,035,830 tokens, a single try | Strata docs/QWEN4_35B.md, section 4 (local copy of https://github.com/Niko1221/strata) | 3 Dec 2026 | primary | medium: one run |
| RS 1.5.1, RTX 4070 Ti 12 GB, 64 GB RAM, UD-Q4_K_M, q8 on the card: three values from start, middle and end were right in 12 of 12 runs (64K, 128K, 256K, 512K). With the code task after it: 3/3, 3/3, 3/3, 2/3 | RS docs/qwen4-long-context-results.md | 5 Dec 2026 | primary | high for look-ups; one task only |
| **3-bit files hold up:** JetBrains compared 67 files on 50 coding sessions; the ranking stayed the same out to 384K, and an 8-bit window added practically no error. Their 3-bit build (it seems the default, UD-Q3_K_XL) solved 66 of 88 tasks (window 384K) against 55 with FP8 on a server, and 57 of 100 against 57 in their own test | https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/ ‡ | 17 Dec 2026 | primary, by a maker who builds a product on it | medium: raw data not read; UD-Q3_K_XL (18.6 GB) is larger than UD-IQ3_XXS |
| UD-IQ3_XXS itself: 76 of 79 local tasks, the RULER part 100 %. How long that part was is not said (server set to 128K) | Strata docs/bench-results/2026-12-05-community-rx-9070-xt-linux-hip | 5 Dec 2026 | primary | medium-low: suite not published there |

### 2. What each storage type costs

Own arithmetic from `kv_mode_words` in RS `src/cuda/mod.rs`; it reproduces the 2,720 and 1,440 MiB of the RS docs. MiB for the ten layers:

| Type | bytes per token | 256K | 512K | 1M |
|---|---:|---:|---:|---:|
| f16 | 20,480 | 5,120 | 10,240 | 20,480 |
| q8 | 10,880 | 2,720 | 5,440 | 10,880 |
| **`--k q8 --v q4`** | 8,320 | **2,080** | 4,160 | 8,320 |
| q5 | 7,040 | 1,760 | 3,520 | 7,040 |
| q4, turbo4 **and turbo2** | 5,760 | 1,440 | 2,880 | 5,760 |
| turbo3 | 4,000 | 1,000 | 2,000 | 4,000 |
| q2 | 3,840 | 960 | 1,920 | 3,840 |

On the card **in any case**, also with `--kv-host all` (search index 1,280 bytes per token, window of the draft head, copy buffer for one layer), in MiB:

| | 256K q8 | 256K q8/q4 | 256K q4 | 512K q8 | 512K q4 | 1M q4 |
|---|---:|---:|---:|---:|---:|---:|
| RS 1.9.1 with drafts | 864 | 736 | 608 | 1,728 | 1,216 | 2,432 |
| with our patch 15 (both switches) | 466 | 394 | 322 | 898 | 626 | 1,234 |
| the same with an 8-bit (FP8) index | 386 | 314 | 242 | 738 | 466 | 914 |

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| **Qwen4 was trained with a 4-bit window in mind** (quantization-aware training for the format NVFP4). Recommended: NVFP4 for K/V, FP8 for the search index. NVFP4 needs exactly the bytes of q4 but has a scale for every 16 instead of 32 values | https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B ; same flags in https://huggingface.co/blog/qwen4 | opened 28 Dec 2026 | primary for the settings, secondary for the training | medium: Qwen's own card does not mention it |
| **RS itself, 6 GB:** RTX 3060 Laptop, 32 GB RAM, RS 1.5.1, UD-IQ4_XS, 128K window on the card, 24.6K prompt. q8: 520 experts, reads 767, writes 51.0. q4: 910 experts, 846 and 57.2. turbo4: 910 experts, 634 and 53.5. So q4 is +10 % / +12 % against q8, and turbo4 reads 25 % slower than q4 at the same size | https://github.com/RustingStudio/RustingStrata/issues/222 | 5 Dec 2026 | primary | high; one PC |
| Same PC, answers: q8 19/19 and q4 19/19 (7 at 21.7K, 7 at 76.5K, 5 linked ones at 114.9K tokens) | same | 5 Dec 2026 | primary | medium: small test |
| Drift of the next-word odds against f16 (KL in nats), Qwen4-35B-A3B, PolyStrata. 64K, GSQ IQ3_S, RTX 4090 D: q8 0.0086, q8/q4 0.0132, q4 0.0171, NVFP4 0.0182; same first choice 97.3 / 96.9 / 95.6 / 96.4 %. Five needles at 64K and 128K: 5/5 with q8 and with q8/q4 | https://github.com/simplexai-labs/polystrata/pull/1219 (merged) | 25 Dec 2026 | primary | high |
| The same on RX 5500 XT 8 GB, GSQ IQ3_XXS, 76K: q8 0.0093 (as much as two equal runs differ: 0.0091), q4 0.0205. The likelihood of the real text is unchanged for both | https://github.com/simplexai-labs/polystrata/issues/718 | 14 Dec 2026 | primary | high |
| 128K, RX 6900 XT, Q6_K of a derived model, Strata: int8 0.024, q8/q4 0.042, q4 0.046. The drift grows with depth, the order stays | Strata docs/bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k | 6 Dec 2026 | primary | medium: one prompt, not the official weights |
| Search index as 16-bit instead of 32-bit floats at 128K: 99.97 % of the picked cells are the same, KL 0.027, perplexity unchanged. This is what our patch 15 does | same report | 6 Dec 2026 | primary | medium-high |
| In Qwen3.5 hybrids (0.8 to 9B) a 4-bit window costs at most 0.03 nats. A 4-bit **recurrent state** costs about 1 nat, and a plain 8-bit one lowers a maths test from 0.600 to 0.345. **So never store checkpoints or parked states in 8 bits or less** | https://arxiv.org/abs/2611.38968 | 28 Nov 2026 | primary | medium-high: short texts, smaller models |
| turbo2 saves nothing in RS: its rows are as long as q4's (`2 \| 4 \| 6 => n * 9 / 32`), with only 4 levels per value. The docs call it narrower | RS src/cuda/mod.rs; docs/USAGE.md | 1.9.1 | primary (code) | high |
| `q4` in RS is stored without rotation. Without it Strata's 4-bit window broke **Qwen3.6**-35B (KL 5.2, 2 of 8 words right; with rotation 0.012 and 8 of 8). For Qwen4 the 19/19 above speak against such a break. With Qwen3.6 use q8, or compare with turbo4 first | RS src/cuda/kernels.cu; Strata docs/bench-results/2026-11-20-q36-kv-precision | 20 Nov 2026 | primary | high for Strata; not tested in RS |

### 3. Window in RAM or on the SSD

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| GTX 1660 SUPER 6 GB, 32 GB RAM, UD-IQ2_XXS, 256K, q4. Window from the card to RAM: experts on the card 333 → 1,825, writes 37.6 → 42.7 (at 28K depth 34.3 → 38.1), reads 315 → 321. With `--chunk 2048`: 2,453 experts, 44.3 / 40.0 / 311 | RS docs/USAGE.md | 6 Dec 2026 | primary | high; only to 28K |
| **The same card at real depth**, RS 1.8.6, UD-Q4_K_XL, 256K, q8 in RAM, 256 GB RAM, 1 draft: new prompts are read at 317 tok/s up to 79K, 295 up to 105K, 271 up to 137K. Written are 43-44 tok/s between 96K and 145K (reporter: about 48 when warm) | https://github.com/RustingStudio/RustingStrata/issues/565 ‡ (rates calculated by me from the raw records) | 21 Dec 2026 | primary | high for this PC; all experts in RAM, so 16 GB will be slower |
| **RTX 3060 12 GB**, RS (main of 14 Dec, about 1.8.4, with the gather patch), GSQ IQ3_XXS, 256K, q8 **on the card**, 1 draft, three repeats: 128K reads 1,003 and writes 86.1; 250K reads 889 and writes 76.9 (each -11 %) | https://github.com/RustingStudio/RustingStrata/pull/400 ‡ | 14 Dec 2026 | primary | medium-high; RAM not given |
| On the card the window is dear through its size, not its depth: RTX 4070 Ti at 64K / 256K / 512K writes 69.8 / 57.4 / 44.8, because 3,116 / 1,773 / about 130 experts fit | RS docs/qwen4-long-context-results.md | 5 Dec 2026 | primary | high |
| Window in RAM, the GPU fetches only the picked rows (llama.cpp trial build 33774, q4). V100 16 GB: 32K 65.2, 128K 61.9, 256K 57.3, 512K 50.9 tok/s; all on the card 72.7 and 67.8, 256K does not fit. So about -10 % for the RAM and -12 % from 32K to 256K. P40, without tensor cores like the GTX 1660: 39.7 / 36.4 / 32.8 / 27.6 | https://github.com/ggml-org/llama.cpp/pull/34174 (comment of 21 Dec) | 21 Dec 2026 | primary | medium-high; other engine |
| **What brings the loss back: a few thousand tokens on the card.** 4,096 tokens (43 MiB) at 128K reach 285 of the 292 tok/s of a window wholly on the card (-2.5 %, q8/q4) | PolyStrata pull 1219, link above | 25 Dec 2026 | primary | medium-high: RTX 4090 D |
| With 32,768 tokens on the card 94-95 % of the blocks read at 248K are found there, 80-85 % in needle tests | Strata docs/bench-results/2026-10-03-community-r9700-windows | 3 Oct 2026 | primary | medium: Flash-Next, same attention |
| RTX 3060 12 GB, **Strata**, hot part on the card, rest in RAM. Flash-Next IQ3_XXS from 4K to 260K: writes 26.2 → 24.0, needles found. Qwen4 UD-IQ4_XS (48 GB RAM, PCIe 3): 129K reads 2,045 and writes 96.7, 257K 1,776 and 91.4, needles 9 of 9 | Strata docs/bench-results/2026-10-09-community-rtx-3060-0141; https://blog.757688.xyz/en/rtx-3060-12gb-qwen4-35b-pcie3-100-tps-256k-launcher-guide/ ‡ | 9 Oct and 9 Dec 2026 | primary; a blogger's own test | high; medium. **Not RS speeds** |
| Fetching one layer ahead: the search of the next sparse layer runs early in the background. Waits for the RAM -50 to -80 %, writing at long context up to +15 %, same output. Their fork finishes cold 500K prompts under a 12 GB limit (10.3 GiB used, RTX 4090) | JetBrains, link above ‡ | 17 Dec 2026 | primary, maker | medium |
| **Window in a mapped file on the SSD** (llama.cpp `--kv-offload-dir`, merged 21 Dec): the page cache holds the hot rows, the rest lies on disk; index and state stay on the card. RTX 3060 12 GB, BF16, 256K: 18.0 against 18.4 tok/s, at 17K depth 15.7 against 18.6. RTX PRO 6000 at 128K (single runs, an earlier version): 5.75 ms per token on the card, 7.5 when RAM suffices, 11.8 with 1 GiB of RAM; reads 9,848 / 5,233 / 979 | https://github.com/ggml-org/llama.cpp/pull/34174 ; https://github.com/ggml-org/llama.cpp/issues/34479 | 9 to 26 Dec 2026 | primary | high |
| Plain `--no-kv-offload` in llama.cpp is not usable for Qwen4: RTX 3060 10.8 tok/s with a 4K window, 1.5 with 256K, 0.43 with 1M, because the index is copied for every token. Lesson: the search index belongs on the card (RS keeps it there) | issue 34479, link above | 12 Dec, again 26 Dec 2026 | primary | high |
| Pull request 339 (`--kv-stream`) is **slower on an RTX 3060**: 256K, q8, UD-Q5_K_M, prompts of 32K / 100K: reads 766 → 518 / 633 → 477, writes 23.8 → 21.2 / 25.7 → 22.3. Needles at 32K, 100K, 194K found. A review of 28 Dec lists races in the copies, and wrong rows for `--kv q5` and turbo3 even with the flag off. Its author (RX 9070 XT, 512K) reports 31 → 47 | https://github.com/RustingStudio/RustingStrata/pull/339 | 10 and 28 Dec 2026 | primary | high |
| `STRATA_KV_GROW_MOE=1` (window on the card grows with the chat), RTX 3060: writes 86.1 → 73.2 at 128K and 76.9 → 57.7 at 250K | pull 400, link above ‡ | 14 Dec 2026 | primary | medium: its own version of the growth |
| Strata KVA (late layers only roughly computed) was made for Flash-Next only: reads +12 to +20 % at 14-30K, an early version lost records. KV_PREFETCH: reading time -4 to -5 % at 32-64K | Strata docs/KVA.md, KV_PREFETCH.md | copy of 25 Dec 2026 | primary | high; neither fits here |
| Copying the window during a cold 256K prompt (own arithmetic, 12 GB/s): q8 61 s with `--chunk 512`, 15 s with 2,048; q4 32 and 8 s. At 271 tok/s the whole prompt takes 16 min, so only chunk 512 is worth avoiding | RS src/gpu_model/prefill.rs (copy per chunk and layer) | 1.9.1 | own estimate | medium |

### 4. Not reading everything again

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| What 1.9.1 has: the live chat; the state after the system prompt; up to 8 checkpoints for edits; parked chats in `--cache-ram` (4,096 MB unless set); `--prompt-cache` (a file); `--slot-save-path` (save and restore by request); summing up in the chat page (off; once on, at 80 %, keeps 2 messages) | RS docs/USAGE.md, src/gpu_model.rs, src/web/index.html | 1.9.1 | primary | high |
| **Gap:** a checkpoint is only made inside one reading of more than 4,096 new tokens (`last = from`). A chat that grows in small steps gets none, and the state of the last turn is overwritten. An edit a few turns back then goes back to the system prompt or to a checkpoint of the first long prompt. Pull request 581 does not close this (none in a turn of a single chunk); our patch 21 keeps the rule | RS src/gpu_model/prefill.rs, `prefill_cached_body`; pr/581; patches/rustingstrata/21 | 1.9.1 | primary (code read, not run) | high for the code, medium for how often it bites |
| Eight checkpoints in a 256K prompt lie about 33K apart: an edit 8K before the end reads 37K again; one at a random place reads 16K too much on average, with 32 checkpoints 4K (own simulation of the rule) | same code | 1.9.1 | own estimate | medium-high |
| A checkpoint is 63 MiB. `--cache-ram 0` also switches the checkpoints off | same code | 1.9.1 | own arithmetic, code | high |
| **A chat that is too long for `--cache-ram` is not parked at all**, so a side request (title, helper agent) throws it away. The 2,048 MB that `rusting run` sets on 16 GB hold 157K tokens in q8, 199K in q8/q4 and all 256K in q4 | RS src/gpu_model.rs, `snapshot_saved`; own arithmetic | 1.9.1 | primary (code) | high |
| `--prompt-cache` copies the **whole** chat into RAM and writes it to the file on every turn (up to 4 chats). At 256K that is 2 to 3 GiB per message: not for 16 GB | RS src/gpu_model.rs, `sync_saved_to_prompt_cache` | 1.9.1 | primary (code) | high |
| Cost of a miss, GTX 1660 SUPER, RS 1.8.6: 67K tokens again 212 s, 125K 460 s; from the parked copy 21 s. 79 % of a session went into re-reading. For chats with the same system prompt this is fixed in 1.9.1 | issue 565, link above ‡; RS commits 0f945f1e, 067d3148 | 21 to 27 Dec 2026 | primary | high; the fix is not measured |
| A summed-up or rewritten chat starts from the system prompt's state: 5.4 → 1.0 s with 6.4K tokens of system prompt | RS commit 190cb4c6 | 4 Nov 2026 | primary | high; card not named |
| Strata, checkpoints kept with even gaps: a turn 6 steps back rewritten in a chat of 82.6K: 10.2 instead of 40.0 s. Without: 201K of 210K tokens read again | Strata docs/DETAILS.md, `--prompt-cache-spread` | copy of 25 Dec 2026 | primary | medium: one run each |
| Long chats go to the SSD quickly: PolyStrata, RTX 3060 12 GB, 32 GB RAM, 400K window, q8: about 3 s to move 300K tokens to or from NVMe | comment in PolyStrata issue 718, link above | 14 Dec 2026 | primary, only told | medium |
| Pull request 647 (prompt store): pieces of 16 tokens, equal ones stored once, 8 GiB on disk. Built on 1.9.1, still open, no measurement in it | RS pr/647 | 27 Dec 2026 | primary | high |

## What to do on which card

Nothing here has run on the target PC. RAM figures for 16 GB are estimates: 13.2 GiB of experts in UD-IQ3_XXS, 2.5 GiB for the system and the engine.

| # | Do | Card | Expected, and from where | Answers | Effort |
|---|---|---|---|---|---|
| 1 | **Keep the last turn's state as a checkpoint** when it lies more than 4,096 tokens behind the newest one, instead of overwriting it (1.9.1 and our patch 21). With `STRATA_SAVED_HOST=1` it is in RAM already | all | after an edit a few turns back some thousand tokens are read again, not the whole chat (212 to 460 s on a GTX 1660 SUPER, issue 565) | same | small: a few lines and a test |
| 2 | **Try `--k q8 --v q4`** instead of `--kv q8` (new for the tuner), with `--kv-host all` as now | 1660, 2060 | 640 MiB less RAM at 256K, 23.5 % fewer bytes over PCIe, longer chats can be parked; +7.7 % writing at 128K in PolyStrata | change a little (KL 0.013; q8 0.009, q4 0.017) | one line in the tuner; not measured in RS |
| 3 | `--kv q4` if the RAM is still short or helper agents run beside a long chat | 1660, 2060 | 1,280 MiB less than q8; all experts just fit beside a full window (with q8 about 1 GiB is missing, estimate). +12 % writing with the window on the card | change a little; 19/19 like q8 | flag |
| 4 | **Window in RAM on 12 GB too:** `--kv-host all --kv q8` against q8 on the card | 3060 | about 2.4 GiB for some 1,800 more experts. The price was -2 to -16 % in llama.cpp on this card, where the free memory was not used; net +11 to +14 % on the GTX 1660 SUPER | same | flag; measure behind 100K or more |
| 5 | Window cache on the card (patch 09) with 43 to 85 MB, not more | 1660, 2060; 3060 with no. 4 | 4,096 tokens were enough to come within 2.5 % of a window on the card | same | exists |
| 6 | `STRATA_CUDA_QSA_GATHER=65536` | 3060 | reads +22 % at 128K; +15 % at 194K and, on four cards, +78 % at 497K with the switch near 100K (https://github.com/RustingStudio/RustingStrata/pull/377 ‡). Used from the first token on, it is slower below 100K. GTX 16 and RTX 20: not measured | rounding | flag |
| 7 | `--cache-ram 2048` (also by hand on the 3060, where 4,096 is the default), never 0; no `--prompt-cache`. Long chats to keep: `--slot-save-path` on the NVMe | all, 16 GB RAM | no GBs written per message; saving 137K tokens is 1 to 1.8 GiB, against minutes of reading | same | flags; a small script for saving |
| 8 | Search index in FP8 (patch 15 goes to 16 bits) | all | 80 instead of 160 MiB at 256K (320 in 1.9.1) and half the bytes to scan per token; the precision that the vLLM and SGLang recipes use | rounding | small to medium: one more type in three kernels |
| 9 | New type `nvfp4` for the window | all | the bytes of q4 in the format the model was trained for. RS has the rounding (src/kolibri/forward.rs) and the decoder for weights. No gain in speed; in PolyStrata not closer to f16 than q4 | change a little | medium |
| 10 | Fetch the next sparse layer's rows one layer early, on top of patch 09 | 1660, 2060 most | up to +15 % writing at long context (JetBrains) | same | medium to large |
| 11 | Window in a mapped file as in llama.cpp, the CPU collects the picked rows | all, 16 GB RAM | only the used rows take RAM; pinned memory cannot be given back | same, if the rows are sorted | large; only if 2 and 3 are not enough |

**Largest window that makes sense**

| Card | Window | Settings | Why not more |
|---|---|---|---|
| GTX 1660 6 GB | **256K** | `--ctx 262144 --kv-host all --k q8 --v q4 --chunk 2048 --cache-ram 2048`, our switches of patches 02 and 13 to 16, cache of patch 09 | 512K in q4 takes 300 MiB more of the card (with patch 15) and 2.8 GiB of RAM, so experts come from the SSD. Reading 512K anew takes more than 30 min at 271 tok/s |
| RTX 2060 6 GB | **256K** | the same | same memory; no measurement with more than 128K found |
| RTX 3060 12 GB | **256K**; 512K for look-ups | q8, on the card against in RAM (no. 4), `STRATA_CUDA_QSA_GATHER=65536`. For 512K: window in RAM, `--k q8 --v q4` (4.1 GiB) | answers that join several distant places are doubtful above 256K (section 1). RS does not check the RAM before it pins the window |

**Leave alone:** turbo2 (no smaller than q4), turbo4 (reads 25 % slower than q4), q2, q5 and turbo3 (no quality test with Qwen4 found), pull request 339 on NVIDIA, `STRATA_KV_GROW_MOE`, KVA, 8-bit recurrent states.

## Contradictions

- **Trained length.** Qwen's card and config: 1,048,576. Strata's RX 6900 XT report: 262,144, everything above is outside the training. That is a derived model with its own file header; for the official model the maker's files count. RS reads 1,048,576 from Unsloth's file.
- **Is q4 good enough?** PolyStrata users avoid it (twice the drift of q8). RS issue 222 saw no difference in 19 questions, and vLLM's recipe uses 4 bits. They measure different things: closeness to f16 against solved tasks. For Flash-Next Strata found 12 % more perplexity in documents at 8K; for Qwen4 PolyStrata found none.
- **Needles against harder tests.** Single needles are found up to 1M almost everywhere, while the sibling gets only 41 of 100 points at 512K when eight needles look alike. A found needle says little.
- **8-bit keys with 4-bit values.** PolyStrata: +7.7 %. Strata: 99 instead of 85 tok/s (RTX 3090, 198K, docs/DETAILS.md). A remark in our `scripts/launchers/strata.py` says less than half the speed in Strata once old text lies in RAM. RS reads both types in place, so I expect no such loss, but it is not measured.
- **Growing window.** RS docs: faster (Flash-Next, 8 to 64K). Pull request 400: slower (Qwen4, 128K and 250K).
- **Pull request 339.** +51 % by its author on an AMD card at 512K; -11 to -32 % on an RTX 3060 at 256K.
- **To known.md:** 1.2 MB is the size of an expert in pure IQ3_XXS. Strata counts 13.2 GiB for the 10,240 experts of UD-IQ3_XXS, so 1.38 MB on average (docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs).

## Not found

- RULER, MRCR or LongBench scores of Qwen4-35B-A3B itself above 256K, from Qwen or others. A Reddit thread on exactly this question (r/LocalLLaMA, 1yhowvf) is refused by Firecrawl.
- A quality test of UD-IQ3_XXS above 128K.
- RS with a really full 256K window on a GTX 1660 or RTX 2060; the deepest is 145K on a GTX 1660 SUPER.
- `--kv-host all` on an RTX 3060 12 GB in RS, and `--k q8 --v q4` in RS on any card.
- Any run with a long window and only 16 GB of RAM. In Strata pinned memory pushed experts out of the page cache and halved the speed (38 → 19 tok/s, 64 GB, IQ4_XS, docs/bench-results/2026-10-01-iq4xs-64gb).
- Quality of q5, q2 and turbo3 with Qwen4, and what summing up a chat costs in answers with this model.

Work: 10 pages opened with Firecrawl (Reddit refused), 3 papers read in it, 8 searches; 14 credits reported (the paper and developer searches report none). 5 more pages read from copies of other agents (‡).
