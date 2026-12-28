# RTX 3060 12 GB: what was really measured with Qwen4-35B-A3B

Agent 1 of 10. Read on 28 December 2026. Speeds are "reading / writing" in tok/s unless said otherwise.
How a source was read: (page) = opened web page; (list) = issue or PR text through Firecrawl's GitHub listing, comments not read; (git) = file or commit in a cloned public repository; (local) = the local copy.

## Short answer

RustingStrata on a 3060 with a 256K window reads about 890-910 and writes 64-77 tok/s on a 250K-token prompt (GSQ-RCO IQ3_XXS, q8, MTP 1, patched build); with the user's own file UD-IQ3_XXS the only published run has a 128K window and 29 GB of RAM and writes 64-72.
Strata does 1,776 / 91 on the same card with a full 256K window, so there is room for about twice the reading and 1.2 to 1.4 times the writing speed, but that run used about 40 GB of RAM.
The largest single gains measured on this card are registered expert pages (+43 to +44 % reading, impossible with 16 GB of RAM), gather attention from 64K on (+22 % reading at 128K) and q8 instead of f16 at 256K (+39 % writing); DFlash2 drafts made RustingStrata slower on every prompt.
With 16 GB of RAM nothing was measured for RustingStrata; Betelgeuse, a llama.cpp fork built on exactly such a PC, writes 72 tok/s at 4K and only 31 at 128K without drafts.

## Findings

### A. RustingStrata, one RTX 3060 12 GB

All of these come from versions up to 1.8.5. None from 1.9.0 or 1.9.1.

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| A1. Window 262,144, q8 in VRAM, MTP 1, 6 threads, GSQ-RCO IQ3_XXS. 250K-token prompt: 888.6 / 76.9. 128K prompt: 1,002.9 / 86.1. Three repeats, 512 tokens written. Build: main of mid December plus the gather patch (#377). RAM not named there; the author's PR 194 lists an i5-12400F with 64 GB. | https://github.com/RustingStudio/RustingStrata/pull/400 comment (page) | 14 Dec 2026 | primary | medium: one PC, patched build, chunk not named |
| A2. Same PC and file two days earlier: 128K 1,047.7 / 71.2, 250K 913.4 / 63.7. | same page, description | 12 Dec 2026 | primary | medium: writing is 17 % below A1, no reason given |
| A3. The user's file UD-IQ3_XXS (upload of 7 Dec), version 1.6.1, window 131,072, q8, MTP 1, 8 threads, 28.8 GB RAM, Windows 11: writes 67.4 / 72.4 / 63.9 / 68.2 with about 6K / 35K / 69K / 120K tokens in the window. Reading only as "2 to 2.5 times llama.cpp". | https://www.youtube.com/watch?v=3n3b53zAclI and https://www.youtube.com/watch?v=eiAsiuUbrZI (pages) | 8 Dec 2026 | primary | medium: maker's own runs, chunk (calibrated) not named |
| A4. UD-Q4_K_XL, window 262,144, q8, chunk 1024, margin 128, MTP 1, 32 GB RAM, Ryzen 5 5600, SATA SSD, patched main of 4 Dec (about 1.5.0): writes 72-73 warm (82-83 % of experts found on the card); reads 390-440 on a 4K and 374 on a 132K prompt. The code hidden in a 132,782-token prompt was found. | https://github.com/nzxl101/RustingStrata commits 2eec5b71 and c3b87b1b, README (git) | 4 and 5 Dec 2026 | primary | medium: old version, small chunk, slow drive |
| A5. UD-Q5_K_M, window 262,144, q8, chunk 4096, MTP 1, 60 GB DDR3, Xeon E5-2697 v2, PCIe 3.0. Default reading 414 / 656 / 641 on 2K / 32K / 128K prompts; writing 48.5 after 2K. | https://github.com/RustingStudio/RustingStrata/issues/380 (list) | 11 Dec 2026 | primary | high for the comparison in B1, medium for the level (old CPU) |
| A6. Same PC, about 1.8.2: reads 783 / 762 / 629 / 519 on 16K / 32K / 100K / 194K prompts. | https://github.com/RustingStudio/RustingStrata/pull/341 (list) | 9 Dec 2026 | primary | medium: 32K is 16 % above A5 on the same PC |
| A7. Upstream's reference PC (Ryzen 5 7600X, 30 GB RAM), 1.5.0, UD-Q5_K_M, window 33,024, no drafts: reads 554-581 / 1,533 / 1,287, writes 69.0 / 67.5 / 64.6 at 512 / 8K / 32K. llama.cpp, best of a sweep: 463 / 1,082 / 1,196 and 43.6 / 43.9 / 42.3. | docs/BENCHMARKS.md, section Qwen4 (local) | 4 Dec 2026 | primary | high, but short window and first release |
| A8. GSQ-RCO IQ3_XXS, window 524,288, K q8 and V q4, MTP 2, 1.8.4, 32 GB DDR4-2400, Ryzen 5 5600G, Windows 11: writes 70 (code), 66 (prose), 67 (tool call). | https://github.com/RustingStudio/RustingStrata/issues/456 (page) | 15 Dec 2026 | primary | medium: short prompts, one PC |

### B. One setting changed, measured on a 3060

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| B1. STRATA_MLOCK_EXPERTS=1 (expert pages registered with the card): reading at 32K 656 -> 937 (+43 %), at 128K 641 -> 925 (+44 %), at 2K 414 -> 731. Writing level. Same bytes in the greedy test. | issues/380 (list), setup as A5 | 11 Dec 2026 | primary | high: two interleaved rounds |
| B2. Since 1.9.0 the registration runs after the load: ready in 6-8 s instead of 41 s; a 32K prompt reads at about 1,030 while it runs (about 19 s) and 1,173 afterwards. | https://github.com/RustingStudio/RustingStrata/pull/464 (list) | 15 Dec 2026 | primary | high |
| B3. It only works if model file + 4 GiB fit in free RAM. For UD-IQ3_XXS (17.2 GB) that is about 21.5 GB, so never with 16 GB. | src/weights.rs fits_ram, src/gpu_model.rs (local, 1.9.1) | 27 Dec 2026 | primary | high: read in code; the sum is mine |
| B4. New in 1.9.1: up to four threads fill the upload ring, 4.9 -> 9.9 GB/s for 704 KiB pieces. It attacks the same bottleneck as B1 without pinning RAM. No Qwen4 reading speed published after it; another model's first token fell from 10.3 to 8.9 s on one 3060. | https://github.com/RustingStudio/RustingStrata/pull/650 (list); src/crew.rs (local) | 26 Dec 2026 | primary | high for the copy, unknown for Qwen4 |
| B5. STRATA_CUDA_QSA_GATHER, version 1.8.1, q8: 128K prompt 781.3 -> 933.6 (+19.5 %), with threshold 64K 950.0 (+21.6 %); 64K prompt 1,063.9 -> 1,030.5 (-3.1 %). Off by default in 1.9.1. Rounds differently, so close decisions can change. | https://github.com/RustingStudio/RustingStrata/pull/377 (list) | 11 Dec 2026 | primary | medium: older runs reused, one PC |
| B6. Skipping attention tiles nobody sees: +1.3 % at 100K, +3.7 % at 194K, level at 32K. Bit-exact, on by default since 1.8.3. | pull/341 (list), setup as A6 | 9 Dec 2026 | primary | high |
| B7. Cache type and window (setup A4; experts on the card / writing). f16: 4K 4,333 / 67-70, 64K 3,625 / 71, 128K 2,870 / 72, 256K 1,381 / 52. q8: 256K 2,635-2,693 / 72-73, 512K 1,025 / 48-51. q4: 1M 514 / 42. | nzxl101 README (git) | 4 Dec 2026 | primary | medium: one PC, no repeats stated |
| B8. STRATA_KV_GROW_MOE=1 (window grows with the chat) costs writing speed in long chats: 128K 86.1 -> 73.2 and 71.2 -> 61.0 (-14 to -15 %), 250K 76.9 -> 57.7 and 63.7 -> 60.8 (-25 and -5 %). Reading 0 to -3 %. | pull/400 (page) | 12 and 14 Dec 2026 | primary | medium: the maintainer suspects repeated reloads of the expert cache; PR 400 is still open |
| B9. MTP drafts, file of 4 Dec: 57.2 / 61.1 / 37.1 with 0 / 1 / 2 drafts (400-word prompt). File of 7 Dec (A3): 4 drafts give 62-74, the same as 1 draft. | docs/BENCHMARKS.md (local); video 3n3b53zAclI (page) | 4 and 8 Dec 2026 | primary | medium: different files and versions |
| B10. Keeping the MTP head on image prompts (PR 454, still open, STRATA_IMAGE_MTP=1): mean writing 72 -> 94, 24 requests in 190 instead of 229 s. GSQ-RCO IQ3_XXS, window 131,072, q8. | https://github.com/RustingStudio/RustingStrata/pull/454 (list) | 14 Dec 2026 | primary | medium: one batch of jobs |
| B11. DFlash2 (Q8_0 draft) was slower than MTP 2 on every prompt: code 36-53 against 70, prose 24-33 against 66, tool call 17-27 against 67. It takes about 1.8 GB of VRAM (experts on the card 5,865 -> 4,362); 13-54 % of the drafts were accepted. Version 1.8.4; 1.8.5 since shortens failing drafts. | issues/456 (page); commit fd8db310 (local) | 15 Dec 2026 | primary | high for 1.8.4, unknown for 1.9.1 |
| B12. n-gram rows read in parallel, kept in a small cache and fetched ahead: about 20 % more writing speed on a SATA SSD. In 1.9.1 with --ple-rows disk a single token still reads its 16 rows one after another. On NVMe upstream lost only 2-3 % with the table on the drive (GTX 1660 SUPER), so little is left to win there. | nzxl101 README (git); src/model.rs ple_read, docs/USAGE.md (local) | 4 Dec 2026 | primary | low for the 20 %: author's estimate |

No test that changes only --arena, --prefill-cpu, --vram-margin, --threads, --kv-host or the expert profile on a 3060 was found.

### C. How many experts fit

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| C1. At 256K and q8: 1,899 of 10,496 (UD-Q5_K_M, chunk 4096) and 2,635-2,693 (UD-Q4_K_XL, chunk 1024, margin 128, 5.25-5.37 GB). At 128K and q8: 5,512 (GSQ-RCO IQ3_XXS). At 512K with K q8 and V q4: about 5,865 (GSQ-RCO IQ3_XXS). | issues/380, pull/441, pull/454 (list); nzxl101 (git); issues/456 (page) | 4-15 Dec 2026 | primary | high; for the 512K case the posted 4,013 MB of weights and state is too small to hold that cache, so it was probably in RAM (my reading) |
| C2. For UD-IQ3_XXS at 256K and q8 nobody published a count. From C1 and 1.2 MB per expert I get about 3,400 (chunk 4096, default margin) to 4,500 (chunk 1024, margin 128), so 32-43 % of all. The cache in RAM (--kv-host all) would add about 2,300. | my arithmetic | - | calculation | low until the engine's start line confirms it |

### D. Other engines on the same card

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| D1. Strata 0.1.77, UD-IQ4_XS, Ryzen 7 3700X, PCIe 3.0, 48 GB RAM, Windows 11. Window full to 98 %: 129,019 tokens 2,044.6 / 96.7, first token after 63 s; 256,961 tokens 1,775.9 / 91.4, first token after 145 s. Medians of 3, three hidden facts found in every run. | https://blog.757688.xyz/en/rtx-3060-12gb-qwen4-35b-pcie3-100-tps-256k-launcher-guide/ (page) | 9 Dec 2026 | primary | medium to high: exact presets published, one PC |
| D2. Presets of D1: --prefill 8192, int8 cache in RAM with only 16,384 positions on the card (--kv-resident 16384), reserve 128 MiB, MTP with --spec 3 --spec-min-p 0.5 plus suffix and lookup drafts. 4,110 experts (6.5 GB) on the card. RAM in use 37.8 GB (128K) to 39.5 GB (256K). Tuned together, no per-setting numbers. | https://github.com/yang2020chen/GeekLab-AI-Resources ep42-rtx3060-qwen4-35b/scripts/profiles/256k.json (git) | 9 to 16 Dec 2026 | primary | high |
| D3. Strata 0.1.77 with DFlash2, UD-IQ4_XS, window 262,144, --kv-resident 32768, --prefill 2048, service limited to 44 GB RAM: a typical run averages 131.9 writing and 1,860 reading. | https://taoofmac.com/space/notes/2026/12/06/1631 (page) | 6 Dec 2026, updated later | primary | medium: one screenshot, prompt length not given |
| D4. Strata 0.1.77, GSQ-RCO IQ3_XXS, window 524,288, --kv-resident 4096, Xeon E5-2680 v4, 256 GB RAM, PCIe 3.0: 4K 1,861, 16K 1,961 reading; 104.3 chat, 115.4 agent writing. | https://github.com/Niko1221/Strata/issues/8964 (page) | 9 Dec 2026 | primary | high: standard script, 3 runs |
| D5. Strata 0.1.79, window 1,048,576, IQ4_XS of a derived model, 64 GB RAM: 159,913 tokens 1,667.9 / 81.3, 357,658 tokens 1,224.8 / 98.3. | https://github.com/Niko1221/Strata/issues/10372 (page) | 19 Dec 2026 | primary | medium: single runs, sampled |
| D6. Strata 0.2.42 on 24 office jobs, 48 GB RAM: 94-96 writing, 2,156-2,194 reading on a long log. | https://github.com/Niko1221/Strata/issues/11904 (page) | 27 Dec 2026 | primary | medium: own jobs |
| D7. Strata 0.1.75.2, its own 2-bit file Compact, window 262,144, int8, no drafts, 30 GB RAM, Ryzen 7 5700G, NixOS: reads about 1,095, writes 69.1 (63-68 beyond 100K); 98.6 % of the experts are on the card, 216,826 tokens answered. MTP did not fit at 128K and more. | https://github.com/Niko1221/Strata/issues/8853 (page) | 8 Dec 2026 | primary | high: closest to the user's system |
| D8. llm-bench.io, 24 Strata runs, GSQ-RCO IQ3_XXS, window 256,000: median 106 writing (62-116), short prompts. Three llama.cpp-labelled runs of 28 Dec at 131,072: 103-108. No RustingStrata run listed. | https://llm-bench.io/hardware/rtx-3060 (page) | 8-28 Dec 2026 | primary, self-reported | medium: flags and RAM not shown |
| D9. Strata's own tests, UD-Q4_K_XL: 61 without drafts, 71 with the Q8 and 86 with the BF16 draft file at 3 drafts, 69 with BF16 at 4. At 128K with the cache in RAM int8, fp16, fp8 and q4_0 all write 58-64. | terminal/strata_control/qwen4_fit.py, comments (local) | 4-5 Dec 2026 | primary | medium: numbers in code comments |
| D10. llama.cpp, UD-IQ3_XXS, window 128K, same PC as A3: 21-36 writing. | video eiAsiuUbrZI (page) | 8 Dec 2026 | primary | medium |

What explains the gap to Strata, as far as measured: the window sits in RAM, so 6.5 instead of 4.1-5.4 GB hold experts; experts are pinned in RAM and reach the card at full bus speed (B1 shows +43 % for the same idea in RustingStrata); prompts run in chunks of 8,192. The chunk alone explains little (E4).

### E. With 16 GB of RAM

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| E1. llama.cpp, UD-IQ4_XS, window 262,144, q4 cache, 25 layers of experts on the CPU, -ub 1024, n-gram table left on the SSD, 16 GB RAM: about 780 / 44. | https://x.com/DogukanUrker/status/2128790762590531681 (page) | 4 Dec 2026 | primary | medium: author's figures, prompt length not given |
| E2. Betelgeuse 0.10.1, i5-12400, 16 GB single-channel DDR4, Linux, no drafts (file not named, probably UD-IQ4_XS), prompts really filled: 4K 1,204 / 72.1, 8K 1,242 / 68.9, 16K 1,155 / 64.2, 32K 1,059 / 46.7, 64K 1,184 / 38.9, 128K 1,192 / 31.3. From 32K on the cache is in RAM and the PC swaps (up to 530,655 pages out at 128K, 1.4 GB free). 256K was not run. | https://github.com/Betelgeuse-AI/Betelgeuse research/qwen4/route-pipeline-ordinary-qualification.md (git) | 14 Dec 2026 | primary | high: detailed log; an open bug can spoil continued chats |
| E3. The well-known 195 tok/s is the peak for code with DFlash2 in a 4,096 window. In a 512K window with 8K filled: 128.9 (GSQ-RCO IQ3_XXS). | docs/benchmarks.md, q3.20, q3.21 (git) | 10 Dec 2026 | primary | high |
| E4. Chunk size there: 16K prompt 2,177 / 2,325 / 2,319 and 64K prompt 1,362 / 1,506 / 1,546 with chunks of 2,048 / 4,096 / 8,192. | q3.21, q3.11 (git) | Dec 2026 | primary | high |
| E5. Giving the experts' room to the prompt and streaming whole layers, already from 4,096 tokens on: 8K prompt 581 -> 1,533-1,556 cold, 16K prompt 684 -> 1,588-1,762 (512K window, GSQ-RCO IQ3_XXS). | q3.25-gsq-basin-prefill.md (git) | Dec 2026 | primary | high for that engine |
| E6. Only 8 GiB of experts pinned in RAM, the rest on the drive: about 70 % of the writing speed (50.7 against 71.8) on an agent job. | route-pipeline-ordinary-qualification.md (git) | 14 Dec 2026 | primary | medium: one job |
| E7. Strata on a 3060 with RAM capped at 16 GB, but another model (Qwen3.8-Flash-Next, 43 GB): reading experts ahead from the drive gave +25.7 % at 32 GB and -32.6 % at 16 GB; it stays off when less than about 55 % of the experts fit in RAM. | docs/DETAILS.md, docs/release-notes-0.2.1.md (local) | Oct 2026 | primary | medium: other model |

### F. A lead in the code, not tested

RustingStrata 1.9.1 feeds DFlash2 the finished output of a layer, averaged over the streams (src/gpu_model.rs, dflash_capture; comment "post-layer"). Strata's docs/QWEN4_35B.md says the Qwen4 draft was trained on the next layer's input after the stream mix, and the RedHatAI draft card also starts vLLM with the setting hc_mix (cached copy of https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2). No RustingStrata pull request changes this. Confidence low that it explains B11: that card reports 18-63 % acceptance at 7 drafts even with the right input, about the range seen in RustingStrata.

## What to do on which card

All for the RTX 3060 12 GB, 256K window, 16 GB RAM, UD-IQ3_XXS.

| Step | Expected effect and its source | Works with 16 GB? | Changes answers? |
|---|---|---|---|
| 1. Measure 1.9.1 first (prompts of 4K, 32K, 128K, 250K). | No 3060 number exists for it; B4 may already hold part of the gain of B1. | yes | no |
| 2. STRATA_CUDA_QSA_GATHER=65536. | About +20 % reading at 128K, nothing below 64K (B5). | yes | can change close decisions |
| 3. --kv-host all, with --kv q8 and q4. | Not measured on a 3060. About 2,300 more experts on the card (C2); +11 to +14 % writing on a GTX 1660 SUPER (docs/USAGE.md). Both faster engines keep the window in RAM. | costs 2.7 GB (q8) or 1.4 GB (q4) of pinned RAM: watch for swapping as in E2 | q4 rounds more than q8 |
| 4. Keep --chunk 4096; try 2048 only for more experts. | 2,048 -> 4,096 gives 7-11 %, 8,192 adds 0-3 % (E4, other engine). 4,096 costs about 530 MB more VRAM than 2,048 (docs/USAGE.md). | yes | rounding only |
| 5. Test our own two patches first on this card: prompt borrows the experts' room, and layer-by-layer reading. | The same idea gave 2.3 to 2.7 times the reading speed on a 3060 with 16 GB (E5). | yes | Betelgeuse saw the same 16 tokens between its streaming variants |
| 6. --mtp 1, then 2, with the file of 7 Dec. | 1 and 4 drafts were level (B9); 70 on code with 2 (A8). | yes | greedy text can shift because other experts sit on the card |
| 7. --vram-margin 128. | About 320 more experts than with 512. Used by A4 and D1. 1.9.1 no longer fails when a graph finds no memory (commit d2552f6d). | yes | no |
| 8. Leave off: STRATA_KV_GROW_MOE for long chats (B8), DFlash2 (B11, retest on 1.9.1 with a Q4 draft and --mtp 3), STRATA_MLOCK_EXPERTS (B3). | see there | - | - |
| 9. Gate read-ahead from the SSD (our CPU prefetch and Expert Tiering patches) by free RAM. | Helped at 32 GB, hurt at 16 GB (E7). | that is the point | no |

With 16 GB, 7 to 8.5 GB of UD-IQ3_XXS experts stay outside the card (my arithmetic), so they fit in RAM if nothing else is large. UD-IQ4_XS would leave about 12-14 GB outside, too much for 16 GB.
Not worth copying: Strata gained 511 experts by packing small matrices into one block. RustingStrata allocates from CUDA's memory pool, so this loss probably does not exist there (src/cuda/mod.rs, not measured).

## Contradictions

- MTP on a 3060: +7 % with 1 draft and -35 % with 2 (upstream, first file); level at 1 and 4 (video, second file); +41 % at 3 drafts (Strata, BF16 draft file); slower, 66 -> 59, with Strata's first 1.95 GB draft file; no draft ever proposed (Strata issue 8853). The file version and the size of the draft matter more than the count.
- MTP beyond 128K "does not fit" (issue 8853, 8 Dec, whole window on the card) against D1, which runs it at 256K with the window in RAM.
- RustingStrata reading at about 128K: 374 (A4), 641 (A5), 925 (B1), 1,003-1,048 (A1, A2). File size, chunk, registration and gather all differ; do not average them.
- The same PC gives 656 (A5) and 762 (A6) at 32K, two days apart. Treat single 3060 numbers as +-15 to 20 %.
- The maker of A3 says about 7 GB of RAM stayed free, and also that free RAM fell to 0.5 GB during the jobs.
- Quality: issue 253 (open, 6 Dec, 1.6.1, 3060) reports wrong answers to one scheduling puzzle where llama.cpp was right. One prompt, temperature 1.0: weak evidence. Its comments were not read.
- known.md says only upstream's docs and one fork had 3060 numbers. That is outdated. The fork's file is UD-Q4_K_XL, with chunk 1024 and margin 128.

## Not found

- Any RustingStrata run on a 3060 with 16 GB of RAM, with version 1.9.0 or 1.9.1, or with UD-IQ3_XXS at 256K.
- A reading speed in tok/s for UD-IQ3_XXS with RustingStrata on a 3060.
- A clean chunk-size comparison with RustingStrata on the 12 GB card (only the 6 GB laptop card, issue 222).
- --kv-host all on a 3060, and a test that changes only --arena, --prefill-cpu, --threads, --vram-margin or the expert profile.
- Any 3060 thread in RustingStrata's discussions (the search page returned an empty list, partly with a loading error).
- The flags behind the llama.cpp-labelled 103-108 tok/s on llm-bench.io. Reddit was not opened. The zip with the scripts of A3 was not downloaded.
- Comments of issues and PRs marked (list), and older items before about number 166.
