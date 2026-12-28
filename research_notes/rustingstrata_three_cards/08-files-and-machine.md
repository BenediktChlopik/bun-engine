# The model file and the machine (agent 8 of 10)

State: 28 December 2026. "local" = read in the local copy of the repository. "clone" = read in a fresh clone of the public repository (nothing was run).
Sizes are without the n-gram table unless stated. KLD = distance from the original's word probabilities, lower is better.

## Short answer
- **6 GB cards with 16 GB of RAM:** the file is the biggest lever left. UD-IQ2_S (14.0 GB) or GSQ-RCO IQ3_XXS (14.0 GB) instead of UD-IQ3_XXS (17.2 GB) puts about 17-25 % more experts on the card and needs about 2-3 GB less RAM. Under one neutral test the two are equally close to the original. The files change answers.
- **RTX 3060:** do not go smaller. JetBrains tested 67 files on real coding sessions and chose **UD-Q3_K_XL**; with 45 % of the experts on the card 93 % of the look-ups already hit. A file that fits 12 GB whole exists, but each one loses clearly.
- **No smaller Qwen4 exists** (Qwen's own list, today).
- **Machine:** no measurement of RAM clock, Resizable BAR or driver branch was found for this kind of setup. What is measured and cheap: PCIe x16 not x4, `iommu=pt`, no desktop on the card, no pinning and no huge pages while the model is larger than RAM.

## Findings

### 1. Files of Qwen4-35B-A3B

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| ISTA-DASLab now offers eight files, not four. New are the "K builds" with scalar types only: Q3_K_XXS 12.96 GB, Q3_K 15.11, Q3_K_XL 17.27, Q4_K_S 19.42 (sizes on the GPU). The makers now name Q3_K first | [model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | read 28 Dec | primary | high |
| Makers' own tasks at effort xhigh, share of the original: IQ2_S 95.3 %, Q2_K_XL 96.0, IQ3_XXS 100.2, IQ3_S 98.4 (five tests); Q3_K_XXS 96.9, Q3_K 99.8, Q3_K_XL 99.6, Q4_K_S 100.6 (four tests). They call the differences between the better ones noise. All with the 41 GB BF16 table | same card | read 28 Dec | primary, by the maker | medium: maker's test, two of five tests with one seed |
| 61 files under one method (87 multilingual windows of 4,096 tokens, H100): GSQ IQ2_S KLD **0.284**, GSQ Q3_K_XXS 0.276, GSQ Q2_K_XL 0.215, GSQ IQ3_XXS **0.166** (14.0 GB), UD-IQ2_S **0.162** (13.2 GB), GSQ Q3_K 0.173 (15.1), GSQ IQ3_S 0.130 (15.1), UD-Q2_K_XL **0.116** (15.4), GSQ Q3_K_XL 0.094 (17.3), UD-Q3_K_XL **0.068** (18.6), GSQ Q4_K_S 0.057 (19.4), UD-Q4_K_M 0.044 (22.7). UD-IQ3_XXS and UD-IQ4_XS are not in it | [results.json](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/blob/main/benchmarks/neutral-gsq-rco-20261216/results.json), [card](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) | 16 Dec | primary, by a competing maker | high for the numbers; KLD is not task quality, text is multilingual |
| Unsloth's own test (mean of four tasks, original 95.3 %; same top word; KLD): UD-IQ1_M 10.8 GB 93.4 / 82.0 / 0.246; UD-IQ2_XXS 11.9 GB 93.6 / 84.0 / 0.194; UD-IQ2_S 14.0 GB **94.7** / 86.8 / 0.131; UD-Q2_K_XL 16.2 GB **94.8** / 89.0 / 0.093; UD-IQ3_XXS 17.2 GB **94.8** / 90.0 / 0.076; UD-Q3_K_XL 19.4 GB 94.0 / 91.4 / 0.057; UD-IQ4_XS 20.5 GB 95.2 / 91.8 / 0.053 | [matrix, section 2](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks) (clone; copy of Unsloth's guide) | 28 Dec | secondary, numbers by the maker | medium |
| JetBrains compared 67 files on 50 real coding sessions and picked UD-Q3_K_XL (18.6 GB there) for 12 and 16 GB cards, UD-Q4_K_M from 24 GB. Files that keep the non-expert layers precise win; a uniform 4-bit file had 8.5 times the error | [JetBrains](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local) | 17 Dec | primary | high; ranking of the other files is only in a picture |
| 454 questions on an RTX 4070 12 GB: UD-IQ3_XXS 92.3 % at 137.9 tok/s, UD-IQ4_XS 92.5 % at 137.5, UD-Q4_K_XL 93.4 % at 116.9; the three cannot be told apart. Strata's 11.5 GB "Compact" 88.3 %, 1,294 instead of 581 tokens per answer, 11.6 instead of 4.2 s per answer (Strata, 128K, 64 GB DDR5; speed includes the prompt) | [Strata report](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality/README.md) (local) | 5-6 Dec | primary, by a user | high for "Compact is worse", medium for the rest (one run) |
| Ten hard coding tasks, three seeds each: UD-IQ1_M 5.0-6.7 of 10, UD-IQ2_XXS 4.3-7.3, UD-IQ2_S 6.0-7.3, UD-IQ2_M 5.7-8.0 (best at effort low). Results for 3 and 4 bits are still to come | [reasoning-quant-benchmarks](https://github.com/DeaSTL/reasoning-quant-benchmarks) (clone) | 27 Dec | primary | medium: spread up to 3 tasks |
| Low-bit files think longer: 5,532 thinking tokens with IQ1_S, 3,275 with IQ2_XXS, 1,545 with IQ4_XS on the same 8 tasks | same | 27 Dec | primary | low: one run |
| GSQ IQ3_XXS against UD-IQ4_XS in one engine and session: perplexity 5.422 to 5.349 (2K) and 5.796 to 5.711 (8K), 2.4 GiB less memory | [g0lden](https://github.com/facthhor/g0lden) (clone) | 6 Dec | primary, by a user | medium: AMD engine |
| RustingStrata 1.9.1 has every type named on the GSQ card (IQ1_S to IQ4_XS, Q2_0, Q2_K to Q6_K, Q8_0), plus NVFP4 and PTQ1_0; UD files from IQ2_XXS to Q5_K_M have been run with it. Gyro-S is tested, Gyro-M should load but was not run, both for Qwen3.8 only. A `.strata` file is no GGUF and the source has no reader for it | docs/MODELS.md, src/quant/mod.rs (local, v1.9.1) | 27 Dec | primary | high for types; a GSQ file of Qwen4 was really run only as IQ2_S (nicoloproietti) |
| **Correction to messungen.md:** GSQ files do not need their 41 GB table. `--ple FILE` takes any file that holds the table, so Unsloth's 11.5 GB shard 2 fits. Disk for GSQ IQ3_XXS: 15.5 + 11.5 = 27 GB | src/gguf.rs `open_with_ple` (local, v1.9.1) | 27 Dec | primary (code read, not run) | medium |
| The coarser table costs little: KLD of UD-Q4_K_XL 0.0334 with IQ4_NL (11.5 GB), 0.0325 with Q8_0 (21.8 GB), 0.0319 with BF16 | matrix, section 4 (clone) | 28 Dec | secondary, by Unsloth | medium |
| All UD files up to UD-Q4_K_XL share the same shard 2 (hash 419b9385...), so another UD file costs only its first shard | [6700xt-llm-benchmarks](https://github.com/DeaSTL/6700xt-llm-benchmarks) (clone); same hash in docs/qwen4-long-context-results.md (local) | 26 Dec | primary | high |
| **Correction to known.md:** an expert of UD-IQ3_XXS is 1.38 MB on average, not 1.2: all 10,240 take 13.2 GiB | [Strata report RTX 4090](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs/README.md) (local) | 4 Dec | primary, division mine | high |

**Pruned files (REAP)**

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| Half the experts removed (128 of 256), 23 sizes: without the table about 8.9 GB (UD-IQ3_XXS), 10.4 (UD-Q3_K_XL), 11.4 (UD-IQ4_XS). The card gives speeds only, **no quality figure** | [tmiland](https://huggingface.co/tmiland/Qwen4-35B-A3B-REAP-GGUF) | read 28 Dec | primary; subtraction of 11.52 GB mine | high for size, quality unknown |
| A quarter removed (192): perplexity on English and code 3.11-3.13 against 3.14 unpruned; smallest file 14.29 GiB; the maker expects losses in other languages; refusals removed | [g3ortega](https://huggingface.co/g3ortega/Qwen4-35B-A3B-abliterated-REAP192-GGUF) | read 28 Dec | primary, by the maker | low: own small test, tuned on English and code |
| The engine reads the number of experts from the file (at most 512), so pruned files should load | src/config.rs 416-417 (local) | 27 Dec | primary (code read, not run) | medium |

**A file that fits 12 GB almost whole at 256K (window in RAM)**

| File | Weights | What it loses | RustingStrata |
|---|--:|---|---|
| UD-IQ2_XXS | 11.9 GB | 93.6 instead of 94.8 % (UD-IQ3_XXS), same top word 84 instead of 90 % | runs (USAGE.md) |
| GSQ IQ2_S | 11.9 GB | 4.7 % on the makers' tasks, most on agent coding (57.5 to 62.8 on DeepSWE); KLD 0.284 | ran on a GTX 1660 SUPER |
| UD-IQ1_M | 10.8 GB | 93.4 %, same top word 82 %, 5.0-6.7 of 10 hard coding tasks | types supported, no run found |
| REAP-128, UD-IQ3_XXS | 8.9 GB | not measured | should load, no run found |
| Strata Compact | 11.5 GB | about 4-5 points, twice the thinking ([own card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata): same next word 89.3 %, KL 0.213) | no |
| Gauss8D 2.13-bit | 10.25 GB on the card | KLD 0.57; 86.5 tok/s on an RTX 3060 with 16 GB of RAM ([report](https://llamaperf.com/report/93da2d0b-0f54-4929-889d-2d3a35fb0ea8), 13 Dec, by a user) | no, own runtime |
| AitherZeal ternary | experts about 7 GB (mine) | HumanEval+ 54.9 instead of 88.4 %, MMLU-Pro 60.7 instead of 91.1 % (bun-engine/reports/quality-benchmarks.md, 11-12 Dec) | types supported, no run found |

**Speed of a bigger against a smaller file, same PC and engine** (measured, but none with RustingStrata)

| Card | Files | Writes | Reads | Source |
|---|---|--:|--:|---|
| RTX 2070 8 GB (sm_75), Linux, qwen4-cuda v16, 8K window, no drafts | UD-IQ4_XS to UD-IQ2_XS | 47.4 to 65.0 (+37 %); new prompts 30.9 to 50.8 (+64 %) | 120 to 243 | [qwen4-cuda](https://github.com/suzuenhasa/qwen4-cuda) (clone, 24 Dec), by the author |
| RTX 4070 12 GB, same engine, no drafts | same | 90.7 to 98.8 (+9 %); new prompts 70.6 to 95.6 (+35 %) | 430 to 497 | same |
| RTX 4070 Laptop 8 GB, **16 GB RAM**, Atomic Engine, 2K / 32K prompt | Q4_K_M-Compact / IQ3_S / IQ2_XS of AtomicChat | 31.4 / 39.7 / 62.8; at 32K 27.1 / 37.6 / 58.5 | - | [Atomic Chat](https://github.com/atomicbot-ai/atomic-chat) (clone, 26 Dec), by the maker. AD-IQ2_XS is poor: same top word 79.8 % |
| **RTX 3060 12 GB**, 5600X, 32 GB DDR4, JetBrains' Strata, 304K window, DFlash2 | UD-IQ4_XS / UD-Q3_K_XL | mix 112.0 / 116.6; coding 159.9 / 151.4 | 1,814-2,318 / 1,779-2,262 | [strata-lab](https://github.com/luisfelrib/strata-lab) (clone, 27 Dec), by a user. Same 5 of 8 coding tasks solved |
| **RTX 3060 12 GB, 16 GB DDR4**, 5500, SATA SSD, Linux, Strata 0.2.44, 64K window, DFlash2 | GSQ IQ3_XXS | 107.8 (mix), 94.8 after a 20K prompt | first word after 9.8 s at 19.9K | [strata-relic](https://github.com/KyokoTanaami/strata-relic) (clone, 28 Dec), by a user |

### 2. Other Qwen models

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| Qwen4 has two open entries: Qwen4-35B-A3B and its FP8 version. The next general models in the list are Qwen3.8-Flash-Next and Qwen3.8-27B (last updated 6 November) | [Qwen on Hugging Face](https://huggingface.co/Qwen/models?sort=created) | read 28 Dec | primary | high |
| "Qwen4-9b" files are cut-outs of the 35B made by a third party without training | [search excerpt only](https://huggingface.co/AGofficial/Qwen4-9b-Preview) | Dec | excerpt | low, page not opened |
| RustingStrata on an RTX 3060: Qwen3.8-27B UD-IQ3_XXS 20.6 tok/s; Qwen3.5-9B Q5_K_S 51; Ternary Bonsai 2 9B 46 (2.0 GB) or 77 (2.6 GB); Ternary Bonsai 2.5 27B 25.0 since 10 Dec | docs/MODELS.md, docs/BENCHMARKS.md, commit fb3a3d35 (local) | Nov-Dec | primary | high |
| Quality next to Qwen4: Qwen3.8-27B 91.9 % and Qwen4 UD-IQ3_XXS 92.3 % on the 454 questions; Qwen3.5-9B Q6_K 5 of 8 and Qwen4 UD-IQ2_XXS 8 of 8 | Strata quality report (local); reasoning-quant-benchmarks (clone) | Dec | primary | medium / low (one run of 8 tasks) |

So nothing suits 6 GB better than Qwen4 itself. For several users on 12 GB, Qwen3.6-35B-A3B UD-Q2_K_XL stays the fastest measured (164 tok/s in total, known.md).

### 3. RAM, CPU, PCIe, SSD

| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| Share of look-ups served by the card in real coding sessions: over half with 10 % of the experts there, 93 % with 45 %, 98.4 % with 70 % | [JetBrains](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local) | 17 Dec | primary | medium for RustingStrata: other cache |
| Ryzen 5 5600X (same generation as the 5800X), DDR4-3200, 6 threads: experts are read at 42.2 GB/s, 12.1 with one thread. The RAM decides, not the CPU's vector width | [Strata NVFP4.md](https://github.com/Niko1221/Strata/blob/main/docs/NVFP4.md) (local) | undated | primary | high |
| RustingStrata's AVX2 kernels, billion weights per second and thread: IQ1_M 9.4, IQ3_S 13.9, IQ3_XXS 16.1, IQ2_XS 17.1, IQ2_S 17.3, IQ1_S 20.4, IQ2_XXS 21.3; **Q2_K, Q3_K, Q4_K 28-40**. K types need about half the CPU time | commits 21836311, a36e4216, 25c1ab9c, bc92bfd8 (local) | 31 Oct | primary | medium: CPU not named in the messages, kernels may have changed since |
| RAM run at a third of its clock (DDR5-6000 at 2000) cut writing from about 28 to 9.7 tok/s: gpt-oss-120b, RTX 4070 12 GB, llama.cpp, nearly all experts in RAM | [gpuwerk](https://gpuwerk.com/blog/moe-cpu-offload-llama-cpp/), confirmed by the [author's guide](https://carteakey.dev/blog/local-inference/local-llm-optimization/) | 7 Nov / 26 Dec | secondary / primary | high, but no expert cache |
| One thread per core is right: 6 beat 12 on a 6-core Ryzen; 14.5 tok/s with 16 threads and 11.8 with 32 on a 7945HX (CPU only) | src/main.rs 1170-1173 (local) | 27 Dec | primary | high |
| Reading: the bus itself ran at 23-27 GB/s; the time went into copying unpinned memory first. Pinned memory cut the time to the first word by 26-29 % with 512-token steps and 14-15 % with 2,048 (llama.cpp, RTX 5070 Laptop, 96 GB RAM). 512-token steps copied 24 GB per 4K prompt, 2,048-token steps 8 GB | [pepitedata](https://pepitedata.com/llama-cpp-moe-tuning-8gb-gpu-part-1/) | 8-13 Dec | primary | high for that setup |
| But pinning needs the whole file in RAM. On the RTX 3060 PC with 30 GB, pinned experts took room from the page cache: reading fell from 538 to 123-137 tok/s (GigaChat 4) and from 163-320 to 106-237 (Qwen3.8), so upstream took it out again | commit ee7bcf23 (local) | 1 Dec | primary | high |
| After loading, the engine drops the hottest experts that sit on the card from the page cache; first prompt after a restart 94 to 334 tok/s (RTX 3060, 30 GB RAM, 58 GB file). Keep it on: do not set `STRATA_NO_PAGEOUT` | commit 0194b847 (local) | 1 Dec | primary | high |
| Same 24.2 GB file on a CPU with a RAM limit of 8 / 12 / 16 GB: 8.3 / 10.9 / 12.0 tok/s. At 12 GB 8,198 of 10,240 experts stayed in memory, at 16 GB all (AD-IQ2_XS, 12.7 GB without table, llama.cpp) | [AtomicChat card](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) | Dec | primary, by the maker | medium: no graphics card |
| 32 to 64 GB: peak 153 to 173 tok/s, no more disk reads (RTX 5060 Ti 16 GB, NVFP4 file, Strata) | [KGuile](https://github.com/KGuile/strata-qwen4-nvfp4-5060ti) (clone) | 21-23 Dec | primary | low: the drafting settings changed in between too |
| 16 GB of RAM and 8 GB of video memory carried GSQ IQ3_XXS at a 512K window: 104-114 tok/s, 508 GB read from the SSD in 113 minutes, about 4 GB in zram | [halcyon](https://github.com/Skyrayss/halcyon) (clone) | 26 Dec | primary, by the author | medium: own engine, RTX 5060 Laptop |
| n-gram table wholly on a **SATA** SSD: 96 % of the speed with part of it in RAM, 5.4 GiB of RAM free (RTX 3060) | strata-relic (clone) | Dec | primary, by the author | medium: Strata fork, Windows |

**Own calculations, not measured** (UD-IQ3_XXS, experts 14.2 GB; room for experts from USAGE.md, 2,453 experts of UD-IQ2_XXS on a GTX 1660 SUPER = about 2.2 GB; about 9 GB assumed on an RTX 3060 without desktop; dense part of UD-IQ2_S and UD-Q3_K_XL assumed as 1.95 and 2.3 GB)

| | UD-IQ3_XXS | GSQ IQ3_XXS | UD-IQ2_S | UD-Q3_K_XL |
|---|--:|--:|--:|--:|
| 6 GB card: experts on the card | 15 % | 18 % | 19 % | 13 % |
| RAM for the other experts + window q4 / q8 | 13.4 / 14.8 GB | 11.3 / 12.8 | 10.5 / 12.0 | 15.5 / 17.0 |
| 12 GB card: experts on the card | 63 % | 74 % | 80 % | 55 % |
| RAM for the other experts + window q4 / q8 | 6.6 / 8.0 GB | 4.5 / 6.0 | 3.7 / 5.1 | 8.7 / 10.1 |

- With 16 GB of RAM, UD-IQ3_XXS on a 6 GB card fits only with `--kv q4`; with q8 the SSD has to help.
- RAM clock, 6 GB card: about 170-200 MB per token come from RAM, 4-5 ms of the 33 ms at 30 tok/s. DDR4-3600 instead of 3200 would then bring 1-2 %, DDR4-2666 cost 2-3 %, one stick instead of two cost 10-15 %. On 12 GB hardly anything. It assumes JetBrains' hit rates and RAM as the only limit.
- PCIe, 6 GB card, ceiling for reading: at chunk 512 about 1,090 tok/s with 3.0 x16, 540 with x8, 270 with x4; at chunk 2,048 about 3,260 / 1,630 / 810. Assumed: 12, 6 and 3 GB/s, and 47 or 62 % of the missing experts per step, as pepitedata counted. So x16 is not the limit at 340 tok/s, x4 is. 4.0 instead of 3.0 matters little on the RTX 3060.
- **16 to 32 GB** brings a lot only if the file does not fit: UD-IQ3_XXS with q8 on 6 GB, or larger files. With a 14 GB file and q4 it should bring little.

### 4. System settings on Linux

| Setting | Measured effect | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| IOMMU | translating: 7.7-9.2 GB/s to the card; with `iommu=pt` 12.3, about 30 % faster reading (two CMP 50HX, two Xeon E5-2670 v2). Check: `cat /sys/kernel/iommu_groups/*/type` shows `DMA-FQ` | Strata DETAILS.md, #3201 (local) | undated | primary, by a user | medium: other platform |
| Huge pages for the model | writing 115 down to 69-78 tok/s when the model is larger than RAM | USAGE.md (local) | - | primary | high (known) |
| Forced huge pages on a 40 GB pinned block | froze a 64 GB PC | [carteakey guide](https://carteakey.dev/blog/local-inference/local-llm-optimization/) | 26 Dec | primary, one PC | medium |
| CPU governor | `powersave` costs about 5 of 70 tok/s; power-profiles-daemon 20-30 % on some boots | [post on Qwen3.8](https://carteakey.dev/blog/local-inference/unsloth-dynamic-vs-gsq-quants/), guide | 5 Nov / 26 Dec | primary, one PC | low for the 5800X: the PC was an Intel i5-12600K |
| Desktop on the card | takes 0.3-1 GB of video memory, which is 220-720 experts of UD-IQ3_XXS (division mine). `systemctl isolate multi-user.target` frees it | guide; JetBrains names 0.5-1 GiB on Windows | Dec | primary | high |
| Memory clock of the card | +1,500 MHz (9 %): writing +8-10 %, reading about +2 % (two RTX 5060 Ti, Strata, Qwen3.8) | [Strata report](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-10-02-community-2x5060ti/README.md) (local) | 2 Oct | primary, by a user | medium: drafts were accepted more often too |
| Core clock and power cap | 150 W and 2,400 MHz kept 99 % of the speed (RTX 4070) | guide | 26 Dec | primary, one PC | medium |
| n-gram table through the page cache | pushed the experts out of RAM on a 64 GB PC (Qwen3.8); reading rows directly was as fast. Supports `--ple-rows disk` | guide | 26 Dec | primary, one PC | medium |
| n-gram table as Q8_0 instead of 4-bit | sampled drafts accepted 78 instead of 56 %, writing 56.8 to 74.8 tok/s. **Qwen3.8, not Qwen4** | guide | 26 Dec | primary, one PC | low for Qwen4 |

## What to do on which card

| Card | Do this | Expected effect | Changes answers |
|---|---|---|---|
| GTX 1660, RTX 2060 | Try **UD-IQ2_S** (only shard 1 to load, 14.0 GB; keep the present shard 2), then **GSQ-RCO IQ3_XXS** with `--ple <UD shard 2>` | +25 % / +17 % more experts on the card, 2-3 GB less RAM (mine). A file 37 % smaller gave +37 to +64 % writing and twice the reading on an RTX 2070; this one is 19 % smaller, so expect less | yes. Unsloth: 94.7 instead of 94.8 %, same top word 86.8 instead of 90.0 % |
| same | If UD-IQ3_XXS stays: `--kv q4` with 16 GB of RAM | keeps the experts in RAM instead of on the SSD (mine). Price: KL 0.011 with q4 against 0.007 with q8, both small (Strata QWEN4_35B.md, local) | slightly |
| same | GSQ IQ2_S only if speed matters more | 50-53 tok/s at 128K on a 1660 SUPER with 16 GB (known) | yes, clearly |
| same | K builds of GSQ (Q3_K): second choice. Their CPU part is lighter, but the part that must stay on the card is about 0.5 GB larger (2.47 against 1.92 GB, mine), a quarter of the room for experts | unknown, test only | yes |
| RTX 3060 | **UD-Q3_K_XL** or UD-IQ4_XS for quality; with 16 GB of RAM check the disk reads, else stay with UD-IQ3_XXS. Strata needed 19.4 GiB of RAM in all for UD-Q3_K_XL and its user asks for 24-32 GB; RustingStrata keeps no full copy, so 9-10 GB could do (mine, untested) | about the same speed as smaller files in Strata; more exact (KLD 0.057 instead of 0.076) | yes, for the better |
| same | Do not take a file only because it fits whole. For several users test UD-IQ2_S or UD-IQ2_XXS with `--parallel 4` | not measured | yes |
| all | No desktop on the card (a 5800X has no graphics unit of its own), slot x16, RAM at its rated clock in two sticks | up to 1 GB more room for experts | no |
| all | Check the IOMMU; if `DMA-FQ`, try `iommu=pt` | up to 30 % faster reading elsewhere, unknown here | no |
| all | With 16 GB: no `--arena`, no `STRATA_MLOCK_EXPERTS`, no `STRATA_HUGEPAGE`, no `STRATA_NO_PAGEOUT`. Set `STRATA_PRELOAD=0` for files up to about 12 GB: the engine otherwise counts them as fitting and reads them into RAM whole (rule: file + 4 GiB <= RAM, src/weights.rs 582) | avoids losses | no |
| all, one test | Table as Q8_0 (21.8 GB of disk) with `--ple-rows disk` and `--mtp 1`; compare how many drafts are accepted | +32 % on Qwen3.8, unknown on Qwen4 | slightly, closer to the original |

## Contradictions
- **GSQ-RCO quality.** The makers see IQ3_XXS level with the original on five tasks. AtomicChat's neutral test puts it level with the smaller UD-IQ2_S and puts IQ2_S far behind. g0lden finds 1-2 % more perplexity than UD-IQ4_XS; carteakey finds the same next-word rate as UD-Q4_K_XL (68.05 against 67.96 %). Reason not proven: tasks against word probabilities, English against multilingual text. This weakens our earlier view that GSQ IQ3_XXS is the best alternative.
- **Which 15 GB file.** ISTA recommends its Q3_K; in the neutral test UD-Q2_K_XL of the same size is closer (0.116 against 0.173).
- **UD-Q3_K_XL.** JetBrains' pick and closer by word probabilities, but Unsloth's mean of four tasks gives it 94.0 %, less than UD-IQ3_XXS with 94.8 %. Probably noise (300 questions).
- **Is RAM the limit?** In llama.cpp with most layers in RAM, yes (measured with RAM at a third of its clock). With an expert cache the RAM share should be small (my calculation).
- **Huge pages.** The guide recommends the system setting `always` without a number; RustingStrata measured a loss with its own switch.
- **8 GB card holds everything?** One repository says a 2-bit file ran wholly on an RTX 3070 Ti 8 GB. The file is about 11.9 GB without its table, so that cannot be literally true ([repository](https://github.com/shento256/qwen4-35b-8gb-strata-p07), clone; 150 tok/s with drafts, 16 GB DDR4-2133).

## Not found
- Any RustingStrata speed with UD-IQ2_S, UD-Q3_K_XL, GSQ IQ3_XXS, the K builds or a pruned file on the three cards.
- Quality of the file with half the experts. Gyro files of Qwen4 (seen only for Qwen3.8).
- A test of RAM clock or one against two sticks with an expert cache; a clean test of 16 against 32 GB.
- Resizable BAR on an RTX 3060 (one search, nothing measured), driver branches, zram or swappiness against none, governor on a Ryzen 5000, memory overclock of these three cards.
- PCIe 3.0 against 4.0 or x16 against x8 with nothing else changed. Known for x4 only, not isolated (PolyStrata, RTX 2060).
- Which types UD-IQ2_S, UD-Q2_K_XL and UD-Q3_K_XL use inside: not read. `rustingstrata check` or `examples/gguf_dump.rs` shows it.
- Reddit was not opened.

Effort: 7 searches, 13 pages opened with Firecrawl, 25 credits reported (the developer search reported none); 12 public repositories cloned and read.
