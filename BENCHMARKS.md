# Benchmarks: every measured result

State: 27 December 2026. This file collects the measured results found in this repository, its branches, its issues and the Bantam submodule.
Estimates and simulations are left out.

**This project itself has not measured any model on a graphics card or on the target PC.** The GPU numbers below come from a user or from the
projects this one builds on. Setups differ in card, model file, RAM and prompt, so do not compare rows across sections.

| Section | Who measured | Hardware | Checked by us |
|---|---|---|---|
| [1](#1-user-reports-gredo11dev) | gredo11dev (a user of this repository) | GTX 1660; RTX 3060 | no |
| [2](#2-tritfabric-fpga-board-and-i7-5820k) | TritFabric, the project the board engine comes from | i7-5820K, with and without one FPGA 1768 | no |
| [3](#3-this-fork-cpu-only) | this fork | cloud CPU, no card | own runs |
| [4](#4-bantam-gtx-1660-super) | Bantam's author | GTX 1660 SUPER | no |
| [5](#5-other-reports) | others | various | no |

"Decode" is writing the answer, "prefill" is reading the prompt, both in tokens per second (tok/s).

## 1. User reports (gredo11dev)

### 1.1 Qwen4-35B-A3B on a GTX 1660, 27 December

Unraid, Ryzen 5 2600, 31 GiB RAM + 15 GiB swap, GTX 1660 6 GB, SATA SSD, 256K window. Sources: issues
[#23](https://github.com/BenediktChlopik/bun-engine/issues/23), [#24](https://github.com/BenediktChlopik/bun-engine/issues/24),
[#25](https://github.com/BenediktChlopik/bun-engine/issues/25) and branch
[`claude/strata-pin-0244`](https://github.com/BenediktChlopik/bun-engine/tree/claude/strata-pin-0244/bench) (not merged: results, log, `run.sh`).

| Engine and model file | MTP | Decode | Prefill, cold | First token, warm | RAM | VRAM |
|---|---|---:|---:|---:|---:|---:|
| Strata 0.2.44, `Balanced.strata` (22.64 GB) | on | 16.0-18.1 | 124.4 | 0.25 s | 25 Gi | 5.3 Gi |
| the same | off | 16.0-18.1 | 124.0 | | 25 Gi | 5.3 Gi |
| Strata 0.2.44, `Compact.strata` (11.49 GB) | on | 21.1-26.6 | 134.9 | 0.17 s | 19 Gi | 5.3 Gi |
| the same | off | 23.6-25.7 | 134.9 | | 19 Gi | 5.3 Gi |
| Strata through `strata.py`, UD-IQ3_XXS GGUF | on / off | about 32-34 | about 137 | 0.10 s | 22 Gi | 5174 MiB |
| RustingStrata 1.9.0, UD-IQ3_XXS GGUF | on | 30-32 | 343-366 | 0.10-0.16 s | 7.7 Gi | 5.4 Gi |
| the same | off | 28-32 | 343-366 | 0.14-0.17 s | 7.7 Gi | 5.4 Gi |

Single runs through `bench/run.sh`, 256 generated tokens after a warm-up:

| Profile | Series | Run 1 | Run 2 |
|---|---|---:|---:|
| balanced, MTP on | 1 | 16.24 | 17.40 |
| compact, MTP on | 1 | 21.13 | 25.28 |
| compact, MTP on | 2 | 21.42 | 25.05 |

RustingStrata by prompt length:

| Prompt | Decode | Prefill, cold |
|---|---:|---:|
| short | about 31 | |
| 5.6K tokens | 32.0 (MTP on), 29.4 (off) | about 343-365 |
| 22.5K tokens | 32.1 | 366 (22,493 tokens in 61.5 s) |

Read with care:

- The window was 256K, but the longest prompt tested had 22.5K tokens. A full 256K run is still open.
- All RAM figures except RustingStrata's are above the 16 GB that this project allows. Nothing was run with 16 GB.
- RustingStrata needed `--kv q8 --kv-host all --chunk 512` to start at 256K (#24). It has since been removed from this repository (`7d75745`).
- #25 says in words that Strata's prefill is faster and uses less RAM than RustingStrata's. Its own numbers say the opposite; the table follows the numbers.
- The measuring script (`bench_strata.py`) is not in the repository.

### 1.2 Muse Glimmer 30B on an RTX 3060, 25 December

Ryzen 7 5800X, 24 GB RAM, RTX 3060 12 GB, NixOS 25.05; `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf`, 256K window, 164-token prompt, 120 generated
tokens, n-gram drafting on. Source: issue [#5](https://github.com/BenediktChlopik/bun-engine/issues/5). Measured with the code of that day;
the planner has changed since and this has not been repeated.

| Setup | Decode | FFN layers on the CPU | Prompt |
|---|---:|---:|---:|
| this fork, `--kv f16` | 0.53 | 35 | 388 ms/token |
| this fork, `--kv q4_0` | 1.31 | 19 | 76 ms/token |
| hand-set llama.cpp | about 2 | 10 and the input embedding | |

## 2. TritFabric: FPGA board and i7-5820K

Measured by the upstream project [TritFabric](https://github.com/flufy3d/TritFabric) from 5 to 12 December: i7-5820K (6 cores, 12 threads),
32 GB DDR4-2133, Windows 10, one Microsoft FPGA 1768 (Arria 10) at 175 MHz. Model: AitherZeal-35B-v2 ternary, 23.55 GB. The engine has been
renamed and ported to Linux since; the raw logs are not in the repository. Full reports in [`reports/`](reports/).

### 2.1 Where it ended up (12 December)

| Decode, 12 threads | 64K | 128K |
|---|---:|---:|
| CPU alone | 15.30 | 15.01 |
| CPU + 1 board | 20.87 | 20.44 |
| CPU + 1 board, 4 guesses per step, repetitive text | 30.35 | |

| Cold prefill in minutes, 12 threads | 32K | 64K | 128K |
|---|---:|---:|---:|
| llama.cpp baseline | 35.5 | | |
| CPU alone | 9.05 | 19.7 (older code) | |
| CPU + 1 board | 5.49 | 11.29 | 23.15 |

The llama.cpp baseline decoded 5.0 tok/s at 32K.

### 2.2 llama.cpp baseline, CPU alone ([M2](reports/m2-qwen4-port-assessment.md))

| Prompt | Prefill | Decode |
|---|---:|---:|
| 2,048, cold | 16.5 | 6.3 |
| 2,048, warm | 14.4-19.5 | 8.0 |
| 4K | 18.0 | 6.1 |
| 8K | 17.6 | 6.4 |
| 32K | 15.3 | 5.0 |

Peak memory at 32K: 8.99 GB. Decode by threads at 2,048: 6 threads 8.0, 8 threads 7.2-8.0, 10 threads 7.7, 12 threads 5.9.

### 2.3 Own CPU engine against llama.cpp ([M2b](reports/m2b-32k-quality-g2b.md), medians of 3, 6 decode threads)

| Prompt tokens | llama.cpp prefill / decode | TritFabric prefill / decode |
|---|---:|---:|
| 18 | 14.54 / 8.13 | 20.95 / 14.14 |
| 6,370 | 18.39 / 7.11 | 56.14 / 14.04 |
| 14,829 | 17.77 / 7.31 | 55.55 / 13.94 |
| about 32.5K | 15.3 / 5.0 (one run) | 44.28 / 11.07 |

At 64K: prefill 54.75 (one run), decode 12.93. Quality at 32K: RULER 7 of 7, NoLiMa 3 of 3, multi-hop 0 of 1 (both engines fail it the same
way).

### 2.4 CPU engine, later state ([M3](reports/m3-host-engine-g3.md), [M3 FOR-32](reports/m3-host-for32-fastmath-5820k.md))

- 64K decode, 12 threads: 14.42; 6 threads: 12.93. Over the milestone: 11.42, 12.65, 14.36, 14.40, 14.42.
- 64K prompt (64,584 tokens): 1,179.7 s, 54.75 tok/s. Peak memory 8.04 GiB. Snapshot 879.9 MB, saved in 4.56 s, loaded in about 0.46 s.
- Drafts from repeated text (3 tokens, 6 threads): 18.64 against 11.37 without; code prompt 12.53 to 16.44; 4K context 12.35 to 11.93.
- With FOR-32 weights, 64K decode: 14.23 without, 15.30 with. Prefill of 2,048 tokens: 58.59 exact, 61.33 with fast-math (12 threads); 41.79 and
  44.68 (6 threads).

### 2.5 The board alone ([M4 pre-check](reports/m4-wp20-hardware-precheck.md), [M4 gate](reports/m4-gate-g4-onboard.md))

| What | Result |
|---|---|
| PCIe, 64 MiB to the board / back | 7.105 / 7.065 GB/s; both at once 13.031 |
| Board DDR4, sequential read / write | 36.50 / 36.34 GB/s |
| DDR4 read by the compute core (4 test cases) | 33.57-36.47 GB/s |
| 4 KiB to the board | 3.98 µs |
| Empty command | 2.70 µs |
| Correctness | 78 of 78 test vectors, 3 rounds, no difference |
| Die temperature | 50.4-51.7 °C |

### 2.6 CPU and board together ([M5 live](reports/m5-live-heterogeneous.md), [M6](reports/m6-128k-and-hardening.md))

64K decode, one answer at a time:

| Work split | 12 threads | 6 threads |
|---|---:|---:|
| CPU alone | 15.37 | 12.63 |
| fixed 50/50 | 12.27 | 11.64 |
| rebalanced | 20.85 | 17.65 |

| Guesses checked 4 at a time | Without | With | Accepted |
|---|---:|---:|---:|
| 64K prompt | 19.47 | 30.35 | 100 % |
| code | 20.81 | 26.95 | 81.2 % |
| frequently used code | 20.00 | 19.56 | |
| 4K context | 19.93 | 18.74 | |

Decode by context length with the board: 64K 20.81, 80K 20.69, 96K 20.60, 112K 20.53, 128K 20.41. Highest die temperature 68.0 °C.

### 2.7 Cold prefill ([M5 prefill](reports/m5-prefill-adr0007-g5.md), [WP-3.3](reports/m5-wp33-prefill-opt.md), [M6](reports/m6-128k-and-hardening.md))

| Run | Window | With board, exact | With board, fast-math | CPU alone |
|---|---|---:|---:|---:|
| first version (WP-3.2) | 32K | 432.4 s (75.04 tok/s) | 406.3 s (79.86) | 590.8 s (54.93) |
| first version (WP-3.2) | 64K | 864.2 s (74.73) | | |
| faster version (WP-3.3) | 32K | 329.4 s (98.52) | 310.4 s (104.53) | 542.9 s |
| faster version (WP-3.3) | 64K | 677.3 s (95.36) | | |
| M6 | 128K | 1,388.8 s (92.21) | 1,288.4 s (99.40) | |

128K snapshot: 1,678.7 MB, saved in 11.25 s, restored in 0.78 s, identical answers. Quality at 128K: 5 of 6.

### 2.8 Server through the HTTP API ([docs/server.md](docs/server.md#performance-and-tuning), single runs)

| What | Result |
|---|---|
| Decode, warm, 6 / 12 threads, high priority | 20.7-21.0 / 21.0-23.1 |
| Decode, 6 / 12 threads, normal priority, other programs running | 17.7-19.0 / 4.9-5.6 |
| New text, 10,411 tokens of context, model on SSD | prefill 93.5, decode 16.4 (repeated: 17.9) |
| The same kind of request, model on HDD | prefill 22.7, decode 6.47 |
| Cold prefill, 10,468 tokens, 12 / 6 prefill threads | 94.7 / 37.9 |
| New agent session, prompt start from the disk cache | 87 ms |
| Memory at a 64K window | 11.6 GiB working set, 3.3 GiB private |

### 2.9 Pictures ([M7](reports/m7-image-input.md), 12 threads)

| Picture | Vision tower, Q8_0 / F16 | Reading it | First answer | Decode after it |
|---|---:|---:|---:|---:|
| 640×384, 240 tokens | 2,515 / 2,832 ms | 3.24 s for 289 tokens | 6.0 s | 20.20 |
| 1280×800, 1,000 tokens | 14,238 / 15,870 ms | 10.80 s for 1,056 tokens | 25.1 s | 17.78 |

### 2.10 Quality of the ternary model ([report](reports/quality-benchmarks.md))

Against Qwen4-35B-A3B Q4_K_M, which ran on a Google Colab L4 with llama.cpp. Score in percent:

| Test (items) | Ternary | Q4_K_M |
|---|---:|---:|
| BFCL, tool calls (280) | 80.0 | 85.4 |
| HumanEval+, code (164) | 54.9 | 88.4 |
| IFEval, instructions (120) | 66.7 | 83.3 |
| GSM8K, maths (100) | 88.0 | 98.0 |
| MMLU-Pro, knowledge (112) | 60.7 | 91.1 |

Answers stuck in a loop: ternary 30 of 776, Q4_K_M none. Engine comparison on 100 paired questions: TritFabric 69 right, llama.cpp 64 (no
clear difference).

## 3. This fork, CPU only

Run in cloud workspaces with a few CPU cores, no card and no board. They show the effect of single changes, not the speed of your PC.

**Linux port** ([docs/linux.md](docs/linux.md#what-changed), 2 cores of a cloud Xeon):

| Change | Before | After |
|---|---:|---:|
| Model weights in 2 MB memory pages | 128.6 ms/token | 125.7 ms/token |
| Reading table rows that are not in RAM | 1.36 ms/token | 0.16 ms/token |
| Data read from disk for 200 tokens | 371 MB | 12 MB |

**The CPU's own work beside the boards** ([docs/bantam.md](docs/bantam.md#the-hosts-part-of-the-time), `bench_board_host`: boards replaced by
stubs that answer at once; ms per token, 2 cores, 2.1 GHz):

| Setup, share of rows on the CPU | Before | Now | Now, threads awake |
|---|---:|---:|---:|
| UD-IQ3, 1 board, 73 % | 52 | 25-26 | 21-24 |
| UD-IQ3, 2 boards, 47 % | 36 | 17 | 14-15 |
| UD-IQ3, 3 boards, 20 % | 18.6 | 10 | 7-7.5 |
| UD-IQ3, 4 boards, 0 % | 1.5 | 1.1 | 1.1-1.4 |
| Muse, 2 boards, 26 % | 159 | 56-64 | 45-46 |

The faster Q4_K routine behind most of it: 4.5 to 10.8 GB/s per thread.

**Drafting from project files** ([docs/lookup.md](docs/lookup.md#what-it-saves); replay with a stand-in tokenizer and no draft model, so
indicative only). Tokens per step:

| What the model writes | Strata's lookup | With the store | Fewer steps |
|---|---:|---:|---:|
| 81 edits, file read before, with line numbers | 2.98 | 3.13 | 5 % |
| the same, plain text | 3.18 | 3.22 | 1 % |
| 88 new files | 1.36 | 1.44 | 6 % |
| 81 edits, file not in the chat (upper bound) | 1.76 | 2.70 | 35 % |

**StepJEPA against Chain-of-Thought** ([research_notes/stepjepa](research_notes/stepjepa/README.md), 26 December): accuracy, not speed. Tiny
model of 0.7 million parameters, one seed, 3,000 steps, 200 problems per column. `*`: deeper than in training. Percent:

| Task | Method | 1 | 2 | 3 | 4* | 5* |
|---|---|---:|---:|---:|---:|---:|
| chain | StepJEPA | 32 | 24 | 28 | 16 | 13 |
| chain | StepJEPA without its extra loss | 21 | 22 | 18 | 14 | 10 |
| chain | Chain-of-Thought | 100 | 74 | 100 | 15 | 14 |
| chain | direct answer | 31 | 30 | 30 | 22 | 18 |
| pronto (50 is guessing) | StepJEPA | 50 | 47 | 60 | 50 | 47 |
| pronto (50 is guessing) | Chain-of-Thought | 51 | 46 | 57 | 52 | 48 |

## 4. Bantam: GTX 1660 SUPER

Measured by Bantam's author on 4 and 5 December: GTX 1660 SUPER 6 GB, Xeon E5-2690 v4, NVMe SSD, llama.cpp with Bantam's patches,
Qwen4-35B-A3B. The machine had 62 GB: all RAM sizes below, and 4 GB of VRAM, were imitated by filling memory. The card in this project's PC has less memory bandwidth (GTX 1660,
not SUPER). Full log: [lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md).

**Expert cache on the card** (§5.4; UD-Q3_K_XL, 16K, 6 threads; prose / code / thinking):

| Setup | Decode | Prefill, 4K prompt |
|---|---:|---:|
| all experts on the CPU | 18.0 / 16.3 / 13.4 | 251.6 |
| with a 1,920 MiB cache | 29.4 / 27.0 / 28.6 | 270.9 |

A later run with a different prompt per repeat decoded about 10 % lower than the first cache runs (§5.6).

**By RAM and VRAM size** (§5.16, §5.17, §5.22; 16K; prose / code / thinking):

| VRAM / RAM | Model file | Decode | Prefill, 8K prompt |
|---|---|---:|---:|
| 4 GB / 16 GB | UD-IQ2_XXS | 29.5-32.6 | 209 |
| 6 GB / 16 GB | UD-IQ2_XXS | 37-40 | 501 |
| 6 GB / 24 GB | UD-IQ2_M | 34.42 / 32.44 / 33.62 | 476 |
| 6 GB / 24 GB | UD-IQ3_XXS | 29.94 / 27.35 / 29.12 | 456 |
| 6 GB / 32 GB | UD-Q4_K_XL | 21.52 / 20.03 / 20.94 | 415 |

**Long contexts** (§5.34, §5.35; last engine state; UD-IQ2_XXS unless a row says otherwise, the 512K and 1M runs UD-IQ2_M; each run found
all 3 hidden passwords, except the stopped 1M run):

| Window, VRAM | Filled tokens | Prefill | Fill time | Decode at that depth |
|---|---:|---:|---:|---:|
| 64K, 4 GB | 56.7K | 220 | 4.3 min | 22.1 |
| 128K, 6 GB | 112.8K | 293 | 6.4 min | 31.2 |
| 192K, 6 GB | 161.0K | 254 | 10.6 min | 28.8 |
| 256K, 6 GB | 212.8K | 249 | 14.3 min | 24.6 |
| 256K, 6 GB, 24 GB RAM, UD-IQ2_M | 212.8K | 237 | 15.0 min | 21.9 |
| 512K, 6 GB, 32 GB RAM | 444.5K | 125.2 | 59 min | 16.2 |
| 1M, 6 GB, 32 GB RAM | stopped at 462.9K | 87 and falling | | |

**Drafting with MTP** (§5.10, §5.28): made it slower on these cards, about -20 to -30 %, although 74-93 % of guesses were right.

## 5. Other reports

Read, not checked. Each is one person's setup.

| Who | Hardware and file | Result |
|---|---|---|
| [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) | Muse, RTX 3060 12 GB, IQ3_XXS | 21 tok/s; 146-202 on a code rewrite with drafting, 32-41 on prose; 24.5 at 256K, highest reasoning effort |
| [RustingStrata's testers](https://github.com/BenediktChlopik/bun-engine/blob/151837594e5508f46c89f0c30aa9cefa87aabdcd/third_party/rustingstrata/docs/SUPPORTED_GPUS.md) | Qwen4 UD-IQ2_XXS, GTX 1660 SUPER, 32 GB | 46.8 tok/s; 54.1 with `--mtp 1` |
| [JustMeROMs](https://github.com/JustMeROMs/Strata) | two GTX 1660 SUPER | 35-37 decode, about 86 prefill |
| [qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660) | GTX 1660 SUPER, 16 GB RAM, IQ2_S | 50-73 decode |

More of these, with their setups: [the plan](README.md#-plan) ("Measured by others") and [README.md](README.md). Issue #5 also lists community results
for Muse on two cards.

## Adding a result

Write the date, card, CPU, RAM, model file, window, prompt length, generated tokens, the command, and who measured it. Mark memory limits that
were only imitated. `bin/bun-engine bench` measures tok/s on your own PC.
