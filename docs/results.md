# Every measured result

State: 29 December 2026. This section collects the measured results found in this repository, its branches, its issues and the Bantam submodule.
Estimates and simulations are left out.

**We have not measured any model on a graphics card ourselves.** The GPU numbers below come from a user, on the two PCs this project is made for (the GTX 1660 then with 31 GiB of RAM), or from the
projects this one builds on. Setups differ in card, model file, RAM and prompt, so do not compare rows across sections.

| Section | Who measured | Hardware | Checked by us |
|---|---|---|---|
| [1](#1-user-reports-gredo11dev) | gredo11dev (a user of this repository) | [GTX 1660](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), [RTX 2060](#rtx-2060-measured), [RTX 3060](#12-muse-glimmer-30b-on-an-rtx-3060-25-december) | no |
| [2](#2-tritfabric-fpga-board-and-i7-5820k) | TritFabric, the project the board engine comes from | i7-5820K, with and without one FPGA 1768 | no |
| [3](#3-this-fork-cpu-only) | this fork | cloud CPU, no card | own runs |
| [4](#4-bantam-gtx-1660-super) | Bantam's author | GTX 1660 SUPER | no |
| [5](#5-other-reports) | others | various | no |

"Decode" is writing the answer, "prefill" is reading the prompt, both in tokens per second (tok/s).

## 1. User reports (gredo11dev)

### 1.1 Qwen4-35B-A3B on a GTX 1660, 27 and 28 December

Unraid, Ryzen 5 2600, 31 GiB RAM + 15 GiB swap, GTX 1660 6 GB, SATA SSD, 256K window. Sources: issues
[#23](https://github.com/BenediktChlopik/bun-engine/issues/23), [#24](https://github.com/BenediktChlopik/bun-engine/issues/24),
[#25](https://github.com/BenediktChlopik/bun-engine/issues/25), [#30](https://github.com/BenediktChlopik/bun-engine/issues/30), [#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) and gredo11dev's files in [`bench/`](../benchmarks/gtx1660-strata/qwen4-slow-gtx1660.md) (results, log, `run.sh`).

| Engine and model file | MTP | Decode | Prefill, cold | First token, warm | RAM | VRAM |
|---|---|---:|---:|---:|---:|---:|
| RustingStrata 1.9.0, UD-IQ3_XXS GGUF | on | 30-32 | 343-366 | 0.10-0.16 s | 7.7 Gi | 5.4 Gi |
| the same | off | 28-32 | 343-366 | 0.14-0.17 s | 7.7 Gi | 5.4 Gi |
| Strata 0.2.44, `Balanced.strata` (22.64 GB) | on | 16.0-18.1 | 124.4 | 0.25 s | 25 Gi | 5.3 Gi |
| the same | off | 16.0-18.1 | 124.0 | | 25 Gi | 5.3 Gi |
| Strata 0.2.44, `Compact.strata` (11.49 GB) | on | 21.1-26.6 | 134.9 | 0.17 s | 19 Gi | 5.3 Gi |
| the same | off | 23.6-25.7 | 134.9 | | 19 Gi | 5.3 Gi |
| Strata through `strata.py`, UD-IQ3_XXS GGUF | on / off | about 32-34 | about 137 | 0.10 s | 22 Gi | 5174 MiB |

Single runs through [`benchmarks/gtx1660-strata/run.sh`](../benchmarks/gtx1660-strata/qwen4-slow-gtx1660.md), 256 generated tokens after a warm-up:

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

- The window was 256K, but the longest prompt in these tables had 22.5K tokens. Later chats reached 168K (below). A full 256K run: [#78](https://github.com/BenediktChlopik/bun-engine/issues/78).
- On 28 December the reporter wrote that it is not known whether RustingStrata's 343-366 tok/s were reached with a cache that already held the prompt ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)).
- All RAM figures except RustingStrata's are above the 16 GB that this project allows. Nothing was run with 16 GB.
- RustingStrata needed `--kv q8 --kv-host all --chunk 512` to start at 256K (#24). `rusting run` sets what it needs by itself now ([settings](rustingstrata.md)).
- #25 says in words that Strata's prefill is faster and uses less RAM than RustingStrata's. Its own numbers say the opposite; the table follows the numbers.
- The measuring script (`bench_strata.py`) is not in the repository.

What the reporter concluded (#23):

- Their goal was more than 15 tok/s at 256K; every setup in the table reached it. Their llama.cpp server before wrote about 17 tok/s.
- MTP drafts gave Strata Balanced 1.5-2 tok/s more, Compact about 1, RustingStrata next to nothing.
- Strata's warning that Balanced "may run slower" on a 6 GB card was too gloomy for them: 18.1 tok/s.
- They chose RustingStrata 1.9.0 with UD-IQ3_XXS for daily use, because it read prompts fastest and needed the least RAM.
- Only speed was measured. How good the answers of `Balanced.strata` and UD-IQ3_XXS are was not compared.
- By their estimate, reading a full 256K prompt would take about 35 minutes with either engine.
- The server started by the wrapper listened on 127.0.0.1 only; for another PC on the network they had to start the engine themselves with
  `--addr`. `strata run` takes the address from `Q4_HOST`.

**Strata, our build, on the same PC** ([#30](https://github.com/BenediktChlopik/bun-engine/issues/30), [#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39); driver 615.78.08, nvcc 12.4, commit `2e38473` with
pull request 29, `--main 0 --helpers none`).

The server with the tuned settings (`--own --kv-resident 8192 --draft mtp:2`), from the engine's log, 28 December:

| Prompt | of it known already | reads, tok/s | writes, tok/s |
|---|---:|---:|---:|
| **16,023 tokens, new** | 0 | **153.7** | 28.3 |
| 168,317 tokens | 165,487 | 309.8 | 33.1 |
| 165,491 tokens | 160,573 | 324.9 | |
| 159,039 tokens | 158,314 | 258.1 | |

Writing stayed at 33.1-34.5 tok/s, also in chats of more than 160,000 tokens.

What `strata tune --own` found on the way there. "Reads" is its own prompt of a few thousand tokens:

| Setting | writes | reads |
|---|---:|---:|
| ready-made engine, as set up (the best of its 14 rows) | 32.1 | 133 |
| our build, as set up, first start of the day | 22.1 | 134 |
| drafts: up to 2 tokens / 4 tokens | 25.5 / 23.8 | 144 / 152 |
| drafts: smaller draft layer / word table in 4 bits | 23.7 / 23.4 | 152 / 146 |
| **experts: decoded in one go** | 28.4 | 152 |
| experts: inputs in shared memory / gate and up in one kernel | 25.3 / 24.1 | 151 / 136 |
| layers independent / fewer launches | 16.9 / 21.1 | 143 / 144 |
| tables: inputs loaded once / unrolled loops | 16.7 / 20.4 | 145 / 144 |
| attention: two cells per step / queries in registers | 22.3 / 28.3 | 141 / 138 |
| GPU priorities in the graph | 28.0 | 144 |
| **cache: new experts one step later** | 31.7 | 153 |
| DraftBridge | 31.8 | 153 |
| CPU: 3-bit rows with AVX2 / likely experts read ahead | 30.8 / 21.5 | 150 / 142 |
| GTX 16: without the newer Turing kernels / draft checks unrolled | 30.8 / 31.4 | 137 / 153 |
| GTX 16: window search (`SELECT_SIMT=1`) | 32.0 | 152 |
| GTX 16: attention without tensor-core instructions, FP32 / fp16 | 28.9 / 30.2 | 153 / 152 |

How many tokens of the window stay on the card, also behind a prompt of 70,000 tokens:

| Tokens on the card | writes | reads the short prompt | writes behind 70K tokens |
|---:|---:|---:|---:|
| 131,072 | does not fit | | |
| 65,536 | 29.5 | 137 | 26.9 |
| 32,768 (our default until 27 December) | 31.8 | 153 | 29.2 |
| 16,384 | 23.5 | 218 | 24.2 |
| **8,192 (now the default on 8 GB or less)** | **33.4** | 368 | **32.4** |
| 4,096 | 32.6 | 358 | 20.1 |
| 8,192, window in 4 bits (`--kv q4_0`) | 29.9 | 367 | 29.8 |

- **30 tok/s writing is reached. 300 tok/s reading is not:** new long prompts are read at about 150 tok/s. This page said otherwise on 27 December; that rested on
  the 368 in the last table.
- **Why 368 there and 154 with a real prompt?** The reporter takes the 368 for a prompt that was cached. Our reading of the numbers is another one, **a guess, not tested:** `tune` starts
  the server anew for each row, and the figure follows the setting (368, 358 and 367 with 8,192 tokens or fewer on the card, 137 to 218 with more). The short prompt fits into the part of the window
  that is on the card, 16,000 tokens do not. Either way it says nothing about long prompts. `tune` now also shows how fast the long prompt itself is read.
- Settings that should be equal lie between 17 and 32 tok/s, with 6.3 GiB of swap in use and the disk 97 % full at the time. So single rows say little; `tune` now
  measures gains twice.
- **Came on 29 December** ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [1.1c](#gtx-1660-server-day)): a prompt of 206,523 tokens with MTP on and off, twelve turns behind it with RAM and video memory, and the server's log of a whole day.
  **Still to come from the reporter:** llama.cpp with our patches on this PC, and a run over hours.

**One change at a time.** To find out what a setting does, with a new prompt of 22.5K tokens, as in the RustingStrata figures. Each line takes one start and writes
`runs/measure/NAME/qwen.md`. `measure` starts with the tuned settings if there are any, so put them away first:

```bash
mv runs/strata/start-tuned.sh runs/strata/start-tuned.away     # rename it back afterwards
m() { MEASURE_DIR=runs/measure/$1 bin/bun-engine measure qwen --only =strata --fill 22500 -- --main 0 --helpers none "${@:2}"; }
m base                        # 8192 tokens on the card
m base-again                  # the difference to the line above is the noise: smaller steps mean nothing
m window-32k --kv-resident 32768
m window-4k --kv-resident 4096
m piece-8k --prefill 8192     # tokens read at once; may not fit 6 GB
m piece-2k --prefill 2048
m kv-4bit --kv q4_0           # half the size; answers change a little
m own --own                   # after "strata build"
MEASURE_DIR=runs/measure/rusting bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500
```

<a id="rtx-2060-measured"></a>
### 1.1b Qwen4-35B-A3B on an RTX 2060, 28 December

From gredo11dev's laptop ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)): RTX 2060 6 GB, Debian, 15.4 GB RAM, UD-IQ3_XXS, RustingStrata 1.9.1 with our patches as of `2fcb32f` (01 to 24), CUDA 13.1.
**The first numbers of our patched RustingStrata on a real card.** `tune` with a 256K window: 105 tries, 4 hours 7 minutes.

| | writes | reads |
|---|---:|---:|
| as set up | 34.3 | 218 |
| **tuned** | **36.0** | **275** |
| tuned, behind a long prompt | 30.8 | 416 (the long prompt itself) |
| 8 chats at once, their own speeds added up ([not a total](#chats-added-up)) | 129.1 | a short message waits 25.3 s behind a long prompt |

- <a id="chats-added-up"></a>**129.1 is not what eight chats write together** (found on 29 December). `rusting tune` added up the speeds of the single chats, and each chat's clock starts with its own first word. Chats that write one after the other
  then count as if they wrote at once. That it happened shows in the same log: 8 chats with at most 2 in a step gave 123.7, with up to 8 in a step 127.6. 129.1 is only an upper limit, and so are 71.4 for four chats and 42.7 for two. In our rough replay of the three sums the real total of
  eight is 30 to 75 tok/s; others measured [1.0 to 1.3 times a queue](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/rustingstrata_three_cards/06-several-users.md). `rusting tune` and `rusting load` count by the clock now; not measured again yet.
- **The goal of 30 tok/s writing and 300 reading is reached** by the figures behind a long prompt. `rusting check`: 3 of 3 answers unchanged.
- **Patches:** 02, 12, 14 and 16 stay on; 20 and 21 were slower elsewhere; 01, 03 to 11, 15, 19 and 22 to 24 were not kept, though SpecFit (01) and LuckySpec (07) wrote clearly faster in their one start ([below](#rtx-2060-tries)). The same setting twice differed by 6.3 to 8.3 %, with
  3.9 to 4.9 GiB of swap in use, so smaller gains could not be seen. That is no proof that a patch does nothing, nor that one that stayed on helps.
- Patches 25 to 65 came later and are not measured, and none of these figures is from RustingStrata 1.9.3.

The report of `bench rusting --report` for the same laptop, tok/s:

| `--mtp 1` | fast, bridge | fast | 4 drafts, SpecFit | plain | tuned | 4 drafts | context drafts | window in 4 bits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **40.2** | 38.0 | 37.3 | 37.2 | 35.9 | 35.4 | 35.3 | 31.3 | 28.2 |

**Why one draft beats the tuned settings here:** probably because the two did not measure the same window. Without `--ctx` this report used 16,384 tokens, which stay on the card, while `tune` had
searched the best for 256K with the window in RAM. Changed on 29 December: the report now takes the window that was tuned and names it, and says so when another setting is clearly ahead;
`rusting run` starts an RTX 2060 with one draft by itself; `tune` tries drafts once more at the end, measures the start and the best again one after the other, and warns when the
noise is above 5 %. The changed `tune` has not been run yet. Compare on the laptop, with the swap emptied before:

```bash
sudo swapoff -a && sudo swapon -a                # needs enough free RAM
bin/bun-engine measure rusting --only tuned      # the window that was tuned
bin/bun-engine measure rusting --only "mtp 1"
```

<a id="rtx-2060-tries"></a>**Single tries of that run** (`laptop/rusting-tune.log` in the raw logs of [#48](https://github.com/BenediktChlopik/bun-engine/issues/48)). Each is one start. The same setting twice differed by 6 to 8 %, and the short prompt
was read at 151 to 384 tok/s whatever was set, so take them as hints:

| Try | writes | reads | reads the long prompt | writes behind it |
|---|---:|---:|---:|---:|
| the best that was kept | 36.0 | 275 | 416 | 30.8 |
| two drafts / as many as pay off (SpecFit) | 41.4 / 43.0 | 221 / 248 | | |
| pieces of 512 tokens, in a buffer of their own (patches 03, 10) | 34.7 | 209 | 278 | 29.9 |
| pieces of up to 4,096 tokens (the best: up to 1,024) | 29.0 | 297 | **605** | 27.9 |
| layer by layer, 4,096 tokens at once (patch 20) | 36.3 | 355 | **531** | 29.3 |
| layer by layer, 8,192 / 16,384 tokens | 35.9 / 34.0 | 384 / 384 | 528 / 546 | 23.7 / 24.9 |
| some experts on the CPU (`--prefill-cpu`) | 29.4 | 212 | 488 | 31.1 |
| the window in 4 bits (`--kv q4`) | 33.1 | 228 | 425 | 32.5 |
| 256 instead of 512 MB of the card kept free | 29.7 | 307 | | |
| without the window that takes its RAM bit by bit (patch 14) | 30.0 | 156 | | |
| prompts on int8 tensor cores (patch 06) / with integers, without tensor cores | 33.7 / 34.4 | 291 / 151 | | |
| the model file in huge pages | **8.5** | **40** | | |
| kernel blocks of 128 | does not compile | | | |
| changes the answers: LuckySpec / experts on the card preferred | 48.3 / 41.5 | 201 / 287 | | |

- **The long prompt's figure is the steady one:** fourteen starts whose settings have nothing to do with the pieces read its 22,500 tokens at 410 to 427 tok/s. Three kinds of settings moved it up: bigger pieces, layer by layer, and the CPU's help.
- **None of the three was kept.** Patch 20 with 4,096 tokens lost 5 % of the writing behind the long prompt, which is less than two equal runs differ by on this laptop; a fixed limit of 3 % ended it. Bigger pieces and
  the CPU's help wrote 18 to 19 % slower in the short test of their start, which may be real or that laptop's jumps. Counted over a turn with that prompt and an answer of 500 tokens, patch 20 would have taken 59 instead of
  70 s, the CPU's help 62.
- **Two drafts and SpecFit wrote 41 to 43 tok/s** and were not kept either: in their start the short prompt was read more slowly, which another number of drafts should not change.
- **Changed on 29 December:** `rusting tune` counts a gain, and a loss elsewhere, only beyond what two runs of one setting differ by, for each figure. A try that gains is measured twice before a loss counts against it, and another
  way to draft is judged by writing. Below 24 GB of RAM it does not try the model file in huge pages any more, and nowhere the kernel blocks of 128. Checked with stand-ins: what the laptop keeps now, only a new run tells.
- **As a running server** with the tuned settings: a new prompt of 16,355 tokens was read at 447 tok/s, the first word came after 37 s, then 27.1 tok/s. The next turn read 2,782 new tokens at 349 tok/s (16,611 known): first word
  after 8 s, then 31.5 tok/s. A second question about the same long text took 21.6 s, and 3.9 s with patch 21, which was not kept because that start wrote 26.9 tok/s.
- `bench` on the same laptop, medians of three: prose 36.2, code 34.0, edits 35.5, German 39.9 tok/s. Building the engine took 4 min 48 s there and 6 min 24 s on the server.

<a id="gtx-1660-server-day"></a>
### 1.1c A day of a coding agent in the server's log: GTX 1660, 28 December

From gredo11dev's raw logs ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), branch [`logs/rawdata-20261229`](https://github.com/BenediktChlopik/bun-engine/tree/logs/rawdata-20261229), `tower/run.log`):
the server of 1.1 while a coding agent worked with it. GTX 1660, **31 GiB of RAM**, Strata (our build), 256K window with 8,192 tokens of it on the card. 242 requests between 28 December 01:31 and
29 December 02:41, 4.8 hours of work in all. Counted with [`bin/bun-engine logs --day`](../benchmarks/server_day.py), which does the same for your log.
**Not measured: 16 GB of RAM, and RustingStrata,** the standard engine now.

**Four fifths of the waiting was reading prompts, one fifth writing.**

| | |
|---|---|
| reading prompts | 79 % of the time, 3.8 hours |
| writing answers | 21 %, 1.0 hour, 126,795 tokens |
| prompt tokens sent | 21.2 million, 88.4 % of them known already |
| read | 2.04 million tokens |
| reads of 20 seconds and more | 48 requests: 96 % of the reading, 76 % of all the time |

Writing did not depend on the chat's length (answers of 200 tokens and more, median): 33.3 tok/s below 32K tokens, 34.5 up to 131K, 33.5 up to 200K, 31.4 above.

**How fast a prompt was read depended on how much of it was new** (reads that were not ended early):

| New tokens | Requests | Read at, median | The middle half |
|---|---:|---:|---|
| 1 to 127 | 36 | 83 tok/s | 67 to 95 |
| 128 to 511 | 88 | 170 | 148 to 201 |
| 512 to 1,023 | 36 | 239 | 222 to 260 |
| 1,024 to 5,631 | 33 | **303** | 283 to 327 |
| **5,632 and more** | 38 | **146** | 145 to 147 |

- **The step is at two pieces.** The engine read in pieces of 2,816 tokens, and all 38 reads of two pieces or more lay between 127 and 154 tok/s, the 33 below at 193 to 340. Strata's source names what changes there: on one card
  with few experts in video memory it reads a prompt of two pieces or more layer by layer (`small_card_prompt_path` in `engine/include/strata/core/sm120_series.hpp`). Its authors measured that as 9 to 50 % sooner
  on an RTX PRO 5000 and an RTX 5070; for RTX 30 cards with 8 GB the same source notes a loss of 23 to 38 % at 16K tokens and keeps the old way there (comments in `engine/src/program/generate.cpp`).
  The log fits: while a long prompt is read, two pieces are reported together every 36 to 38 seconds.
- **Changed on 29 December:** `strata run` lets a GTX 16 go on piece by piece (`STRATA_PREFILL_LAYER_MAJOR=0`; Strata's own way: `--set STRATA_PREFILL_LAYER_MAJOR=1`). **The switch itself has never run on a card.** If long
  prompts are then read as the shorter ones were, the reads of two pieces and more take half the time; they were 75 % of all the time here. Both ways round differently, as they do today between a short prompt and a long one.
  One start each tells it: [#78](https://github.com/BenediktChlopik/bun-engine/issues/78).
- This is the likely reason for the 153 against 368 tok/s of [#31](https://github.com/BenediktChlopik/bun-engine/issues/31): the tuner's prompt was shorter than two pieces, real prompts are not.
  A guess for the slower rows of that table: with more of the window on the card the pieces get smaller, so the same prompt has two of them.

**What was read at length, and why:**

| Why | Reads | Time | Of the reading |
|---|---:|---:|---:|
| a chat came back with only its first 16,896 tokens known (11), and the tries after it (4) | 15 | 78 min | 34 % |
| a test: one prompt of 206,523 tokens, three times from the start | 3 | 68 min | 30 % |
| nothing known: a new chat, a restart, or a chat that the engine no longer had | 9 | 47 min | 21 % |
| the same test: another question behind the same text | 12 | 13 min | 6 % |
| other reads with a part known | 9 | 12 min | 5 % |

- **Eleven times back to 16,896 tokens.** A chat of 41,000 to 130,000 tokens had more than 99 % of its prompt known in the turn before. Then only its first 16,896 tokens were, and 17,000 to 95,000 tokens were read again,
  2 to 11 minutes each time. In nine of the eleven the new prompt was 600 to 7,000 tokens shorter than the one before: the program had cut or replaced something inside its chat. Strata keeps six points to go on from,
  the first one and the five used last. Those five lie at the last turns, so a change further back leaves only the first.
  **The likely cause:** all eleven came after a restart with the chat setting `preserve_thinking=False` (line 1,363 of the log), none before it. A new message of the user then takes out the thinking of the turn before.
  The log does not say who wrote each request, so this is not proven ([what helps](long-chats.md#dropped-thinking)).
- **Eleven requests were ended early** by their program while the prompt was read: 44 minutes, a fifth of the reading, and 362,879 tokens read for requests that got no answer. Eight ended after 6 to 162 seconds, three after 483, 597 and
  889 seconds. The next try went on from the last point the engine had kept; 81,820 tokens were lost when two other requests came between, and 11,260 because the first point comes after 16,896.
- **The test with 206,523 tokens** (79 % of the window, the longest prompt so far): 22.7 minutes to read from the start (151.8 tok/s), then 29.0 tok/s. Another question behind the same text read 9,414 tokens again each
  time, 64.5 s, because the last point lay at 197,120 tokens. Behind it: 31.2 to 32.9 tok/s with MTP drafts, 23.6 to 33.2 without, so drafts made no clear difference there. Six turns each, steady: 5,454 MiB of video memory
  and 24.5 to 25.3 GiB of RAM with drafts, 5,446 MiB and 23.0 to 23.5 GiB without. After each restart the 13.2 GiB of experts loaded in 55 to 78 s.
- **Experts:** 1,016 of them (1.32 GiB) were on the card. For a token, 69 % of the experts it needed were there (median), 18 % came over PCIe and 13 % were computed by the CPU. Answers were not faster where more were on the card.

**Changed on 29 December for the first and fourth row,** in `strata run`, with Strata's own options and in the same RAM; none of it has run on a card (`--chat-cache plain` leaves them out):

| Option | What it does |
|---|---|
| `--prompt-cache-spread` | the six points lie spread back from the end of a chat. A change some thousand tokens back then reads about that much again, not the whole chat (Strata's `docs/DETAILS.md`: 10.2 against 40.0 s in a chat of 82,593 tokens) |
| `--prompt-cache-tail` | one more point near the end of a long prompt, on one card. Another question behind the same text then reads about one piece again |
| `--conversation-cache-min-tokens 2048` | short requests that a program sends by itself (titles, summaries; six of 29 to 407 tokens here) take none of the four places for parked chats |

**What a program can do itself:** leave the start of its chat as it is, shorten old turns seldom and then much at once, and wait longer for an answer than a long read takes. At 150 tok/s a full window reads for 29 minutes.

<a id="rtx-2060-server-day"></a>
### 1.1d An RTX 2060 as a server for agents, a tune and the first pool tune: 29 and 30 December

gredo11dev's logs of 30 December ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), branch `logs/rawdata-20261230`), counted on 30 December. His measurements; we have no card.

**The server, 30 December 02:29 to 03:58.** RTX 2060, 15 GiB of RAM, RustingStrata, an abliterated file, `--parallel 8 --kv q4 --kv-host all --cache-ram 768`, no drafts, agents with 31 to 53 tools. Counted by `logs --day`:

- 110 requests, 6,932,323 tokens sent, 85.6 % known already. 995,406 were read, 92,741 written.
- **Three chats fit on the card at once**, not eight; the others wait.
- **11 long reads, 39 minutes, began from nothing although a chat of nearly that size had been there before.** Likely cause, not proven: 768 MB of RAM hold about one chat of 100,000 tokens put aside.
- Answers of 200 tokens and more wrote at 23.0 tok/s (median); several after 03:00 at 5 to 9.

**`rusting tune` on the same laptop, 29 December:** writes 47.4 instead of 38.4 tok/s, reads a new prompt at 528 instead of 553, a long one at 593. The winner reads 2,048 tokens at once in a buffer of its own (patches 03 and 10 instead of 16). The same
start measured twice gave 38.4 and 41.5 tok/s written and 553 and 452 read, so part of the gain is chance.

**The first `pool tune` on real cards, 29 December** (RTX 2060 and RTX 3060, without the GTX 1660): nothing beat the start by more than two equal runs differ (13 %). Start: an answer after 34.7 s, 17.0 tok/s together, a short question waits
39.5 s. "Where it is done first" gave 30.8 s, 19.1 tok/s and 32.4 s: better in both its runs, not proven. Alone the RTX 3060 wrote 10 **characters** a second against 100 of the RTX 2060 (read: 204 against 462). Why is not known.

**GTX 1660:** serves with RustingStrata now instead of Strata: 17.7 tok/s on a request of 40 tokens, 28.7 over 300 (reported by an agent on that PC).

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
renamed and ported to Linux since; the raw logs are not in the repository. Full reports: issue [#140](https://github.com/BenediktChlopik/bun-engine/issues/140).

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

### 2.2 llama.cpp baseline, CPU alone ([M2](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m2-qwen4-port-assessment.md))

| Prompt | Prefill | Decode |
|---|---:|---:|
| 2,048, cold | 16.5 | 6.3 |
| 2,048, warm | 14.4-19.5 | 8.0 |
| 4K | 18.0 | 6.1 |
| 8K | 17.6 | 6.4 |
| 32K | 15.3 | 5.0 |

Peak memory at 32K: 8.99 GB. Decode by threads at 2,048: 6 threads 8.0, 8 threads 7.2-8.0, 10 threads 7.7, 12 threads 5.9.

### 2.3 Own CPU engine against llama.cpp ([M2b](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m2b-32k-quality-g2b.md), medians of 3, 6 decode threads)

| Prompt tokens | llama.cpp prefill / decode | TritFabric prefill / decode |
|---|---:|---:|
| 18 | 14.54 / 8.13 | 20.95 / 14.14 |
| 6,370 | 18.39 / 7.11 | 56.14 / 14.04 |
| 14,829 | 17.77 / 7.31 | 55.55 / 13.94 |
| about 32.5K | 15.3 / 5.0 (one run) | 44.28 / 11.07 |

At 64K: prefill 54.75 (one run), decode 12.93. Quality at 32K: RULER 7 of 7, NoLiMa 3 of 3, multi-hop 0 of 1 (both engines fail it the same
way).

### 2.4 CPU engine, later state ([M3](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m3-host-engine-g3.md), [M3 FOR-32](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m3-host-for32-fastmath-5820k.md))

- 64K decode, 12 threads: 14.42; 6 threads: 12.93. Over the milestone: 11.42, 12.65, 14.36, 14.40, 14.42.
- 64K prompt (64,584 tokens): 1,179.7 s, 54.75 tok/s. Peak memory 8.04 GiB. Snapshot 879.9 MB, saved in 4.56 s, loaded in about 0.46 s.
- Drafts from repeated text (3 tokens, 6 threads): 18.64 against 11.37 without; code prompt 12.53 to 16.44; 4K context 12.35 to 11.93.
- With FOR-32 weights, 64K decode: 14.23 without, 15.30 with. Prefill of 2,048 tokens: 58.59 exact, 61.33 with fast-math (12 threads); 41.79 and
  44.68 (6 threads).

### 2.5 The board alone ([M4 pre-check](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m4-wp20-hardware-precheck.md), [M4 gate](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m4-gate-g4-onboard.md))

| What | Result |
|---|---|
| PCIe, 64 MiB to the board / back | 7.105 / 7.065 GB/s; both at once 13.031 |
| Board DDR4, sequential read / write | 36.50 / 36.34 GB/s |
| DDR4 read by the compute core (4 test cases) | 33.57-36.47 GB/s |
| 4 KiB to the board | 3.98 µs |
| Empty command | 2.70 µs |
| Correctness | 78 of 78 test vectors, 3 rounds, no difference |
| Die temperature | 50.4-51.7 °C |

### 2.6 CPU and board together ([M5 live](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m5-live-heterogeneous.md), [M6](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m6-128k-and-hardening.md))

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

### 2.7 Cold prefill ([M5 prefill](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m5-prefill-adr0007-g5.md), [WP-3.3](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m5-wp33-prefill-opt.md), [M6](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m6-128k-and-hardening.md))

| Run | Window | With board, exact | With board, fast-math | CPU alone |
|---|---|---:|---:|---:|
| first version (WP-3.2) | 32K | 432.4 s (75.04 tok/s) | 406.3 s (79.86) | 590.8 s (54.93) |
| first version (WP-3.2) | 64K | 864.2 s (74.73) | | |
| faster version (WP-3.3) | 32K | 329.4 s (98.52) | 310.4 s (104.53) | 542.9 s |
| faster version (WP-3.3) | 64K | 677.3 s (95.36) | | |
| M6 | 128K | 1,388.8 s (92.21) | 1,288.4 s (99.40) | |

128K snapshot: 1,678.7 MB, saved in 11.25 s, restored in 0.78 s, identical answers. Quality at 128K: 5 of 6.

### 2.8 Server through the HTTP API ([docs/server.md](server.md#performance-and-tuning), single runs)

| What | Result |
|---|---|
| Decode, warm, 6 / 12 threads, high priority | 20.7-21.0 / 21.0-23.1 |
| Decode, 6 / 12 threads, normal priority, other programs running | 17.7-19.0 / 4.9-5.6 |
| New text, 10,411 tokens of context, model on SSD | prefill 93.5, decode 16.4 (repeated: 17.9) |
| The same kind of request, model on HDD | prefill 22.7, decode 6.47 |
| Cold prefill, 10,468 tokens, 12 / 6 prefill threads | 94.7 / 37.9 |
| New agent session, prompt start from the disk cache | 87 ms |
| Memory at a 64K window | 11.6 GiB working set, 3.3 GiB private |

### 2.9 Pictures ([M7](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m7-image-input.md), 12 threads)

| Picture | Vision tower, Q8_0 / F16 | Reading it | First answer | Decode after it |
|---|---:|---:|---:|---:|
| 640×384, 240 tokens | 2,515 / 2,832 ms | 3.24 s for 289 tokens | 6.0 s | 20.20 |
| 1280×800, 1,000 tokens | 14,238 / 15,870 ms | 10.80 s for 1,056 tokens | 25.1 s | 17.78 |

### 2.10 Quality of the ternary model ([report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/quality-benchmarks.md))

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

**Linux port** ([docs/linux.md](linux.md#what-changed), 2 cores of a cloud Xeon):

| Change | Before | After |
|---|---:|---:|
| Model weights in 2 MB memory pages | 128.6 ms/token | 125.7 ms/token |
| Reading table rows that are not in RAM | 1.36 ms/token | 0.16 ms/token |
| Data read from disk for 200 tokens | 371 MB | 12 MB |

**The CPU's own work beside the boards** ([docs/bantam.md](bantam.md#the-hosts-part-of-the-time), `bench_board_host`: boards replaced by
stubs that answer at once; ms per token, 2 cores, 2.1 GHz):

| Setup, share of rows on the CPU | Before | Now | Now, threads awake |
|---|---:|---:|---:|
| UD-IQ3, 1 board, 73 % | 52 | 25-26 | 21-24 |
| UD-IQ3, 2 boards, 47 % | 36 | 17 | 14-15 |
| UD-IQ3, 3 boards, 20 % | 18.6 | 10 | 7-7.5 |
| UD-IQ3, 4 boards, 0 % | 1.5 | 1.1 | 1.1-1.4 |
| Muse, 2 boards, 26 % | 159 | 56-64 | 45-46 |

The faster Q4_K routine behind most of it: 4.5 to 10.8 GB/s per thread.

**Drafting from project files** ([docs/lookup.md](lookup.md#what-it-saves); replay with a stand-in tokenizer and no draft model, so
indicative only). Tokens per step:

| What the model writes | Strata's lookup | With the store | Fewer steps |
|---|---:|---:|---:|
| 81 edits, file read before, with line numbers | 2.98 | 3.13 | 5 % |
| the same, plain text | 3.18 | 3.22 | 1 % |
| 88 new files | 1.36 | 1.44 | 6 % |
| 81 edits, file not in the chat (upper bound) | 1.76 | 2.70 | 35 % |

**RAM of llama-server** (27 December, 2 cores, random weights; memory of its own, without the model file):

| Server | llama.cpp's defaults / before | Now |
|---|---:|---:|
| Chat, after 10 different chats of 6,000 tokens | 1,097 MiB | 1,097 MiB |
| after 40 | 3,965 MiB, still growing (limit 8 GiB) | 1,192 MiB |
| Embeddings, model of the size of Qwen3-Embedding-0.6B, after a text of 8,000 tokens | 1,902 MiB | 1,460 MiB |

The chat model was tiny, with about Muse's cache per token. The last chat went on without being read again in both cases; the embeddings are the same.

**StepJEPA against Chain-of-Thought** ([research_notes/stepjepa](../research_notes/stepjepa/README.md), 26 December): accuracy, not speed. Tiny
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
| [udero.io](https://udero.io/blog/running-muse-glimmer-15-30b-dflash-2-at-67-toks-with-576k-context-on-dual-rtx-3060-12gb) | Muse, two RTX 3060 12 GB, UD-Q4_K_XL, 576K window, 8-bit KV cache | 20.51 without drafting; with DFlash-2 46.68 (sampling) to 67.15 (greedy) |
| [udero.io, second post](https://udero.io/blog/muse-glimmer-30b-on-dual-rtx-3060-12gb-each) | the same cards and file, 256K window | 30 and more |
| [llamaperf report](https://llamaperf.com/report/d5012a8b-b348-4f46-bf44-969b4f44fedc) | Muse, RTX 3060 + RTX 3070, IQ4_XS, 64K, DFlash draft on the second card | 42.0 decode, 684.9 prefill |

The last three rows are as listed in issue #5; we did not read the sources. More of these, with their setups: [speed details](speed.md#speed-details)
("Measured by others").

## Adding a result

Write the date, card, CPU, RAM, model file, window, prompt length, generated tokens, the command, and who measured it. Mark memory limits that
were only imitated. `bin/bun-engine bench` measures tok/s on your own PC.

## Measuring and analysis tools

```bash
bin/bun-engine bench --runs 3 --german --json result.json      # median and range, draft acceptance, every run saved
bin/bun-engine measure muse                                    # start, measure and stop one setting after another; also "qwen"
bin/bun-engine cpu-speed                                       # how fast the CPU can help the boards
python3 benchmarks/cache_sim.py sim TRACE --cache 22%             # expert cache policies on a router trace (docs/bantam.md)
python3 benchmarks/count_launches.py --help                       # GPU kernel launches per token, without a GPU
python3 benchmarks/estimate_bitstream.py                          # what a new FPGA bitstream could gain
python3 benchmarks/estimate_strata.py                             # speed model for Strata, compared with published runs
bin/bun-engine fpga table                                     # the boards' own server: slower and faster CPUs, 1 to 4 boards
bin/bun-engine lora compare tasks.jsonl --json result.json     # tasks with and without a LoRA adapter (docs/lora.md)
```

Which drafts work together with the boards: [table](bantam.md#which-combinations-work-binbun-engine-cluster).
