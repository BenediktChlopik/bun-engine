# Speed: figures, estimates, bottlenecks

## Speed summary (current estimates)

<a id="pool-speed"></a>**Output** is what the model writes, **input** how fast it reads a prompt that is new to it. — means that nobody has measured or estimated it. In the pool a model is as fast as alone; the pool itself has not been measured. RustingStrata is at 1.9.3 since 31 December and its speed is not measured: the figures are from the version that their row or line names.

| Model | Card | Engine | Output | Input | Status |
|---|---|---|---:|---:|---|
| **Qwen4** UD-IQ3_XXS, 256K | **RTX 2060** | RustingStrata 1.9.1, patches 01-24, tuned | **36**, 31 behind a long prompt | **275**, a long prompt **416** | [measured by a user](results.md#rtx-2060-measured), 15.4 GB RAM |
| the same, 8 chats together | RTX 2060 | the same, `--parallel 8` | below 129 | — | the same laptop; [the chats' speeds added up, not a total](results.md#chats-added-up) |
| **Qwen4**, 256K | **GTX 1660** | Strata, our build, tuned | **33-34** | **154** (16K tokens) | [measured by a user](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), 31 GiB RAM |
| **Qwen4**, 256K | **GTX 1660** | RustingStrata 1.9.0 | **28-32** | 343-366 (22.5K tokens; perhaps partly from the cache) | the same PC, without our patches |
| Qwen4 UD-IQ2_XXS (smaller file) | GTX 1660 SUPER | RustingStrata | 46.8, with a draft 54.1 | — | [reported by its testers](https://github.com/BenediktChlopik/bun-engine/blob/151837594e5508f46c89f0c30aa9cefa87aabdcd/third_party/rustingstrata/docs/SUPPORTED_GPUS.md), 32 GB RAM |
| Qwen4, 128K | RTX 3060 | RustingStrata 1.6.1 | 64-72 | — | [measured by others](rusting-research.md#what-others-measured), 29 GB RAM |
| Qwen4, 256K | RTX 3060, or both small cards | Strata | 54-79, code 67-98 | — | [estimate](#speed-estimates-with-a-256k-window-toks), likely too high |
| Qwen4, one model on two PCs | RTX 2060 + GTX 1660 | RustingStrata, `cluster --rusting` | 39-42 | — | [calculated](two-pcs.md#one-chat-on-two-pcs), never run |
| Muse 3 bit, IQ3_XXS | RTX 3060 | llama.cpp | 21, repeated code 146-202 | — | reported by 0xVirlx, not our build |
| Muse, ternary hybrid / pure ternary, 16K | RTX 3060 | llama.cpp (`--llama`) | 22-23 / ~34 | — | estimate |
| Muse | any | RustingStrata, `--fast`, `--kv-host` | — | — | never run ([limits](rustingstrata.md#rusting-muse)) |

**What that means for waiting** (calculated from the measured speeds; a chat that goes on reads only its new part):

| New text | RTX 2060, 275-416 tok/s | GTX 1660 with Strata, 154 tok/s |
|---|---:|---:|
| a file of 4,000 tokens | 10 to 15 s | 26 s |
| 16,000 tokens | 40 s to 1 min | 1:45 min |
| 30,000 tokens, a coding agent's start | 1:10 to 1:50 min | 3:15 min |
| 206,523 tokens, the longest prompt so far | 8 to 13 min | 22:42 min (measured) |
| an answer of 500 tokens | 14 to 16 s | 15 s |

RustingStrata 1.9.0 on the GTX 1660 would read 16,000 tokens in about 45 s, if its 343-366 tok/s hold for a prompt that is new to it.

- **16 GB of RAM:** measured on the RTX 2060 only, where 3.9 to 4.9 GB of swap were in use. The GTX 1660 had 31 GiB; with 16 GB expect less.
- **Two names for one model** (`--like`) take turns and share its speed. **Two models at once** (`per-card`) also share the CPU and the RAM's bandwidth, so each is slower than alone; how much is not measured.
- Estimates for Strata and llama.cpp: [all speed tables](#speed-estimates-with-a-256k-window-toks) · [Muse details](muse.md#expected-speed).

## Where the time goes on a 6 GB card with 16 GB of RAM: the bottlenecks, in order

<a id="bottlenecks"></a>Qwen4 UD-IQ3_XXS with the 256K window on RustingStrata, for the two PCs it is planned for: **the laptop with the RTX 2060 and the server with the GTX 1660, each with 16 GB of RAM**
(the owner's word of 29 December 2026; the server's figures in the issues were measured with 31 GiB and do not carry over). Looked through on 29 December 2026: the reports of both
testers, the launcher, the tuner and the engine's source. **Nothing here was measured by us.** "Measured" means by the named person on their PC; the rest is calculated or read in the code.

| # | What holds it down | What is known | What removes it | State here |
|---|---|---|---|---|
| 1 | **16 GB of RAM, in both PCs.** About 12 GiB of the 17 GB file stay in RAM beside a 6 GB card; the system, containers or a desktop take 1 to 3 more. What does not fit is read from the SSD again: while it writes, and for the pieces of a prompt, of which one reads up to 11 GB at worst ([notes](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/rustingstrata_three_cards/04-input-speed.md)). The server's SSD is a SATA one, about 0.5 GB a second | The laptop (15.4 GiB): 4 to 5 GiB of swap in use while it tuned, the same setting measured twice differed by 6 to 8 %, and it read 218 to 416 tok/s; another RTX 2060, whose owner reports 31 GB of RAM, read 542 to 855 with a larger file at 128K ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45), [others](https://github.com/BenediktChlopik/bun-engine/issues/115)). The server with 16 GB: **not measured**; its 28-32 and 343-366 tok/s were with 31 GiB | A file that fits: UD-IQ2_S and GSQ-RCO IQ3_XXS have 14.0 instead of 17.2 GB, about 17 to 25 % more experts on the card and 2 to 3 GB less RAM (calculated, [notes](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/rustingstrata_three_cards/08-files-and-machine.md)); answers change a little. Or [one model on both PCs](two-pcs.md#qwen4-as-one-model-on-two-pcs): each keeps only the experts of its own layers, about 5 GB on the server and 9 GB on the laptop instead of 14 GB on each (calculated, never run on two PCs). And: less RAM for chats put aside, nothing else running on that PC | `start rusting` gives chats put aside what the model leaves (`--cache-ram`) and says in a line `ram     :` when it is short (new). The window is in 4 bits below 24 GB. `download UD-IQ2_S` and `cluster --rusting` are there. A GSQ-RCO IQ3_XXS file has a download since 29 December: [`download abliterated`](two-pcs.md#abliterated), SC117's abliterated one (15.5 GB); ISTA's own has none yet |
| 2 | **Reading new text.** A piece of a prompt needs most experts of every layer, and five in six are not on the card. They are copied to it for every piece, then the card computes | GTX 1660 with 31 GiB of RAM: 343-366 tok/s with RustingStrata 1.9.0 in pieces of 512 tokens, 154 with Strata ([measured](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)). RTX 2060 with 15.4 GiB and our patches: 218 in pieces of 512, after tuning 275, behind a long prompt 416 ([measured](results.md#rtx-2060-measured), with swap in use). A GTX 1660 SUPER with 16 GB of RAM: about 550 in pieces of 2048 ([measured](https://github.com/nicoloproietti/qwen4-gtx1660), with a 2-bit file) | Bigger pieces mean fewer rounds of copying, and with 16 GB fewer rounds of reading from the SSD: 512 → 2048 should give a GTX 1660 about 420 to 470 tok/s if the RAM holds the model (calculated, [notes](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/rustingstrata_three_cards/04-input-speed.md)). Long new prompts on a faster card: [the other PC](two-pcs.md#the-gaming-pc-helps-while-nobody-plays); an RTX 3060 read about 1,000 tok/s at 128K ([measured by its owner](https://github.com/RustingStudio/RustingStrata/pull/400)) | Pieces of up to 2048 tokens (GTX 16) or 4096 are the default, through our patch 16, **never run on a GTX 1660**. `rusting tune` now also tries the engine's own fixed pieces of 1024 and 2048, and with less than 24 GB of RAM it starts from the bigger pieces, not from 512 |
| 3 | **Reading known text again:** after a restart, after another model, when the RAM had no room for the chat, or when the program changed its chat | 30,000 tokens take 1.5 to 3 minutes again (calculated from the speeds above). A day of a coding agent on the server (Strata, 31 GiB): 79 % of the time was reading, a third of that for chats that came back changed and a fifth for requests ended early ([measured](results.md#gtx-1660-server-day)) | [`--shelf`](long-chats.md#chats-on-the-ssd): about a second from the SSD (calculated) | Off unless asked; compiled, never run. A full `rusting tune` now tries it at its end |
| 4 | **Writing: experts on the CPU.** Every token needs a few experts of each layer; those that are not on the card are computed by the CPU from RAM | On the GTX 1660 SUPER above: pieces of 2048 instead of 4096 leave more room on the card and wrote 53 instead of 47 tok/s; experts changing places four times as often +3 %; `--tail-skip 6` +8 %, where answers change. The engine built for every CPU with AVX2 wrote 22 % faster there than built for its own CPU (an i5-10400) | all of these | Tried by `rusting tune`; the second build after `bin/bun-engine rusting build --any-cpu` (new) |
| 5 | **Writing: the card itself** | One MTP draft: +7 to +16 % on a GTX 1660 SUPER, 0 to 9 % on gredo11dev's GTX 1660. On the RTX 2060, `mtp 1` wrote 40.2 against 35.4 tok/s for the tuned settings, in a 16K window ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | drafts | One draft is the default below 24 GB of video memory; `rusting tune` tries none, two, three and the other kinds |
| 6 | **Long chats.** The search of the window takes longer the longer the chat is | RTX 3060: reading 781 → 950 tok/s at 128K when only the chosen cells are loaded ([measured upstream](https://github.com/RustingStudio/RustingStrata/pull/377)). GTX 1660: not measured | `STRATA_CUDA_QSA_GATHER`, `STRATA_QSA_PAR=1` | Set by itself above 8 GB; `rusting tune` tries both behind 22,500 and behind 120,000 tokens. **Fixed on 29 December:** a setting tried behind the shorter prompt was skipped behind the longer one |
| 7 | **Several users.** A long prompt holds up everybody else | With 8 chats a short message waited 25.3 s behind a long prompt (RTX 2060, [#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | `STRATA_QUEUE=1` puts short messages first (patch 19); in that run it brought no gain, because the engine did not look at new messages while it read. [Patch 50](quiet-hours.md#quiet-times) does, and the switch is on by itself with several users | Tried at the end of `rusting tune` |
| 8 | **Tuning itself** | 105 starts in 4 hours 7 minutes on the RTX 2060: 2.4 minutes a start, because each loads the model again ([#34](https://github.com/BenediktChlopik/bun-engine/issues/34)). About 95 of them changed nothing | fewer starts, and a result before the end | [Changed on 29 December](rustingstrata.md): about 75 starts, the settings for one chat after 57, every gain written at once, `--minutes N` |

**Not a bottleneck:** the engine keeps its compiled kernels on the disk (`~/.cache/rusting_strata`), so a start does not compile them again. The pauses of 30 seconds while a prompt was read
([#43](https://github.com/BenediktChlopik/bun-engine/issues/43)) were the display, not the engine: a piece is reported when it is done.

**Looked at and left out:**

- Thinning out a prompt before it is read was 1.8 times as fast on a similar 35B model, but needs a helper model of about 3 GB, which does not fit beside Qwen4 on 6 GB. Fewer experts for the
  tokens of a prompt brought about 14 % in its paper.
- **JEPA.** It learns features of pictures and videos; here time goes into reading prompts and into experts. We found no way in which it brings tok/s ([report, German](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/JEPA%20Nutzen%20f%C3%BCr%20bun%20engine.md)). What it can
  do is in the [JEPA document](jepa.md).
- Keeping the model loaded between the tries of `tune`: the engine reads its about 200 settings when it starts, and a process that holds a card cannot be copied.

**What is not built or tried yet:** [#95](https://github.com/BenediktChlopik/bun-engine/issues/95).

## Estimates for one RTX 3060

On one RTX 3060 12 GB. All estimates, nothing measured, and none for the standard engine RustingStrata ([what is known about it](#pool-speed)). The Qwen4 figures assume enough RAM; with 16 GB expect less.

| Model | Chat tok/s | Code tok/s |
|---|---:|---:|
| **Qwen4-35B-A3B**, UD-IQ3_XXS, Strata, 256K window | **54-77** | **67-96** |
| **Muse Glimmer 30B**, llama.cpp (`--llama`), ternary hybrid, 16K window, no drafting | **22-23** | **22-23** |
| Muse Glimmer 30B, pure ternary, same | ~34 | ~34 |

Different file format and window: not a fair model comparison. Muse files (ternary by HCHs):

| File | Get it | Size | Answers |
|---|---|---:|---|
| **Hybrid** (default) | `download muse` | 11.7 GB | worse than 4-bit |
| Pure ternary | `download muse-ternary` | 8.8 GB | [much worse](muse.md#the-model-files) |
| 3 bit, IQ3_XXS (one 12 GB card) | `download muse-iq3` | 11.1 GB | worse than 4-bit |

**One RTX 3060:** the 3-bit file fits the card whole. [0xVirlx measured](muse.md#one-rtx-3060-alone) 21 tok/s with it, and 146-202 tok/s
when the model rewrites code (greedy; drafting from repeated text, on by default for one user). Not measured with our build.
By llama.cpp's memory estimate even [256K fits](muse.md#one-rtx-3060-and-iq3_xxs-what-fits), if no other program uses the card.

[All speed tables](#speed-estimates-with-a-256k-window-toks) · [Muse details](muse.md#expected-speed)

## Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.** UD-IQ3_XXS (3-bit). They assume enough RAM for the experts: with the 16 GB of the target PC, expect Qwen4 to be slower.

**Strata, no FPGA**

| GPU | New chat | Code | Window full | Code, full | Measured since |
|---|---:|---:|---:|---:|---|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** | 48-69 | 60-86 | — |
| RTX 3060 12 GB alone | 54-77 | 67-96 | 47-67 | 58-83 | — |
| RTX 2060 | 43-62 | 54-77 | 39-55 | 48-69 | with RustingStrata, 15.4 GB of RAM: 36, code 34 |
| GTX 1660 | 34-48 | 42-60 | 30-43 | 37-54 | with Strata, 31 GiB of RAM: 33-34, also in long chats |

- **The estimates are too high:** the measured cards are at their lower end (GTX 1660) or below it (RTX 2060, another engine and little RAM). Read the other two rows the same way.
- A laptop RTX 3060 (6 GB, about as fast as a 2060) reached 54-75
  ([report](https://github.com/niko1221/strata/issues/9394)). `benchmarks/estimate_strata.py` prints the calculation.
- A full 256K window costs about 13 %: only the last 32K tokens stay on the card, and only part of the window is read per word.
  `strata tune` tries the speed switches; `--kv q4_0` halves the window's memory and changes answers a little.

**llama.cpp** (needed for boards in the same chat) on both cards: about 37-47 tok/s without boards, 45-57 with them (never run on real boards).
All llama.cpp and AitherZeal tables: [the plan](#speed-details).

These tables are about output. **Input** is only measured, not estimated: [speed summary](#speed-summary-current-estimates).

- Code is faster only with `--mtp` (1.93 instead of 1.74 accepted tokens per step). All other rows are the same for code.
- **†** Needs our patch; never run. The FPGA paths are tested only in simulation. A 4th board does not help UD-IQ3.
- A long prompt takes a while (213K tokens: about 14 minutes on a 6 GB card, Bantam); later turns reuse it.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

**Muse Glimmer 1.5 30B** (ternary files, llama.cpp, 16K window, no drafting, chat and code alike; the boards cannot take these files)

| GPU | Hybrid | Pure ternary |
|---|---:|---:|
| **RTX 3060 12 GB** | **22-23** | **~34** |
| RTX 3060 + GTX 1660 or RTX 2060 | ~25 | ~34 |
| RTX 2060 + GTX 1660 | 9-12 | ~23 |
| RTX 2060 | 3-6 | 6-10 |
| GTX 1660 | 3-5 | 5-9 |

With an RTX 3060 and an RTX 2060 the better **Q4_K** file (`download muse-q4k`) fits the two cards: about 18 tok/s.
One to four boards change none of the Strata and ternary figures (with both of RTX 2060 + GTX 1660: Strata 55-79 chat and 69-98 code, Muse 9-12
and ~23). A new FPGA core (not finished) with 4 boards: 56-73 chat, 112-146 code.

## GPU unlock: what can be checked without it

<a id="gpu-unlock"></a>The plan is [issue #125](https://github.com/BenediktChlopik/bun-engine/issues/125): a foreign program (nv-uefi-unlocker) lifts locks of the card before the driver
starts. bun-engine does not contain, fetch or run it, and whether to use it is the owner's decision. Two commands only read and measure, to tell whether asking is worth it:

```
python3 benchmarks/unlock_gain.py cards       # name, PCI device ID and VBIOS of every card, and what the issue's table says about it
python3 benchmarks/unlock_gain.py measure     # RTX 20 or RTX 3060; stop a running server first
```

The same as `bin/bun-engine unlock cards | measure`; `unlock report` shows what it and the night's `UNLOCK-READ` wrote. The web page has no button for it: the night shift runs it.

- `measure` starts RustingStrata twice: once with `STRATA_KPROF=1` (the card's time by kernel), once without (the time that reading a prompt of about 8,000 tokens takes). It
  prints the share of the read that goes to FP16 products on the tensor cores, to other kernels and to everything outside the kernels (copies from RAM and SSD, CPU, waiting),
  and writes `runs/unlock/report.md`. The engine's warm-up of 512 tokens is counted with the kernels, so their shares and the bound err high. The starts are ordinary ones
  (a running night shift gives way), without the updates that come by themselves.
- **On an RTX 20 it also starts a third time with `STRATA_TURING_I8=1`** (patch 06, the read in int8) and prints a `lever` line: the FP16-tensor kernel time by default against with
  patch 06, where it falls away. So the nightly `UNLOCK-READ` measures, on the real card, that patch 06 removes the very work the unlock would speed up — no unlock needed. The
  3060 reads int8 already, so it gets no third start.
- **The bound is computed, not measured:** it takes those kernels as faster by a figure others measured (RTX 2060: 1.51, FP16 26.1 → 39.5 TFLOPS; RTX 3060: 1.80, BF16, issue 238;
  `--factor` for another) and sets the result against the 8 % by which runs on the RTX 2060 differed (`--noise`; the RTX 3060's own noise is not measured, so 8 % stands there too).
  It is about the tensor cores only: switched-off blocks that come back (TPCs, a GPC) would speed other kernels too, and writing is not looked at.
- **On an RTX 3060 most of the reading is int8** (the quantized experts run as `gemmi_*`, which the unlock does not touch), so the FP16/BF16 share it prints is usually small and
  the bound low — which is the honest answer that the unlock buys our Qwen4 path little there. The figure is higher for FP16/BF16 work such as image generation (not what this measures).
- Options of `rusting run` go behind `--`. With `STRATA_TURING_I8=1` set in the environment (patch 06: the matrix products of a prompt in int8) it shows how much FP16 is left then. Others put int8 at about 2x even a fully unlocked FP16 path ([#125](https://github.com/BenediktChlopik/bun-engine/issues/125)), so on an RTX 20 patch 06 is usually the better lever than asking about the unlock; `measure` says so in a `lever` line. Two research rounds with the findings are in the issue.
- Clock and memory clock without any unlock: set them with a tool of your own (for example LACT) and compare `bin/bun-engine measure rusting --only =plain` before and after.
  bun-engine changes no clock.

The [night shift](quiet-hours.md#tests-that-need-a-graphics-card) runs both by itself, as the tests `UNLOCK-CARDS` and `UNLOCK-READ` of `cardtest`; their report is then in
`runs/cardtest`. It is switched off with the rest of the night: `bin/bun-engine nightshift off`.

**Neither command has run on a real card**, and no figure of the unlock is ours.

## Speed details

**llama.cpp** (needed for boards in the same chat). New chat / window nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **2060 + 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| 2060 + 1660, newer engine | 35-39 / 28-31 | - |
| 2060 + 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| RTX 3060 12 GB alone | not estimated (Strata: 54-77, [estimates](#speed-estimates-with-a-256k-window-toks)) | not estimated |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 23-25 / 20-22 |
| ↳ writing code, `--mtp` ‡ | 23-24 / 20-22 | 1: 25-27 / 22-24, 3: 26-28 / 23-25 |

‡ Estimate with drafting for code (1.93 tokens a step, a step costs 1.45 times as much); with boards, the same gain as without
(1.12-1.15 times) is assumed. Nobody has measured it.

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / 1660 SUPER | 30-34 / 24-27 | 29-33 / 24-27 | 30-34 / 24-28 |
| RTX 3060 12 GB alone | not estimated | not estimated | not estimated |
| GTX 1660 | 26-30 / 22-25 | 25-28 / 21-24 | 26-29 / 22-24 |
| None, the whole CPU helps (i7-5820K to 1.3 x as fast) | 21-25 | 24-28 | 27-30 |

One board is as fast as two with a GPU, because the CPU computes four of the eight experts meanwhile. Without a GPU, 2 and 3 boards are slower than stated here before
([why](multicard.md#speed-estimate)).

<details>
<summary>Measured by others</summary>

| One card | Model | Window | tok/s |
|---|---|---|---:|
| GTX 1660 SUPER, ik_llama.cpp, 92 % of misses on CPU | UD-IQ4_XS | short | 41.8 |
| the same, all misses uploaded | UD-IQ4_XS | short | 29.2 |
| GTX 1060 6 GB, patched llama.cpp, DFlash2 | not stated | 256K, short chat | 35-38 |
| 6 GB card, Bantam | UD-IQ2_XXS | 256K, 213K filled | 24.6 |
| 6 GB card, Bantam | UD-IQ2_M | 256K, 213K filled | 21.9 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |
| i7-5820K + 1 FPGA, no GPU | AitherZeal | 128K | 20.4 |

Sources: [qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab), [qwen4-6gb](https://github.com/cloudwithax/qwen4-6gb),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [TritFabric reports](https://github.com/BenediktChlopik/bun-engine/tree/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports).
How the llama.cpp estimates are calculated: `benchmarks/estimate_tps.py`.

</details>
