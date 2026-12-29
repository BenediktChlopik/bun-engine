# Speed: figures, estimates, bottlenecks

## Speed summary (current estimates)

<a id="pool-speed"></a>**Output** is what the model writes, **input** how fast it reads a prompt that is new to it. — means that nobody has measured or estimated it. In the pool a model is as fast as alone; the pool itself has not been measured.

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

- **16 GB of RAM:** measured on the RTX 2060 only, where 3.9 to 4.9 GB of swap were in use. The GTX 1660 had 31 GiB; with 16 GB expect less.
- **Two names for one model** (`--like`) take turns and share its speed. **Two models at once** (`per-card`) also share the CPU and the RAM's bandwidth, so each is slower than alone; how much is not measured.
- Estimates for Strata and llama.cpp: [all speed tables](#speed-estimates-with-a-256k-window-toks) · [Muse details](muse.md#expected-speed).

## Where the time goes on a 6 GB card with 16 GB of RAM: the bottlenecks, in order

<a id="bottlenecks"></a>Qwen4 UD-IQ3_XXS with the 256K window on RustingStrata, for the two PCs it is planned for: **the laptop with the RTX 2060 and the server with the GTX 1660, each with 16 GB of RAM**
(the owner's word of 29 December 2026; the server's figures in the issues were measured with 31 GiB and do not carry over). Looked through on 29 December 2026: the reports of both
testers, the launcher, the tuner and the engine's source. **Nothing here was measured by us.** "Measured" means by the named person on their PC; the rest is calculated or read in the code.

| # | What holds it down | What is known | What removes it | State here |
|---|---|---|---|---|
| 1 | **16 GB of RAM, in both PCs.** About 12 GiB of the 17 GB file stay in RAM beside a 6 GB card; the system, containers or a desktop take 1 to 3 more. What does not fit is read from the SSD again: while it writes, and for the pieces of a prompt, of which one reads up to 11 GB at worst ([notes](../research_notes/rustingstrata_three_cards/04-input-speed.md)). The server's SSD is a SATA one, about 0.5 GB a second | The laptop (15.4 GiB): 4 to 5 GiB of swap in use while it tuned, the same setting measured twice differed by 6 to 8 %, and it read 218 to 416 tok/s; another RTX 2060, whose owner reports 31 GB of RAM, read 542 to 855 with a larger file at 128K ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45), [others](rusting-research.md#faster-on-a-gtx-1660-or-rtx-2060-what-others-found)). The server with 16 GB: **not measured**; its 28-32 and 343-366 tok/s were with 31 GiB | A file that fits: UD-IQ2_S and GSQ-RCO IQ3_XXS have 14.0 instead of 17.2 GB, about 17 to 25 % more experts on the card and 2 to 3 GB less RAM (calculated, [notes](../research_notes/rustingstrata_three_cards/08-files-and-machine.md)); answers change a little. Or [one model on both PCs](two-pcs.md#qwen4-as-one-model-on-two-pcs): each keeps only the experts of its own layers, about 5 GB on the server and 9 GB on the laptop instead of 14 GB on each (calculated, never run on two PCs). And: less RAM for chats put aside, nothing else running on that PC | `start rusting` gives chats put aside what the model leaves (`--cache-ram`) and says in a line `ram     :` when it is short (new). The window is in 4 bits below 24 GB. `download UD-IQ2_S` and `cluster --rusting` are there. A GSQ-RCO IQ3_XXS file has a download since 29 December: [`download abliterated`](two-pcs.md#abliterated), SC117's abliterated one (15.5 GB); ISTA's own has none yet |
| 2 | **Reading new text.** A piece of a prompt needs most experts of every layer, and five in six are not on the card. They are copied to it for every piece, then the card computes | GTX 1660 with 31 GiB of RAM: 343-366 tok/s with RustingStrata 1.9.0 in pieces of 512 tokens, 154 with Strata ([measured](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)). RTX 2060 with 15.4 GiB and our patches: 218 in pieces of 512, after tuning 275, behind a long prompt 416 ([measured](results.md#rtx-2060-measured), with swap in use). A GTX 1660 SUPER with 16 GB of RAM: about 550 in pieces of 2048 ([measured](https://github.com/nicoloproietti/qwen4-gtx1660), with a 2-bit file) | Bigger pieces mean fewer rounds of copying, and with 16 GB fewer rounds of reading from the SSD: 512 → 2048 should give a GTX 1660 about 420 to 470 tok/s if the RAM holds the model (calculated, [notes](../research_notes/rustingstrata_three_cards/04-input-speed.md)). Long new prompts on a faster card: [the other PC](two-pcs.md#the-gaming-pc-helps-while-nobody-plays); an RTX 3060 read about 1,000 tok/s at 128K ([measured by its owner](https://github.com/RustingStudio/RustingStrata/pull/400)) | Pieces of up to 2048 tokens (GTX 16) or 4096 are the default, through our patch 16, **never run on a GTX 1660**. `rusting tune` now also tries the engine's own fixed pieces of 1024 and 2048, and with less than 24 GB of RAM it starts from the bigger pieces, not from 512 |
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
- **JEPA.** It learns features of pictures and videos; here time goes into reading prompts and into experts. We found no way in which it brings tok/s ([report, German](<../reports/JEPA Nutzen für bun engine.md>)). What it can
  do is in the [plan, item 0](plan.md#0-knowledge-handoff-jepa-embeddings--a2a-for-robotics-and-vla).
- Keeping the model loaded between the tries of `tune`: the engine reads its about 200 settings when it starts, and a process that holds a card cannot be copied.

**Still open, by what it could bring:**

Ten more, found in our code and settings on 29 December, ranked, with places in the code and how to test them: [report, in German](<../reports/Neue Optimierungen für bun engine.md>). **Built the same day, never run on a real card:** patch 49
(the SSD is asked early for the right experts, side requests leave the RAM before a long chat; a fixed set of experts in RAM and expert counts per token only as tries of `rusting tune`), a
[tuner](rustingstrata.md) that measures reading after a warm-up prompt and leaves the engine's learned list of experts alone, a note at `start` when `start-tuned.sh` is older than the patches,
and a RAM plan that counts a full window and a container's limit. Whether the SSD is read during a prompt at all on 16 GB is still not measured: `vmstat 1` beside `bin/bun-engine bench rusting --fill 60000`, column `bi`.

1. The first run of [`cluster --rusting`](two-pcs.md#qwen4-as-one-model-on-two-pcs) on the two PCs, with UD-IQ3_XXS or with the [abliterated GSQ-RCO IQ3_XXS](two-pcs.md#abliterated) (15.5 GB, built on 29 December, never run). With 16 GB in
   both PCs this is the first thing to try. A download for ISTA's own GSQ-RCO IQ3_XXS, the same size without the changed weights, is still missing.
2. A fixed set of the most used experts in RAM where the file does not fit: PolyStrata wrote 8 to 48 % faster with it at a limit of 12 GB ([notes](../research_notes/rustingstrata_three_cards/02-gtx1660-rtx2060.md)). And reading what is
   not in RAM past the file cache: +24 to +67 % reading in llama.cpp where the experts are 1.4 times the RAM or more, nothing at 1.13 times ([notes](../research_notes/rustingstrata_three_cards/04-input-speed.md)).
3. A long new prompt read on the other PC's faster card, and its state sent over: about 0.4 GB for 30,000 tokens.
4. While the model writes, a very small predictor names the experts of the next layers, only so that the SSD starts reading them earlier. [Edge0](https://arxiv.org/abs/2609.18063) went from 1.8 to 3.3 tok/s on a MacBook with 16 GB, but there the
   guess replaces the model's own choice and changes the text; as a mere hint it would not. It helps only while the SSD is waited for: [WiSP](https://arxiv.org/abs/2606.21868) loaded experts ahead over PCIe on an RTX 3090 and got 38 to 60 % slower. Not built.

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

<a id="hardware-load"></a>
## Is the hardware always fully used?

**No.** For Qwen4 on RustingStrata with a GTX 1660 or RTX 2060 and 16 GB of RAM, analysed on 29 December: from the engine's source, a simulated plan of the video memory and gredo11dev's numbers.
**Nothing here ran on a card of ours.** What could be changed is changed (below); one limit stays. What makes it slow, part by part: [where the time goes](#bottlenecks). [Where and when something is still free](#free-resources).

| While | The card | The CPU (8 cores, 16 threads) |
|---|---|---|
| one chat writes | computes, then waits for the CPU, in each of the 40 layers | 8 threads compute the experts that are not on the card, then wait for the card |
| a prompt is read | computes or takes in experts the whole time (probably the copying sets the pace, [calculated](#free-resources)) | **was almost idle:** it only copied experts to the card. Now it computes a part of them |
| nobody asks | idle | idle |

- **One chat cannot load the PC** (read in the source). A token passes 40 layers one after the other, and in each the card and the CPU take turns. How much that leaves unused is not known. Until 29 December this page said that one chat uses about 28 % of an RTX 2060 PC; that was wrong,
  because [the 129 tok/s of eight chats are not a total](results.md#chats-added-up). On other PCs several chats wrote only 1.0 to 1.3 times as much as one after the other, so one chat uses about 75 to 100 % of what a PC can write.
- **`nvidia-smi` and `htop` show about 100 % all the same** (read in the source, not measured). While the card waits for the CPU, its kernel asks for a flag in a loop, and the CPU threads do the same while
  they wait for the card. Waiting looks like work there. What tells more: the tok/s of one chat against several at once, which `rusting tune` measures at its end, the watts in `nvidia-smi`, and since 29 December the engine's own
  clock: it counts the seconds in which the CPU really computed experts ([patch 41](../RUSTING_PATCHES.md), after `bin/bun-engine rusting build`), and `rusting load` prints them as "CPU work".
- **Video memory of a GTX 1660 at 256K** (simulated with the real model's shapes; 250 MB held by other programs, window in 4 bits in RAM): at most 5,321 of 5,894 MB are taken. At rest 574 MB are free: the
  512 MB that the engine keeps as a margin (`--vram-margin`) and 62 MB. On the card are 2,125 MB of weights that every token needs and 1,722 of the 10,496 experts (2,291 MB). `rusting tune` tries a
  margin of 256 MB, about 190 more experts; the start keeps 512, because a long prompt must not run out of memory.
- **CPU threads:** the engine computes with the 8 cores, not the 16 threads. Its author: the experts' work is bound by the speed of the RAM, so the second thread of a core does not help. `rusting tune` tries 16 and 7.
- **RAM and SSD:** full by design. The experts alone take about 14 GB, so with 16 GB of RAM a part of them comes from the SSD ([row 3 above](#bottlenecks)).
- **A second card in the same PC was idle:** `start qwen` took one card.

**Changed on 29 December** (in `scripts/launchers/rusting.py` and its part `rusting_options.py`, no new patch; checked without a card only):

| What idled | Now | The old way |
|---|---|---|
| the CPU while a prompt is read | it computes a part of the experts that are not on the card (the engine's own `--prefill-cpu`). The engine moves that part layer by layer until CPU and card need the same time, so neither waits for long | `--no-prefill-cpu` |
| a second free card (4 GB or more, below 24 GB, less than 1 GB in use) | [joins by itself](rustingstrata.md#rusting-two-cards), for one chat: one model on both, 5,618 instead of 1,706 experts in video memory (simulated) | `--gpu N` |

- **Answers can differ a little with the CPU's help,** also between two runs: the CPU rounds an expert differently from the card (it does so for every token that is written, too), and how many it takes
  follows the clock. `rusting check` therefore compares without it.
- **Measured once, on gredo11dev's RTX 2060** ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [single tries](results.md#rtx-2060-measured); one start each, with swap in use, before it was the start's setting): with the CPU's help a prompt of 22,500 tokens was read at
  488 instead of 416 tok/s, and the answer behind it written as fast (31.1 against 30.8). The short figures of that start were lower (reading 212 against 275, writing 29.4 against 36.0), which can be that laptop's jumps.
  A margin of 256 MB wrote 29.7 against 35.7 tok/s in its one start, so the start keeps 512.
- **`rusting tune` measures both** and keeps what is faster: prompts without the CPU, and each card alone against both. How much either brings on a GTX 1660 is not known. The engine's own benchmark commands use `--prefill-cpu`,
  there with the whole model in RAM (`--arena`), which 16 GB do not allow: here the CPU reads its experts from the file cache or the SSD, as it does while writing.
- On the simulated card (a tiny model with random weights) a short chat of two turns with the start's settings wrote the same tokens with and without the CPU's help, once with all experts on
  the card and once with 15 % of them. On two simulated cards with every expert on the CPU the same chat wrote these tokens too, with the CPU's help. That shows that it runs with our
  switches, not how fast it is.

**See it on your PC** (a minute or two, changes nothing; tried with a stand-in server only):

```bash
bin/bun-engine start qwen && bin/bun-engine rusting load      # reads a new prompt of 4,000 tokens, writes 200: card (watts, memory), CPU, SSD, experts on the card, and "CPU work": the share of the time the CPU really computed
bin/bun-engine stop && bin/bun-engine start qwen --users 4 && bin/bun-engine rusting load   # also four chats at once: one chat's share of what the PC can write
```

**What stays:** card and CPU take turns while one chat writes. Ways to use a part of the rest: several chats at once ([`start qwen --users 4`](rusting-research.md#several-users-on-one-card), up to a third more on other PCs), one model on each card
(`pool mode per-card`), and the MTP draft that is on anyway (40.2 against 35.9 tok/s on that RTX 2060, at a 16K window).

<a id="free-resources"></a>
## Where and when are resources still free?

Analysed on 29 December 2026 from gredo11dev's [raw logs](../logs/2026-12-29/INDEX.md) and a simulated plan of the video memory. **Nothing here was measured by us.** The GTX 1660 figures are from Strata and 31 GiB of RAM, not from RustingStrata and 16 GB.

**In short:** most is free while nobody asks, then while a single chat writes. Little is free while a long prompt is read. Video memory is full, and so is the RAM with 16 GB.

| When | Free | How much | Taken | What uses it |
|---|---|---|---|---|
| **Nobody asks** | everything | GTX 1660, a coding agent's day: **about 14 of 21.6 hours** (measured) | nothing | [`night` and `later`](quiet-hours.md): `rusting tune` in slices, and tasks for the model; [a second task for the model](pools.md#two-qwen4-talk-with-each-other) |
| **Short pauses of an agent** (a tool runs, you type) | everything | the same day: 200 pauses below 30 minutes, **1.6 hours** together (measured) | nothing | [`rusting ahead`](rusting-research.md#early-exit-router-reading-ahead-what-works-without-training) reads a tool's result early; [reading behind the answer](long-chats.md#dropped-thinking) is on by itself |
| **One chat writes** | card, CPU, RAM speed, PCIe, in turns | Up to a quarter of what several chats write together (measured by others on an RTX 3060). GTX 1660: about 1.8 GB/s from RAM and 2.7 GB/s over PCIe are needed (calculated), a fraction of what both can do | nothing for long: card and CPU wait for each other | [`--users 4`](rusting-research.md#several-users-on-one-card), drafts |
| **A long prompt is read** | the card's computing | RTX 2060: about **42 %** of the time in pieces of 1,024 tokens, 15 % in pieces of 4,096 (calculated) | PCIe, about 11 GB/s | bigger pieces (4,096 is the RTX 2060's start setting now, 2,048 the GTX 1660's); [the CPU helps](#hardware-load) |
| **Always** | video memory | 568 MB at rest, 512 of them the margin on purpose (simulated) | 90 % | hardly anything: a window of 32K instead of 256K makes room for 79 more experts, 1,826 instead of 1,747 |
| **Always, 16 GB of RAM** | RAM: none | the laptop had 3.9 to 4.9 GiB in swap (measured) | full | the only way to more is [the second PC](two-pcs.md#qwen4-as-one-model-on-two-pcs) |
| **Always, 31 GiB of RAM** | RAM | 10 GB or more beside the model file of 17 GB (calculated) | the file | more chats put aside, so fewer are read again |
| **Two PCs as one model, one chat** | about a third of both cards | 42 of 66 tok/s (calculated) | | two chats or more |

**What costs the most time is not idle hardware but reading twice.** In the same log the server worked 8.1 hours, 77 % of it reading:

- **74 minutes** went into prompts whose program had already hung up. RustingStrata [stops there](long-chats.md#a-program-hangs-up) since patch 39.
- **2.1 hours** went into long reads of chats that were partly known. [`--shelf 8`](long-chats.md#chats-on-the-ssd) keeps chats on the SSD, but does not help where a program rewrites the start of its chat.
- 40 requests stood in line for 72 minutes in all, because one was read at a time.

**What to try first, by what it could bring:**

1. **An agent alone:** `start rusting --shelf 8` and `rusting ahead`. They aim at the reading, the largest part.
2. **Several tasks or people:** `start qwen --users 4`. On an RTX 3060 four chats wrote 1.2 to 1.3 times as much as one after the other (others); for 6 GB nobody has a figure. Each chat is slower then: 18 and 16 tok/s with four and eight on the RTX 2060. A short message waited 20 to 30 seconds behind a long prompt; [patch 50](quiet-hours.md#quiet-times) removes the cause (never run on a card).
3. **Long new prompts on the RTX 2060:** pieces of 4,096 tokens read 605 instead of 416 tok/s, and in that one start wrote 27.9 instead of 30.8 behind the prompt. Even bigger ones bring little: about 655 at 8,192, never more than about 710 (calculated).
4. **Not worth it:** a smaller margin of video memory (29.7 instead of 35.7 tok/s in its one start), 16 CPU threads (29.6), a smaller window for the sake of more experts.

<a id="free-cluster"></a>
### The whole cluster: laptop, server and gaming PC

Analysed on 29 December 2026 from the logs of the two PCs that have one. **Not measured by us, and not at the same time:** the two logs are from different days and engines. The gaming PC (RTX 3060) has no log with Qwen4, so nothing is known about it.

| PC | Log | Free | Working |
|---|---|---:|---:|
| Laptop, RTX 2060 | 23.2 h, 518 requests, llama.cpp with another file of Qwen4 | **13.7 h (59 %)** | 9.5 h |
| Server, GTX 1660 | 21.6 h, 325 requests, Strata | **14.4 h (66 %)** | 7.2 h |
| Gaming PC, RTX 3060 | none | unknown | unknown |
| both logs together | 44.8 h | **28.0 h (63 %)** | 16.7 h |

- **Both days' work would fill about a quarter of three PCs** (16.7 of 72 hours a day, calculated at the speeds of the logs).
- **One chat uses one PC.** The others stand still meanwhile, so 53 to 74 % of what the three PCs could write is unused ([estimated](plan.md#cluster-estimates)). [One model on two PCs](two-pcs.md#qwen4-as-one-model-on-two-pcs) also leaves about a third of both cards free (calculated).
- **Free and waiting at once:** on the server 40 requests stood in line for 72 minutes. Replayed with a second PC of the same speed, nobody waits. The replay does not count that a chat has to be read anew when it changes the PC.
  The agent there sends its tasks to a fixed PC (`fast` to the laptop, `deep` to the server), so one can wait while the other is free.
- **Work for nothing:** the laptop spent 2.3 of its 9.5 hours on 86 requests that the program broke off, half of it reading; the server 74 minutes on 13. Together about a fifth of the working time.
- **Always full:** the video memory of all cards, and the RAM of a PC with 16 GB.

**What uses it, by what it could bring:**

1. **One address for all PCs:** [the pool with the name `all`](two-pcs.md#rusting-three-pcs) gives a request to a free PC. The programs have to ask the pool, not one PC. Never run with three PCs.
2. **Several tasks at once** instead of one long chat: only they use more than one PC.
3. **The night:** [`night`](quiet-hours.md) tunes each PC by itself. [`later`](quiet-hours.md#tasks-for-later-the-model-works-while-you-do-not) does one task after the other and so uses one PC; nothing yet spreads such tasks over several.

**Measure it for real,** on each PC with its server running: `bin/bun-engine rusting load`, and after a day `bin/bun-engine logs --day` (Strata and RustingStrata; it does not read llama.cpp's log).

## How this was counted

- **The day:** `logs/2026-12-29/tower/docker-bun-qwen4.log`, 27 December 22:43 to 28 December 20:22, 325 requests. It covers more than [`run.log`](results.md#gtx-1660-server-day), so its figures differ a little. The engine worked 34 to 37 % of that
  time; the range comes from 85 minutes of requests whose end has no time in the log. Four pauses of more than 30 minutes make up 12.8 hours, among them the night. Reading, writing and hung-up programs: `bin/bun-engine logs --day` on that file.
- **One chat against several:** measured by others, [collected here](../research_notes/rustingstrata_three_cards/06-several-users.md). The 129.1 tok/s of the RTX 2060 [are not a total](results.md#chats-added-up).
- **RAM and PCIe while writing:** a token needs 8 experts in each of 40 layers, about 1.33 MB each. In the median request 68.8 % of them were on the card, 18.6 % came over PCIe and the rest, about 40, was computed by the CPU; at 34 tok/s.
- **Reading:** a prompt of 22,500 tokens at 416 tok/s in pieces of up to 1,024 and at 605 in pieces of up to 4,096 means 1.03 seconds for each piece, whatever its size, and 1.4 ms for each token. For pieces of 512 that gives 1.74 seconds;
  1.84 were measured. The fixed second fits what must be copied: the experts that are not on the card are about 11.4 GB, so 11 GB/s, about what PCIe 3.0 x16 does. Each speed is one start on a laptop whose runs differ by 6 to 8 %.
- **Video memory:** the plan of the engine with patches 01 to 48 for a GTX 1660, 4-bit window, one draft, pieces of up to 1,024, on a simulated card.
- **The cluster:** the laptop from `logs/2026-12-29/home/qwen4-server.log`, which counts milliseconds from its start and names no date: working is from "processing task" to "stop processing", one request at a time. Of its pauses two took 8.6 hours,
  95 between 30 seconds and 30 minutes 4.8 hours. The server as above. The replay takes the 37 requests that waited and were answered, with the times of the log; with one PC it gives 77 minutes instead of the 72 that the server wrote.
- **Missing:** the watts and the CPU's working time on a real card. `bin/bun-engine rusting load` shows both.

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
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [TritFabric reports](../reports/).
How the llama.cpp estimates are calculated: `benchmarks/estimate_tps.py`.

</details>
