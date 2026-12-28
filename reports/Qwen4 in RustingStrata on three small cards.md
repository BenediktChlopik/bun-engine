# One setting lifts Qwen4 on the RTX 3060; RAM limits the 6 GB cards

28 December 2026. Uses RustingStrata by Vasyl Trefilov. Notes of the ten agents: [research_notes/rustingstrata_three_cards](../research_notes/rustingstrata_three_cards/).

On an RTX 3060 one setting brings the most: keep the 256K window in 8 bits instead of 16. That took one owner from 52 to 72-73 tok/s ([source](https://github.com/nzxl101/RustingStrata/tree/rtx3060-12gb-qwen4-35b)). Our launcher now starts this card that way. For prompts beyond 64K a second switch read 22 % faster on the same card ([source](https://github.com/RustingStudio/RustingStrata/pull/377)).

The GTX 1660 and the RTX 2060 already start with most of what helps. With 16 GB of RAM their next step is a window in 4 bits, because the PC’s memory runs out before the card’s. Several users should wait in line on these two cards, while the RTX 3060 can answer four at once. 256K stays the sensible window on all three.

**Nobody has published these steps for our file (UD-IQ3_XXS) with RustingStrata 1.9.1, so measure each one.** The model is Qwen4-35B-A3B, and each PC has 16 GB of RAM.

## Start each card like this

|  | GTX 1660, 6 GB | RTX 2060, 6 GB | RTX 3060, 12 GB |
| --- | --- | --- | --- |
| Window of 256K | 4 bits, in RAM | 4 bits, in RAM | 8 bits, on the card |
| Drafted tokens per step | 1 | 1 | 1, then try 2 |
| Tokens of a prompt read at once | 2,048 | 4,096 | 4,096 |
| `STRATA_CUDA_QSA_GATHER=65536` for long prompts | try it, small gain likely | try it, never measured | yes, +22 % at 128K |
| Users at once | 1, the others wait | 1, the others wait | 4, with 64K each |
| Time to read a full window | about 20 minutes (estimate) | not measured | about 5 minutes (similar file) |

```bash
bin/bun-engine start rusting                             # one user: sets the table for the card it finds
bin/bun-engine start rusting --users 4 --ctx 65536       # four users on an RTX 3060
bin/bun-engine rusting tune                              # compares every setting on your card, plan a night
```

Our launcher now sets the table by itself; add `--dry-run` to see the command. None of it has run on a card. With two cards in the PC, add `--main N`.

The window in 4 bits and the gather switch round differently, so answers can change slightly. Drafts leave the answers as they are.

## Two PCs with 16 GB each: one server on both

The RTX 2060 sits in a laptop and the GTX 1660 in a server, and each may use 16 GB of RAM.

- **Run one server on each PC.** Two people then write at the same time, each with a card, drafts and a 256K window of their own. Together that is about the sum of both cards.
- **Each PC has just enough RAM.** Behind a full window in 4 bits I count about 14.1 of the 15.5 GiB that 16 GB leave: 11.0 for experts, 1.4 for the window, 1.0 for the engine and 0.7 for the system. In 8 bits it is 15.4. A desktop on the laptop needs 1 to 2 GiB more, and then the SSD has to help.
- **One model over both PCs would save RAM, not time.** RustingStrata can put the first layers on a second PC, but 1.9.1 refuses models with a word table like Qwen4 ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/RPC.md)). Our patch 29 now allows it, for one chat at a time. The cards would also work one after the other. As long as the experts fit into the laptop’s RAM, the RTX 2060 alone should stay faster; that is an estimate.

## The RTX 3060 needs its window in 8 bits

Experts on an RTX 3060 with a 256K window, of 10,496 (own simulation of the memory plan: UD-IQ3_XXS, one drafted token per step, 300 MB of the card used by other programs):

| Window | Experts on the card |
| --- | --- |
| 16 bits, on the card | 1,330 (13 %) |
| 8 bits, on the card | 3,312 (32 %) |
| 8 bits, on the card, with our memory switches | 4,200 (40 %) |
| 4 bits, on the card | 4,371 (42 %) |
| 4 bits, on the card, with our memory switches | 5,176 (49 %) |
| 8 bits, in RAM | 5,150 (49 %) |
| 8 bits, in RAM, with our memory switches | 6,246 (60 %) |

Experts are the parts of the model that move between card and RAM. The more of them lie on the card, the less it waits. Without drafts the first row would be 18 %.

**Measured is the step from 16 to 8 bits.** With a larger file and 32 GB of RAM, 1,381 experts fitted in 16 bits and 2,635 in 8 bits, and writing rose from 52 to 72-73 tok/s ([source](https://github.com/nzxl101/RustingStrata/tree/rtx3060-12gb-qwen4-35b)).

**Whether the next steps pay is open.** The same owner gained nothing from still more experts in smaller windows, and another wrote 66-70 tok/s with 56 % of them on the card ([source](https://github.com/RustingStudio/RustingStrata/issues/456)). In another engine, on this card with 16 GB of RAM, a window in RAM cost 7 % writing and 15 % reading, while 1.7 GiB more room for experts brought 15 % writing ([source](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/research/qwen4/q3.18-gpu-resident-nvfp4-eval.md)). So start with 8 bits on the card, then compare it with 4 bits on the card and with 8 bits in RAM.

**For one fast chat, Strata is ahead on this card.** With 16 GB of RAM it wrote 121-125 tok/s in short chats and 68-70 with about 240,000 tokens in the window (posts of [8](https://x.com/DogukanUrker/status/2130286285990625316) and [12 December](https://x.com/DogukanUrker/status/2131687368931369432)). RustingStrata wrote 66-70 in short chats and 64-77 behind 250,000 tokens ([source](https://github.com/RustingStudio/RustingStrata/pull/400)), with the same type of file and more RAM. What it has over Strata is several chats at once with these files ([source](https://github.com/Niko1221/strata/issues/11881)).

## Reading: bigger pieces first, then the gather switch

What slows a prompt changes with its length. In pieces of 512 tokens the time goes into copying experts to the card: 78-82 % of it in a test with another engine ([source](https://github.com/ggml-org/llama.cpp/discussions/31450)). In larger pieces the limit is the card’s own computing, and far into a long prompt the attention; that is our reading of several profiles.

- **Bigger pieces.** An RTX 2060 read 542 tok/s in pieces of 1,024 tokens and 855 in pieces of 4,096 ([source](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2); 4-bit file, short prompt, 31 GB of RAM). Our launcher allows 4,096 on the RTX 2060 and 2,048 on the GTX 1660.
- **`STRATA_CUDA_QSA_GATHER=65536`.** From token 65,536 on, the attention loads only the parts of the window it has picked. An RTX 3060 then read a prompt of 128K at 950 instead of 781 tok/s, and a second tester measured 15 % more at 194K ([source](https://github.com/RustingStudio/RustingStrata/pull/377)). Switched on from the first token, it costs 3-18 % on prompts up to 64K.
- **On the 6 GB cards that switch is untested.** A GTX 1660 SUPER slowed down only from 317 to 271 tok/s between 79,000 and 137,000 tokens ([source](https://github.com/RustingStudio/RustingStrata/issues/565)). I therefore expect 5-11 % at 128K there, not more.
- **Our tuner now tests the switch** behind a prompt of 120,000 tokens. Before, its longest prompt had 22,500 tokens and could not show the gain.
- **RTX 2060: the search on tensor cores.** On an RTX 2080 SUPER, the same card generation, a fork read a prompt of 262,000 tokens at 2,071 instead of 940 tok/s ([source](https://github.com/marcomartini97/RustingStrata/commit/a258fd47)). That PC had 64 GB of RAM, and several changes came together. The search and the reading of the chosen parts are now our patch 32.

## Writing: one drafted token helps, and so does room for experts

- **One draft per step.** It took a GTX 1660 SUPER from 51.2 to 59.6 tok/s with a 32K window ([source](https://github.com/RustingStudio/RustingStrata/pull/592)). On the GTX 1660 at 256K with our file it brought 0 to 9 % ([source](https://github.com/BenediktChlopik/bun-engine/issues/23)).
- **Two drafts only on the RTX 3060, and only after a test.** A data-centre card held to 12 GB gained 31 % with one and 42 % with two ([source](https://github.com/RustingStudio/RustingStrata/pull/592)). The developers’ own RTX 3060 fell from 61 to 37 tok/s with the second one, but with an older model file ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)).
- **Test drafts at your usual temperature.** The runs with drafts on the GTX 1660 SUPER and the 12 GB card always took the most likely word, and then more drafts are usually right.
- **Room for experts.** Keeping 256 instead of 512 MB of the card free took a GTX 1660 SUPER from 50.1 to 54.1 tok/s ([source](https://github.com/RustingStudio/RustingStrata/issues/656)). `rusting tune` tries it and checks a long prompt afterwards.
- **Code.** An engine that stops drafting when it is unsure wrote 119 instead of 69 tok/s on an RTX 3060 ([source](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/field-reports.md)). Our SpecFit patch does the same. A rule in RustingStrata mostly held it at one draft; `--specfit` now lifts that rule. Nobody has run it.
- **Leave DFlash2 off.** On an RTX 3060 it wrote 24-53 tok/s for prose and code where two ordinary drafts wrote 66-70 ([source](https://github.com/RustingStudio/RustingStrata/issues/456), version 1.8.4).

**With 16 GB of RAM, watch the SSD.** By my count a 6 GB card needs about 11 GiB of experts from RAM. Beside a full window that leaves 0.1 GiB free in 8 bits and 1.4 GiB in 4 bits. If the SSD still reads while the model writes, a smaller file is the next step. UD-IQ2_S has 14.0 instead of 17.2 GB, but strays about 1.7 times as far from the original model ([source](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks)).

## Several users: a line on 6 GB, four at once on the RTX 3060

- **On 6 GB, let them wait in line.** Nobody has measured chats that share a step on such a card. The nearest case is an RTX 3060 that held about 22 % of the experts. Two chats together wrote 62-66 tok/s there, and a single chat with a draft wrote 61 ([hosting](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md), [benchmarks](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)). 1.9.1 drafts only without `--parallel`, so the line loses nothing.
- **On the RTX 3060, answer four at once.** Four chats wrote 73-79 tok/s in total on that card, 1.2 to 1.3 times the line. Eight gained nothing more. Our file is smaller and leaves more room, but nobody has measured it with several chats.
- **Reading old chats again costs more than all of this.** Four agents in turn on a GTX 1660 SUPER spent 2 h 13 min of 2 h 47 min on it. A chat of 137,000 tokens took 460 s after it had been dropped, and 21-24 s from RAM ([source](https://github.com/RustingStudio/RustingStrata/issues/565)).
- **Version 1.9.1 repairs one cause:** chats with the same system prompt pushed each other out. That helps only if the parked chats fit into `--cache-ram`. The 2 GB that our launcher allows on 16 GB of RAM hold about 197,000 tokens in 8 bits or 373,000 in 4 bits, for all parked chats together.

## 256K stays the window, and 4 bits make it cheaper

| Stored in | Room at 256K | Distance from 16 bits | Remark |
| --- | --- | --- | --- |
| 16 bits (`f16`) | 5,120 MiB | 0 | too large for these cards |
| 8 bits (`q8`) | 2,720 MiB | 0.009 | two equal runs already differ by 0.004 |
| keys in 8, values in 4 bits (`--k q8 --v q4`) | 2,080 MiB | 0.013 | failed on long prompts up to 1.8.8; repaired, no run published since |
| 4 bits (`q4`) | 1,440 MiB | 0.017 | 19 of 19 test questions right, as with 8 bits |

The distances come from another engine with a similar file ([source](https://github.com/simplexai-labs/polystrata/pull/1219)); lower is better. The mixed form was repaired in version 1.8.9 ([source](https://github.com/RustingStudio/RustingStrata/commit/fa8036a7)). The 19 questions were asked on a laptop RTX 3060 with 6 GB ([source](https://github.com/RustingStudio/RustingStrata/issues/222)).

- **A long chat hardly slows down writing.** A GTX 1660 SUPER wrote about 44 tok/s with 137,000 to 140,000 tokens in the window, against about 48 when warmed up ([source](https://github.com/RustingStudio/RustingStrata/issues/565)).
- **More than 256K fits, but the answers are doubtful.** The model is made for 1,048,576 tokens ([source](https://huggingface.co/Qwen/Qwen4-35B-A3B)). Its larger sibling with the same attention drops from 93 to 41 points at 512K when it must tell eight similar facts apart ([source](https://arxiv.org/abs/2608.30320), table 3). Use 512K on the RTX 3060 only to look up single facts.
- **Leave `STRATA_KV_GROW_MOE` off for long chats.** On an RTX 3060 it cost 14-15 % of the writing speed at 128K ([source](https://github.com/RustingStudio/RustingStrata/pull/400)).
- **`turbo2` saves nothing.** In this engine it takes as much room as `q4`, as its source shows ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/cuda/mod.rs)).

## What we built from this

All of it is in our repository. None of it has run on a real card; what was checked with a simulated one is in [RUSTING_PATCHES.md](../RUSTING_PATCHES.md#what-was-checked).

|  | Change | Cards | What it could bring | How it is used |
| --- | --- | --- | --- | --- |
| 1 | The launcher starts every card with the table above, and the tuner also measures behind 120,000 tokens | all, most on the RTX 3060 | +39 % writing at 256K, measured by one owner for the 8 bits alone | by itself |
| 2 | One address for both PCs; a chat goes back to the PC that has read it | laptop and server | two chats at once, about the sum of both cards | `pool add ... --url`, `pool add both --among` |
| 3 | What was read stays: the reply with `--parallel`, the start of the last two turns, and one copy per parked chat instead of two | all | up to several minutes less for a chat that would be read again | by itself (patch 31) |
| 4 | Two faster kernels that 1.9.1 uses on AMD cards only ([one](https://github.com/RustingStudio/RustingStrata/commit/29db9b44), [two](https://github.com/RustingStudio/RustingStrata/commit/c7c51938)) | all | +2 to +5 % writing, an estimate | the first by itself, the second if the tuner finds it faster (patch 30) |
| 5 | Drafts on a `--parallel` server while only one chat writes (idea from [a fork](https://github.com/initialed85/RustingStrata/commit/11a7e05a)) | RTX 3060 | about what one draft brings a single chat | by itself with several users; on 6 GB `--mtp 1` (patch 33) |
| 6 | Search in the window on tensor cores, from the fork named under Reading | RTX 2060 | a part of the 940 to 2,071 tok/s at 262,000 tokens | if the tuner finds it faster (patch 32) |
| 7 | SpecFit chooses the number of drafts itself | all, most on the RTX 3060 | in another engine +73 % on code over no drafts; not measured here | `--specfit`, tried by the tuner |

**Not built: a fixed set of the most used experts in RAM** ([idea](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/BACKENDS.md)). It only helps while the SSD is busy, needs a higher memory-lock limit from the administrator, and Linux already keeps what is used often.

## Where the sources disagree

- **Two drafts on 12 GB:** +42 % on a data-centre card held to 12 GB, but a loss of 35 % on the developers’ own RTX 3060. The loss was measured before the model got its new draft layer on 7 December.
- **More experts on the RTX 3060:** one owner saw no gain beyond a quarter of them. The data-centre card wrote 25 % faster without drafts when it had 12 instead of 8 GB (same source as for the drafts).
- **A window in 4 bits:** it strays twice as far from 16 bits as 8 bits do, yet small tests found no more wrong answers. The vLLM project says the model was trained for such a window ([source](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)); Qwen’s own page does not mention it.
- **Smaller files:** the makers of GSQ-RCO IQ3_XXS see no loss against the original ([source](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)). A competitor’s test puts it level with the smaller UD-IQ2_S ([source](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)).

## What could not be found

- RustingStrata on a 12 GB card in a PC with 16 GB of RAM, or version 1.9 on any RTX 3060
- Our file with a 256K window on an RTX 2060 in any engine, or on an RTX 3060 in RustingStrata
- The gather switch on a GTX 16 or RTX 20 card, or with the window in RAM
- Several chats sharing a step on a 6 GB card
- Drafts at a normal temperature on these three cards, in RustingStrata
- The effect of memory overclocking or of the driver version on these cards

Reddit threads could not be opened, so nothing here rests on them.

## How this was researched

Ten agents opened about 120 web pages, read 12 papers in passages and looked through dozens of public repositories. Most sources date from December 2026. Eight agents searched, one checked, one argued against the first draft.

The checker went back to the source for 15 key claims. Seven held, seven needed a correction, and one is contested (the drafts on the RTX 3060). Corrected were mostly conditions that had been dropped, such as a large window with only a short prompt in it. The critic moved Strata, the window in 4 bits and the low hopes for the gather switch on 6 GB into this report.

The table of experts on the card comes from our own simulation. It runs the patched engine against a stand-in for the card and plans the memory for the real sizes of the model’s parts. It says nothing about speed.
