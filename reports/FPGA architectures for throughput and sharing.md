# Batch users now, gate the new core

> **Note (2026-12-25):** the priority is now [3-bit models](../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

For sharing, the cheap moves come first: on Qwen4-35B-A3B run a second server on a board (`dual --strata`) or try Strata's `parallel 2`, and on Muse Glimmer 1.5 30B give llama-server more than one slot, which needs no new bitstream. The only architecture that raises Qwen4 single-chat speed past software is the unfinished new core with 3 or 4 boards, mostly on code and math, and its batched form is estimated to reach about **106-167 tok/s total for four prose users**, against 66-100 for batched Strata. For Muse, batching is estimated to lift 4 boards from **8.5 tok/s for one user to 21-24 tok/s across four**. No number of users comes free: at two users on the new core each keeps about 65-80 % of single speed, and only a second independent server leaves the first chat at full speed, apart from unmeasured CPU and RAM contention. **Nothing in this fork has run on a real GPU, board or model file** ([README](../README.md)), so every speed below for this PC is an estimate, some built on simulated cycle times.

Labels: **measured** means real hardware, stated whose; **simulated** means repo RTL or mock boards; **estimated** means a model or arithmetic. Totals are tok/s summed over users.

## DDR4 bandwidth decides which designs work

A board streams about **36.47 GB/s** from DDR4 (measured upstream on one board) and talks to the host at about 7.1 GB/s ([on-board report](m4-gate-g4-onboard.md)). An architecture therefore gains when one read of the weights serves several tokens. Dense weights allow that. Private state does not, and MoE experts barely do: with uniform routing, 1, 2, 4 and 8 tokens touch about 8, 15.8, 30.5 and 57.4 distinct experts per layer (arithmetic; real skew lowers this by an unmeasured amount).

Published work points the same way. BASIL, which broadcasts weights to several token engines, measured 29.4 tok/s with Qwen3-4B on a KV260 and 40.1 on a ZCU102 with block speculation ([BASIL](https://arxiv.org/html/2612.19859)). These are single-stream results on other boards and do not convert into numbers here. For MoE models, a GPU/NPU study found that verifying longer draft blocks gets dearer as tokens route to different experts ([DraftExpert](https://arxiv.org/html/2607.24434)). No published FPGA measurement of independent users batched on a DDR4 board turned up.

The simulated side is narrow. On 4 boards the new core takes 17.6 ms for experts and 13.6 ms for everything else in an 8-token step at 200 MHz. Sparse attention, output unit, sequencer, shell changes and the GPU helper program do not exist, DSP use is a hand and yosys count of about 1,427 of 1,518, and no Quartus run has happened ([new-core notes](../docs/new-fpga-core.md)). Today's design closed timing at 175 MHz ([fit report](m4-wp22-rtl-fit.md)).

## Qwen4: only the new core makes one chat faster

Strata on the two GPUs is the bar: an estimated **55-79 tok/s for prose and 69-98 for code**, with no FPGA interface ([estimate_strata.py](../benchmarks/estimate_strata.py)). Today's bitstream computes experts for the llama.cpp path or serves a second model. The new core moves the whole model onto the boards and checks up to 8 drafted tokens per pass ([estimate_newcore.py](../benchmarks/estimate_newcore.py)).

The table ranks by what to do first. All figures are estimated, 16K window unless stated, UD-IQ3_XXS for the main model; "each" is per user. P is prose, C is code.

| Rank | Architecture | 1 user | 2 users, total (each) | 4 users, total (each) | 8 users, total (each) | Effort | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | `dual --strata`: today's bitstream as second server, 1 / 2 / 3 boards | first chat P 55-79, C 69-98 | 75-100 / 81-109 / 88-117 (second user 20-21 / 26-30 / 33-38) | not estimated | not estimated | small, built | medium for 1 board, low for 2-3 |
| 2 | Strata `parallel`, software, no boards | P 55-79, C 69-98; without drafts 34-48 | 56-81 (28-41) | 66-100 (17-25) | not estimated | hours | low |
| 3 | New core, 4 boards + GPUs compute hot experts | P 56-73, C 112-146 | P 82-116 (41-58); C 135-191 (68-96) | P 106-167 (26-42); C 130-205 (33-51) | 108-197 (14-25) | very large | very low |
| 4 | New core, 4 boards, GPU only drafts | P 45-57, C 82-101 | P 61-80 (31-40); C 101-132 (50-66) | P 83-119 (21-30); C 102-146 (25-36) | 89-144 (11-18), does not fit | very large | very low |
| 5 | New core, 3 boards + GPU hot experts | P 46-60, C 93-121 | P 67-95 (34-48); C 111-157 (56-79) | P 85-136 (21-34); C 105-167 (26-42) | 84-156 (11-19) | very large | very low |
| 6 | New core, 2 boards + GPU hot experts | P 35-44, C 71-90 | not estimated | not estimated | not estimated | very large | very low |
| 7 | llama.cpp, boards compute cache misses, 1-3 boards, 256K new chat | 45-57 with MTP, against 37-47 without boards | not estimated | not estimated | not estimated | small to medium | low |

The rank 1 totals add two different models: the second user gets the upstream ternary model, which answers worse than the 3-bit one, and the one-board speed rests on an upstream Windows measurement without a GPU ([README](../README.md)). About 43 GiB of RAM keeps everything resident.

Rank 2 buys less than it looks. Because batched Strata is assumed to stop drafting, two users total about what one drafted prose chat gets, and less than one drafted code chat. That matches other people's hardware: on an RTX 3060, Qwen3.6-35B batched against one-at-a-time with drafts reached only 0.99x to 1.15x at 2 to 8 slots ([Strata QWEN36.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)). Its benefit is waiting time: in a measured RTX 5070 run the last of four requests started after 1.8 s instead of 11.2 s, while total throughput fell from 71 to 63 tok/s ([Strata #465](https://github.com/Niko1221/Strata/issues/465)). Some multi-GPU batch setups have crash reports ([#2068](https://github.com/Niko1221/Strata/issues/2068)).

The new-core multi-user rows carry three caveats. The core was never built or simulated with mixed users. A single GDN unit handles one user's state at a time, about 3.0 ms per user per step on 4 boards, and the low ends assume it cannot hide behind the matrix work. Drafting for several users is assumed to cost the same as for one, which is generous given the expert-expansion result above. The repo's own two-user estimate matches the high ends and puts the low ends higher, for example 32-40 each for prose on 4 boards ([README](../README.md)).

Memory caps the users. At 16K, 4 boards without GPU help hold about **6 users**, so row 4's 8-user figure needs turn-taking that was not modelled. With hot experts on the GPUs, 3 boards hold about 22 and 4 boards about 40; at 64K these fall to 7 and 12, against 1 for 4 boards alone. Four user slots are the sensible design target, since totals flatten beyond that.

The other layouts lose. With 4 boards and code, a one-chat layer pipeline reaches an estimated 23-27 tok/s against 82-101 for splitting matrix width, two trunk plus two expert boards reach 46-56, whole experts per board reach 72-89, and 16 tokens per pass on the same DSPs reach 56-66. A pipeline with several independent steps in flight comes within model error of width splitting, while the GPU must draft far more often. A better experts-only bitstream stays rejected at about +9-17 % for 3-bit experts on 3-4 boards ([bitstream decision](../docs/bitstream-decision.md)).

## Muse: batching is the cheapest large win

Muse is dense, 52 layers and about 15.7 GB as Q4_K, so every token reads nearly all of it ([model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [muse.md](../docs/muse.md)). GPUs keep attention, KV, output and 28 feed-forward layers; boards take the other 24. The core computes **1 to 4 tokens in the same board time**, yet the launcher passes `-np 1` ([muse.py](../scripts/launchers/muse.py)). Simulated boards matched llama.cpp on 16 of 16 tokens over five real-size layers; batched operation with several users is untested.

All figures are estimated, 16K, given for 2 / 3 / 4 boards. Unless marked, the CPU computes no share of the board layers. Per-user speed is the total divided by the number of users.

| Rank | Architecture | 1 user | 2 users, total | 4 users, total | 8 users, total | Effort | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | Batch on today's bitstream (`-np N`) | 5.5 / 7.2 / 8.5 | 9.4-9.8 / 11.9-12.5 / 13.7-14.5 | 16-17 / 19-21 / 21-24 | 17-19 / 20-23 / 23-27 | days | low |
| 2 | CPU share for single chats (built) | 6.7-6.8 / 8.0-8.2 / 9.1-9.3 | not estimated | not estimated | not estimated | built | low |
| 3 | DFlash drafting on today's bitstream, 3 drafts | 9-10 / 11-13 / 13-15 | loses to plain batching | loses to plain batching | loses to plain batching | flag exists, needs tests | very low |
| 4 | New DDR-limited engine, 8 tokens per pass | 7.7 / 9.5 / 10.8; with 3 drafts 12-14 / 15-17 / 16-19 | 13-14 / 16-17 / 17-19 | 20-23 / 23-26 / 25-29 | 27-34 / 30-37 / 31-40 | a few months | very low |
| 5 | Alternate two batches between GPU stage and board stage | no gain | upper bound 16 / 23 / 31 (today), 26 / 37 / 37 (new engine) | not estimated | not estimated | weeks to months in llama.cpp | very low |
| 6 | Whole model on exactly 4 boards | about 9.6 | not estimated | about 36 | about 67 (optimistic bound) | many months | very low |
| 7 | 3-bit feed-forward layers on the new engine | 13 / 14 / 15 | not estimated | not estimated | 33-43 / 34-45 / 35-46 | after rank 4 | very low, quality unknown |

One board cannot hold all 24 layers; it is estimated at 3.2-3.6 tok/s alone, against 3.1-5.3 with none ([estimate_tps.py](../benchmarks/estimate_tps.py)). The unknown that dominates rank 1 is GPU time for a batched step: the model assumes each extra token adds 30-45 % to a 52 ms base. Each user also needs about 0.3 GB of KV at 16K, which the table ignores and which pushes about 1.3 layers per user onto the boards. GPU-only batching without boards was not estimated, so the boards' own share of the multi-user gain is unknown.

Drafting needs measurement before it gets a slot. Third parties measured 1.77x for one user with DFlash-2 on a 24 GB GPU but a slowdown at 32 clients ([Aleinikov](https://www.alekseialeinikov.com/en/blog/topics/ai/muse-glimmer-1-5-30b-24gb-gpu-benchmark-vram-speed-quality), search excerpt only). Published mean acceptance of about 4.4 to 5.7 tokens per block of 16 is possibly for the 1.0 model ([Inco AI](https://inco.ai/blog/dflash2/)). The drafter also takes about eight layers' worth of VRAM.

Removing the zero padding, worth up to 16 % of board time, is a cheap software step ([dense_ffn.hpp](../patches/tritfabric)). Splitting layers across boards in a chain is a dead end for one user: the board part rises from about 37 ms to 148 ms.

## Where the notes disagree

The largest conflict is **Muse with four users**. The note on Qwen4, which also covers Muse, estimates totals of 18.8-21.1 / 23.3-27.0 / 26.5-31.4 tok/s on 2 / 3 / 4 boards, about 3x single speed (1 board: 8.8-11.7). The dedicated Muse note gets 16-17 / 19-21 / 21-24, about 2.5-2.8x. The gap comes from the assumed GPU cost of a batch of four: 1.2-1.6x of one token in the first, about 1.9-2.35x in the second. The table uses the Muse note because it shows its model and is the more cautious. The published-work note says the board part approaches 4x, which holds for that part only.

The published-work note also ranks batching on the existing bitstream first for both models, calling Qwen4's gain moderate. That applies to the llama.cpp and TritFabric paths. The Qwen4 note finds that today's bitstream does nothing for a Strata chat, which is the faster engine, so it recommends software batching or a second server there. The published note further proposes interleaving two users between host and FPGA phases; the Qwen4 estimate finds multi-step pipelining on the new core within model error of width splitting. An older repo note put interleaving on today's path at +40-50 % at best ([repo bottleneck note](<../research_notes/Mehr Nutzen für die FPGAs/repo_bottleneck.md>)), an untested idea that neither estimate settles.

The two model notes agree with each other on the whole-model-on-boards case for Muse (about 9-10 tok/s alone, 67-70 at 8 users), and all three agree that layer pipelines do not help one user. LoopLynx's published multi-node scaling on HBM cards comes from cycle-accurate simulation, a label older notes omit ([LoopLynx](https://arxiv.org/html/2504.09561)).

## Conclusion

The two models call for different orders of work. Muse rewards a few days of host software, because its batching headroom already sits in the shipped bitstream. Qwen4 offers no such shortcut: today's boards add a second worker, and a faster shared engine means finishing a large design whose speed rests on an unbuilt half.

Measure in this order: Strata alone and with `--parallel 2` on the real GPUs; Muse step time at 1, 2 and 4 slots on real boards; then, before more work on the new core, a probe bitstream reaching at least 30 GB/s and a board-to-board exchange under 10 us ([README](../README.md)). If the new core passes, design four user slots in from the start, since retrofitting per-user state into the sequencer is the part no estimate covers.

**Correction, 25 December 2026:** the board server of `dual` was counted too fast for two and three boards. With the speeds measured on a real board it is 15-21 tok/s with one,
18-24 with two, 20-27 with three and 22-28 with four boards, if it gets half of the CPU ([calculation](../docs/multicard.md#speed-estimate)).
