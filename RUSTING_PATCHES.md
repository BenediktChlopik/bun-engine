# The patches for RustingStrata

State: 28 December 2026, RustingStrata 1.9.1 by Vasyl Trefilov, 18 patches in [`patches/rustingstrata`](patches/rustingstrata/README.md). They are made for a
GTX 1660 or an RTX 2060 with 6 GB, 16 GB of RAM and a window of 256K. **None of them has run on a real card, and no gain in tok/s is measured.** What was checked
without one is [below](#what-was-checked).

- **Set by themselves** on a card of 8 GB or less, so on both target cards: 02, 12, 14, 15 (its first switch) and 16. Always on: 13 and 18, two fixes.
- **Off until you ask:** 01 and 03 to 11. `rusting tune` tries every one that fits the card and keeps what is faster.
- **Only for [`pool talk`](README.md#two-qwen4-talk-with-each-other):** 17. It changes nothing else.
- **No patch is there twice.** Some work on the same problem in two ways: [which ones](#do-any-overlap).

```bash
bin/bun-engine rusting build                                      # compiles with all patches; needed again after every update of them
bin/bun-engine rusting run --set STRATA_EXPERT_TIERING=1          # one more switch
bin/bun-engine rusting run --plain                                # without the switches of 02, 12 and 14 to 16
bin/bun-engine rusting tune                                       # tries them all, check: the line "patches :" at the end
```

## What each one does

"Same" in the last column means that the result is the same up to rounding: an expert is rounded a little differently on the card than on the CPU, also in 1.9.1 without patches.

**More experts in the video memory**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 13 | none, always on | 1.9.1 counted a window in RAM as video memory. At 256K a 6 GB card then held no experts (32 without drafts) and about 2 GB stayed empty | same |
| 18 | none, always on | with 09 and 16 together the room for the window cache is taken off before the experts get theirs. Without it the engine did not start on 6 GB with 85 MB or more | same |
| 02 | `STRATA_SAVED_HOST=1`, set | the saved copy of the recurrent state (66 MB) is in RAM | same |
| 15 | `STRATA_MTP_WINDOW=32768`, set | the draft head keeps the last 32,768 tokens instead of the whole window: 40 instead of 272 MB | same |
| 15 | `STRATA_QSA_F16=1` | the search index of the window takes half the room | round differently |
| 03 | `STRATA_LEND_PREFILL=1` | the buffer for reading prompts holds experts while a reply is written. For a fixed `--chunk` | same |
| 10 | `STRATA_CARD_KV_GROW=1` | two buffers as large as the window start with room for 32K tokens and grow. For a fixed `--chunk` | same |

**Reading prompts**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 16 | `STRATA_PF_LEND=1` and `STRATA_PF_PARK_MB=0`, set | a prompt borrows the experts' room, so 2,048 instead of 512 tokens are read at once | same |
| 06 | `STRATA_TURING_I8=1`, **RTX 2060 only** | prompts as 8-bit integers on the tensor cores. 1.9.1 does that from RTX 30 on, and a GTX 1660 computes the same integers without tensor cores | rounded as on those cards |

**Experts that are not on the card: CPU, RAM, SSD**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 12 | `STRATA_ROW_PF=1568` and `STRATA_IQ3_FAST=1`, set | experts are fetched from RAM ahead and unpacked faster on a CPU without AVX-512: 3.8 → 7.3 GB/s, measured on two cores of an Intel Xeon | same bits |
| 14 | `STRATA_KV_STEPS=1`, set | a window in RAM takes its RAM as the chat grows: 170 MB at first instead of 2,720 | same |
| 04 | `STRATA_CPU_PREFETCH=1` | the thread that asks the SSD for experts does not share a core with a computing one | same |
| 05 | `STRATA_EXPERT_TIERING=1` | experts that are in RAM are computed while the SSD reads the others | same bits |
| 09 | `STRATA_KV_BLOCK_CACHE=85` (MB) | parts of the window that are picked again and again stay on the card | same |
| 11 | `STRATA_SWAP_DEFER=1` | experts change places beside the next token, not before it | same |
| 11 | `STRATA_PLE_WILLNEED=1` | a token's rows of the n-gram table are asked from the SSD together | same |

**Drafts**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 01 | `--bridge` | MTP drafts merged with what followed the same words earlier | same |
| 01, 08 | `--specfit` | checks only as many drafts as pay off | same |
| 08 | `STRATA_CACHE_DRAFT=2` | without the draft head: the model drafts with the experts on the card alone. One card only | same |

**These change the answers.** `rusting tune` tells what they would give and never turns them on:

| Patch | Switch | What changes |
|---|---|---|
| 07 | `STRATA_COPRUNE=1` | weak experts that are not on the card are left out while drafts are checked |
| 08 | `STRATA_ROUTE_NEAR=1.5` | experts on the card are preferred |

**Between two models**

| Patch | Switch | What changes |
|---|---|---|
| 17 | a request with `"latent": true` | `pool talk` hands messages from one Qwen4 to the other as vectors instead of text. Compiled, its own tests pass, never run with a model |

## GTX 1660 and RTX 2060

| | GTX 1660 | RTX 2060 |
|---|---|---|
| 02, 12, 14, 15, 16 set by `rusting run` | yes | yes |
| 06 | does nothing, the card has no tensor cores | tried by `rusting tune` and kept if faster |
| all others | yes | yes |
| chosen by itself with both in the PC | yes | no: `--main N`, the number of `nvidia-smi -L` |

**Both cards in one PC** can run [one model each or one model together](README.md#rusting-two-cards). The patches work in both cases, except `STRATA_CACHE_DRAFT`, which is for one card.

## Do any overlap?

| Patches | What they share | Together |
|---|---|---|
| 03 and 16 | both let experts and prompts share video memory | two ways: 03 for a fixed `--chunk`, 16 for `--chunk dynamic`. With `dynamic`, 03 and 10 do nothing. `tune` compares the two |
| 10 and 15 | both shrink the draft head's memory | with both, 15 sets its size and 10 only grows the prompt's buffer |
| 01 and 08 | the switch `STRATA_SPECFIT` | 08 builds on 01: it also shortens drafts from the text and stops drafting early |
| 02 and 13 | both correct what 1.9.1 counts as video memory | different things: the saved state and the window |
| 04, 05 and 11 | reading from the SSD | different steps: who asks, what is computed meanwhile, the n-gram table |
| 09, 16 and 18 | room on the card | 18 makes 09 and 16 fit together |
| 06 and `STRATA_GEMM_FMA=1` | integers for prompts on an RTX 2060 | either one; the second is the engine's own switch |

A second patch for the RTX 2060's integers was left out, because 06 does the same.

## What was checked

On 28 December every patch was read line by line and run on [a stand-in for the card](tests/standin_cuda/run.py): it runs the engine's CUDA code on the CPU with a tiny model.
After every step all experts on the "card" were compared with the model file, and every token of a reply was computed again by itself.

| On the simulated card | Patches switched on | Wrong experts | Wrong tokens |
|---|---|---:|---:|
| GTX 1660, no switches | 13, 18 | 0 | 0 |
| GTX 1660, as `rusting run` starts it on 6 GB | 02, 12, 14, 15, 16, with 11 | 0 | 0 |
| GTX 1660, one buffer for prompts and experts | 03; 03 and 11; 03 and 10 while the window outgrows its buffer, also with 14 and 15 | 0 | 0 |
| GTX 1660, drafts | 01 (DraftBridge); 01 and 08 (SpecFit); 08 (`STRATA_CACHE_DRAFT`) | 0 | 0 |
| RTX 2060 | 06; 06 with what `rusting run` sets and 04, 05, 09, 11 | 0 | 0 |
| both cards, one model | none; 03; 03 and 10; 09; what `rusting run` sets; 02, 03, 05, 06, 09, 10 and 11 together | 0 | 0 |

A wrong token is one that the model, asked again without any shortcut, would not have chosen.

- **The engine's own tests** pass with all 18 patches: 682 and 127.
- **Several chats** in turn, also two at once with `--parallel 2`, give the same bits with 02, 12, 14, 15 and 16 as without them, as long as the same experts are on the card.
- **NVIDIA's own compiler** (NVRTC 12.8) takes the kernels for both cards, with and without 06, 09 and the search index of 15.
- **Memory at 256K** on 6 GB, simulated with the real model's shapes: 1,871 of 10,496 experts on one card, 6,026 on both cards together.
- **07 changes the answers, as it says:** no wrong experts, one other token in three replies.
- **Only read, or tested by parts:** `STRATA_ROUTE_NEAR` of 08 and 17. What 04, 05 and `STRATA_PLE_WILLNEED` save on a real SSD, the tiny model cannot show.

**Two faults were found and repaired:**

| Where | What happened | Who was affected |
|---|---|---|
| 03, together with 10 | when the window outgrew a buffer and experts had to give way, the next prompt was computed in a buffer that still held experts. The model then only answered with one meaningless token (reproduced on the stand-in) | only with both switches on, as `rusting tune` tries them |
| 13 | with `--parallel` 1.9.1 also counts the saved states in RAM as video memory, 66 MB for every chat | `--parallel` on cards above 8 GB or with `--plain` |

What the stand-in cannot show: speed, faults of a real driver, and two things that really happen at the same time on a card. `rusting check` compares the answers on the real card.

## Tuning

`rusting tune` starts the model with one setting after the other: about 45 tries on a GTX 1660, 47 on an RTX 2060, 16 with `--quick`. Every try loads the model again, so plan several hours.

- **Progress is saved** after each try in `runs/rusting/tune-state.json`. Stop with Ctrl-C; the same command goes on. `--fresh` starts over.
- **A finished `--quick` counts for the full run:** its results are not measured again.
- After `rusting build`, with another model file or other options it starts over, because old results would not be comparable.
- At the end `patches :` says what became of each patch: turned on, turned off, stays on, faster but your choice, no gain, failed, not tried here.

## Where they come from

Code or ideas of [helton-godoy](https://github.com/helton-godoy/RustingStrata) (04, 09), [eiselems](https://github.com/eiselems/RustingStrata) (03, 11) and
[st0rer](https://github.com/st0rer/RustingStrata) (06), ideas of [Strata](https://github.com/Niko1221/Strata) (MIT: 12, 14, 15, 16) and of papers (01, 05, 07, 08, 09). The commits and papers are named in
each patch file and in [the table there](patches/rustingstrata/README.md); what their authors measured is in the [README](README.md#faster-on-a-gtx-1660-or-rtx-2060-what-others-found).
All patches are under the RustingStrata License 1.0 (`patches/rustingstrata/LICENSE-RustingStrata`).

Uses RustingStrata by Vasyl Trefilov.
